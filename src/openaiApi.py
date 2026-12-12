# An OpenAI-compatible transcription endpoint, POST /v1/audio/transcriptions, so that clients written for OpenAI's API
# (or for Whisper servers such as speaches) can use this app.
#
# Every option of the "Full" tab can also be sent as an extra form field, named as in config.json5. The OpenAI SDKs
# send "extra_body" that way:
#
#   client.audio.transcriptions.create(model="large-v3", file=f, extra_body={"vad": "silero-vad", "beam_size": 5})

import os
import re
import secrets
import shutil
import tempfile
import threading
import traceback
from io import StringIO
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.requests import ClientDisconnect
from starlette.responses import Response

from src.config import VAD_INITIAL_PROMPT_MODE_VALUES, ApplicationConfig
from src.diarization.diarization import Diarization
from src.diarization.diarizationContainer import DiarizationContainer
from src.languages import LANGUAGES
from src.utils import get_max_line_width, write_srt, write_vtt
from src.vad import get_audio_duration
from src.vadOptions import VadOptions
from src.whisper.whisperFactory import create_whisper_container

API_PATH = "/v1/audio/transcriptions"

RESPONSE_FORMATS = ["json", "verbose_json", "text", "srt", "vtt"]
TIMESTAMP_GRANULARITIES = ["segment", "word"]
VAD_VALUES = ["none", "silero-vad", "silero-vad-skip-gaps", "silero-vad-expand-into-gaps", "periodic-vad"]
TASK_VALUES = ["transcribe", "translate"]

# Model names that OpenAI clients send by default, which select the default model
DEFAULT_MODEL_ALIASES = ["whisper-1"]

class ApiError(Exception):
    def __init__(self, status: int, message: str, param: str = None, code: str = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.param = param
        self.code = code

    def to_response(self) -> JSONResponse:
        # Same shape as OpenAI's errors
        return JSONResponse(status_code=self.status, content={
            "error": {
                "message": self.message,
                "type": "invalid_request_error" if self.status < 500 else "server_error",
                "param": self.param,
                "code": self.code
            }
        })

def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()

    if normalized in ["true", "1", "yes", "on"]:
        return True
    elif normalized in ["false", "0", "no", "off"]:
        return False
    raise ValueError("expected true or false")

def _optional(parser: Callable[[str], Any]) -> Callable[[str], Any]:
    # An empty value or "none" means None, which the UI allows for these fields
    return lambda value: None if value.strip().lower() in ["", "none", "null"] else parser(value)

def _optional_text(value: str) -> Optional[str]:
    return value if len(value) > 0 else None

def _choice(values: List[str]) -> Callable[[str], str]:
    def parse(value: str):
        if value not in values:
            raise ValueError("expected one of " + ", ".join(values))
        return value
    return parse

# The whisper-webui options that can be sent as form fields, and how to parse them
OPTIONS: Dict[str, Callable[[str], Any]] = {
    "task": _choice(TASK_VALUES),

    # VAD
    "vad": _choice(VAD_VALUES),
    "vad_merge_window": float,
    "vad_max_merge_size": float,
    "vad_padding": float,
    "vad_prompt_window": float,
    "vad_initial_prompt_mode": _choice(VAD_INITIAL_PROMPT_MODE_VALUES),

    # Word timestamps
    "word_timestamps": _parse_bool,
    "highlight_words": _parse_bool,
    "prepend_punctuations": str,
    "append_punctuations": str,

    # Decoding
    "initial_prompt": _optional_text,
    "temperature": float,
    "best_of": int,
    "beam_size": int,
    "patience": _optional(float),
    "length_penalty": _optional(float),
    "suppress_tokens": str,
    "condition_on_previous_text": _parse_bool,
    "fp16": _parse_bool,
    "temperature_increment_on_fallback": _optional(float),
    "compression_ratio_threshold": float,
    "logprob_threshold": float,
    "no_speech_threshold": float,

    # Diarization
    "diarization": _parse_bool,
    "diarization_speakers": int,
    "diarization_min_speakers": int,
    "diarization_max_speakers": int,
}

# Options default to the config (what the Full tab starts with), except that a clip is transcribed as sent, like
# OpenAI does, and diarization must be asked for
API_DEFAULTS = {
    "vad": "none",
    "diarization": False,
}

class TranscriptionRequest:
    def __init__(self, model: str, language: Optional[str], response_format: str, granularities: List[str],
                 options: Dict[str, Any]):
        self.model = model
        # Language name in lower case, as the UI passes it, or None to detect the language
        self.language = language
        self.response_format = response_format
        self.granularities = granularities
        self.options = options

def parse_request(form, app_config: ApplicationConfig) -> TranscriptionRequest:
    """
    Reads the form fields of a request (anything with get() and getlist(), such as Starlette's FormData),
    filling in defaults. Fields that aren't known are ignored, so that clients may send newer OpenAI fields.
    """
    options = { name: API_DEFAULTS[name] if name in API_DEFAULTS else getattr(app_config, name) for name in OPTIONS }

    for name, parser in OPTIONS.items():
        value = form.get(name)

        if value is None:
            continue
        if not isinstance(value, str):
            raise ApiError(400, f"{name} must be a text field", param=name)
        try:
            options[name] = parser(value)
        except ValueError as e:
            raise ApiError(400, f"Invalid value for {name}: {e}", param=name)

    # OpenAI's prompt is whisper-webui's initial prompt
    prompt = form.get("prompt")

    if prompt is not None:
        if form.get("initial_prompt") is not None:
            raise ApiError(400, "Send either prompt or initial_prompt, not both", param="prompt")
        options["initial_prompt"] = _optional_text(prompt)

    if options["temperature_increment_on_fallback"] is not None and options["temperature_increment_on_fallback"] <= 0:
        raise ApiError(400, "temperature_increment_on_fallback must be positive", param="temperature_increment_on_fallback")

    granularities = form.getlist("timestamp_granularities[]") + form.getlist("timestamp_granularities")

    for granularity in granularities:
        if granularity not in TIMESTAMP_GRANULARITIES:
            raise ApiError(400, f"Invalid timestamp granularity: {granularity}", param="timestamp_granularities")
    if "word" in granularities:
        options["word_timestamps"] = True

    response_format = form.get("response_format") or "json"

    if response_format not in RESPONSE_FORMATS:
        raise ApiError(400, f"Invalid response_format {response_format}, expected one of " + ", ".join(RESPONSE_FORMATS),
                       param="response_format")

    return TranscriptionRequest(model=resolve_model(form.get("model"), app_config),
                                language=resolve_language(form.get("language"), app_config),
                                response_format=response_format,
                                granularities=granularities if len(granularities) > 0 else ["segment"],
                                options=options)

def resolve_model(name: Optional[str], app_config: ApplicationConfig) -> str:
    if not name or name in DEFAULT_MODEL_ALIASES:
        return app_config.default_model_name

    # Unknown names are refused rather than loaded, as models stay in memory until the app exits
    model_names = app_config.get_model_names(app_config.whisper_implementation)

    if name not in model_names:
        raise ApiError(404, f"The model {name} does not exist. Available models: " + ", ".join(model_names),
                       param="model", code="model_not_found")
    return name

def resolve_language(value: Optional[str], app_config: ApplicationConfig) -> Optional[str]:
    """
    Accepts a language code (as OpenAI does) or a name, and returns the name in lower case, as the UI passes it.
    """
    if not value:
        value = app_config.language

        if not value:
            return None

    normalized = value.strip().lower()

    for language in LANGUAGES:
        if normalized == language.code or normalized == language.name.lower():
            return language.name.lower()
    raise ApiError(400, f"Unsupported language: {value}", param="language")

def create_vad_options(options: Dict[str, Any]) -> VadOptions:
    return VadOptions(options["vad"], options["vad_merge_window"], options["vad_max_merge_size"], options["vad_padding"],
                      options["vad_prompt_window"], options["vad_initial_prompt_mode"])

def create_decode_options(options: Dict[str, Any]) -> Dict[str, Any]:
    # Same as transcribe_webui_full_progress
    temperature = options["temperature"]
    temperature_increment_on_fallback = options["temperature_increment_on_fallback"]

    if temperature_increment_on_fallback is not None:
        temperature = tuple(np.arange(temperature, 1.0 + 1e-6, temperature_increment_on_fallback))
    else:
        temperature = [temperature]

    decode_options = { name: options[name] for name in [
        "initial_prompt", "best_of", "beam_size", "patience", "length_penalty", "suppress_tokens",
        "condition_on_previous_text", "fp16", "compression_ratio_threshold", "logprob_threshold", "no_speech_threshold",
        "word_timestamps", "prepend_punctuations", "append_punctuations"
    ]}
    decode_options["temperature"] = temperature
    return decode_options

def create_response_body(result: dict, request: TranscriptionRequest) -> Union[dict, str]:
    """
    Returns a dictionary for the JSON formats, and a string for the others.
    """
    segments = result.get("segments", [])

    # Segments carry their own leading spaces where the language uses them, so join them directly
    text = "".join([segment["text"] for segment in segments]).strip()

    if request.response_format == "json":
        return { "text": text }
    elif request.response_format == "text":
        return text
    elif request.response_format in ["srt", "vtt"]:
        # Same lines as the UI's subtitle downloads
        writer = write_srt if request.response_format == "srt" else write_vtt
        stream = StringIO()
        writer(segments, file=stream, maxLineWidth=get_max_line_width(result.get("language")),
               highlight_words=request.options["highlight_words"])
        return stream.getvalue()

    body = {
        "task": request.options["task"],
        "language": _language_name(result.get("language")),
        "duration": result.get("duration"),
        "text": text
    }

    if request.granularities != ["word"]:
        body["segments"] = [_create_segment(index, segment) for index, segment in enumerate(segments)]

    if request.options["word_timestamps"]:
        body["words"] = [{
            "word": word["word"],
            "start": word["start"],
            "end": word["end"]
        } for segment in segments for word in segment.get("words") or []]
    return body

def _create_segment(index: int, segment: dict) -> dict:
    result = {
        "id": index,
        "seek": 0,
        "start": segment["start"],
        "end": segment["end"],
        "text": segment["text"]
    }

    # Not in OpenAI's format
    if segment.get("longest_speaker") is not None:
        result["speaker"] = segment["longest_speaker"]
    return result

def _language_name(code: Optional[str]) -> Optional[str]:
    # OpenAI returns the name in lower case
    for language in LANGUAGES:
        if language.code == code:
            return language.name.lower()
    return code

def _save_upload(upload: UploadFile) -> str:
    # Keep the extension, but nothing else from the client's file name
    suffix = os.path.splitext(upload.filename or "")[1]

    if not re.fullmatch(r"\.[A-Za-z0-9]{1,10}", suffix):
        suffix = ""

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as target:
        shutil.copyfileobj(upload.file, target)
        return target.name

class OpenAiApi:
    def __init__(self, transcriber, app_config: ApplicationConfig):
        # A WhisperTranscriber from app.py
        self.transcriber = transcriber
        self.app_config = app_config

        # One transcription at a time, so that concurrent first requests don't each load a model
        self.lock = threading.Lock()

        # Separate from the UI's, which a UI job may clean up while a request is using it
        self.diarization: DiarizationContainer = None

    def check_authorization(self, header: Optional[str]):
        if not self.app_config.api_key:
            return
        expected = ("Bearer " + self.app_config.api_key).encode("utf-8")

        if header is None or not secrets.compare_digest(header.encode("utf-8"), expected):
            raise ApiError(401, "Invalid API key", code="invalid_api_key")

    def check_diarization(self, request: TranscriptionRequest):
        if not request.options["diarization"]:
            return
        if not Diarization.has_libraries():
            raise ApiError(400, "Diarization is not available on this server (pyannote.audio is not installed)",
                           param="diarization")
        if not self.app_config.auth_token and not os.environ.get("HK_ACCESS_TOKEN"):
            raise ApiError(400, "Diarization is not available on this server (no HuggingFace token)",
                           param="diarization")

    def transcribe(self, audio_path: str, request: TranscriptionRequest) -> dict:
        options = request.options

        with self.lock:
            model = create_whisper_container(whisper_implementation=self.app_config.whisper_implementation,
                                             model_name=request.model, compute_type=self.app_config.compute_type,
                                             cache=self.transcriber.model_cache, models=self.app_config.models)
            result = self.transcriber.transcribe_audio(model, audio_path, request.language, options["task"],
                                                       create_vad_options(options), **create_decode_options(options))
            if options["diarization"]:
                result = self._diarize(audio_path, result, options)

        # The VAD transcriptions don't report it
        if result.get("duration") is None:
            result["duration"] = get_audio_duration(audio_path)
        return result

    def _diarize(self, audio_path: str, result: dict, options: Dict[str, Any]) -> dict:
        if self.diarization is None:
            self.diarization = DiarizationContainer(auth_token=self.app_config.auth_token, enable_daemon_process=True,
                                                    auto_cleanup_timeout_seconds=self.app_config.diarization_process_timeout,
                                                    cache=self.transcriber.model_cache)
        entries = list(self.diarization.run(audio_path, num_speakers=options["diarization_speakers"],
                                            min_speakers=options["diarization_min_speakers"],
                                            max_speakers=options["diarization_max_speakers"]))
        return self.diarization.mark_speakers(entries, result)

    def close(self):
        if self.diarization is not None:
            self.diarization.cleanup()
            self.diarization = None

def is_openai_api_enabled(app_config: ApplicationConfig) -> bool:
    """
    Unless openai_api says otherwise, the endpoint is only served with an API key: a server that protects the UI
    some other way, such as a proxy guarding only Gradio's own endpoints, shouldn't gain an open one by updating.
    """
    if app_config.openai_api is not None:
        return app_config.openai_api
    return bool(app_config.api_key)

def register_openai_api(app: FastAPI, transcriber, app_config: ApplicationConfig) -> OpenAiApi:
    """
    Adds the endpoint to the app's FastAPI server. Requests don't go through Gradio's queue.
    """
    api = OpenAiApi(transcriber, app_config)

    @app.post(API_PATH)
    async def create_transcription(request: Request):
        try:
            # Before reading the upload
            api.check_authorization(request.headers.get("authorization"))
            form = await request.form()

            try:
                upload = form.get("file")

                if not isinstance(upload, UploadFile):
                    raise ApiError(400, "Missing file", param="file")
                transcription_request = parse_request(form, app_config)
                api.check_diarization(transcription_request)

                audio_path = await run_in_threadpool(_save_upload, upload)
            finally:
                await form.close()

            try:
                if os.path.getsize(audio_path) == 0:
                    raise ApiError(400, "The file is empty", param="file")
                result = await run_in_threadpool(api.transcribe, audio_path, transcription_request)
            finally:
                os.remove(audio_path)

            body = create_response_body(result, transcription_request)
            return JSONResponse(body) if isinstance(body, dict) else PlainTextResponse(body)

        except ApiError as e:
            return e.to_response()
        except ClientDisconnect:
            return Response(status_code=499)
        except Exception as e:
            traceback.print_exc()
            return ApiError(500, str(e)).to_response()

    print("OpenAI-compatible transcription API at " + (app_config.server_root or "") + API_PATH +
          (" (requires the API key)" if app_config.api_key else " (no API key - open to anyone who can reach the server)"))
    return api
