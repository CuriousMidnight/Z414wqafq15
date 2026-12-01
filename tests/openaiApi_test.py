import io
import os
import sys
import unittest
import wave

sys.path.append('../whisper-webui')

from fastapi import FastAPI
from starlette.datastructures import FormData
from starlette.testclient import TestClient

from src.config import ApplicationConfig, ModelConfig
from src.modelCache import ModelCache
from src.openaiApi import ApiError, TranscriptionRequest, create_decode_options, create_response_body, \
                          is_openai_api_enabled, parse_request, register_openai_api, resolve_language, resolve_model

def create_config(**kwargs):
    models = [ ModelConfig("base", "base"), ModelConfig("large-v3", "large-v3") ]
    values = dict(whisper_implementation="dummy", default_model_name="large-v3",
                  vad_initial_prompt_mode="prepend_first_segment", beam_size=5, temperature=0,
                  temperature_increment_on_fallback=0.2)
    values.update(kwargs)
    return ApplicationConfig(models, **values)

def create_wav(seconds: float = 1) -> bytes:
    data = io.BytesIO()

    with wave.open(data, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(16000)
        file.writeframes(b"\x00\x00" * int(16000 * seconds))
    return data.getvalue()

def create_request(response_format: str = "json", granularities = ["segment"], **options) -> TranscriptionRequest:
    values = dict(task="transcribe", word_timestamps=False, highlight_words=False)
    values.update(options)
    return TranscriptionRequest("large-v3", "japanese", response_format, granularities, values)

class TestEnabled(unittest.TestCase):
    def test_served_only_with_a_key_unless_configured(self):
        self.assertFalse(is_openai_api_enabled(create_config()))
        self.assertTrue(is_openai_api_enabled(create_config(api_key="secret")))
        self.assertTrue(is_openai_api_enabled(create_config(openai_api=True)))
        self.assertFalse(is_openai_api_enabled(create_config(openai_api=False, api_key="secret")))

class TestParseRequest(unittest.TestCase):
    def test_defaults_come_from_config_except_vad_and_diarization(self):
        request = parse_request(FormData(), create_config(default_vad="silero-vad", diarization=True, beam_size=3))

        self.assertEqual(request.model, "large-v3")
        self.assertIsNone(request.language)
        self.assertEqual(request.response_format, "json")
        self.assertEqual(request.granularities, ["segment"])
        self.assertEqual(request.options["vad"], "none")
        self.assertFalse(request.options["diarization"])
        self.assertEqual(request.options["beam_size"], 3)
        self.assertFalse(request.options["word_timestamps"])

    def test_parses_options(self):
        request = parse_request(FormData([
            ("vad", "silero-vad"), ("vad_merge_window", "2.5"), ("beam_size", "1"), ("word_timestamps", "True"),
            ("condition_on_previous_text", "false"), ("patience", "none"), ("temperature_increment_on_fallback", ""),
            ("vad_initial_prompt_mode", "prepend_all_segments"), ("task", "translate")
        ]), create_config())

        self.assertEqual(request.options["vad"], "silero-vad")
        self.assertEqual(request.options["vad_merge_window"], 2.5)
        self.assertEqual(request.options["beam_size"], 1)
        self.assertTrue(request.options["word_timestamps"])
        self.assertFalse(request.options["condition_on_previous_text"])
        self.assertIsNone(request.options["patience"])
        self.assertIsNone(request.options["temperature_increment_on_fallback"])
        self.assertEqual(request.options["vad_initial_prompt_mode"], "prepend_all_segments")
        self.assertEqual(request.options["task"], "translate")

    def test_invalid_values_name_the_field(self):
        for name, value in [("beam_size", "abc"), ("vad", "webrtc"), ("word_timestamps", "maybe"),
                            ("response_format", "xml"), ("timestamp_granularities[]", "token"),
                            ("temperature_increment_on_fallback", "0")]:
            with self.assertRaises(ApiError, msg=name) as context:
                parse_request(FormData([(name, value)]), create_config())
            self.assertEqual(context.exception.status, 400)
            self.assertIn(context.exception.param, name)

    def test_prompt_is_the_initial_prompt(self):
        request = parse_request(FormData([("prompt", "前の文")]), create_config())
        self.assertEqual(request.options["initial_prompt"], "前の文")

        with self.assertRaises(ApiError):
            parse_request(FormData([("prompt", "a"), ("initial_prompt", "b")]), create_config())

    def test_word_granularity_enables_word_timestamps(self):
        request = parse_request(FormData([("timestamp_granularities", "word")]), create_config())

        self.assertTrue(request.options["word_timestamps"])
        self.assertEqual(request.granularities, ["word"])

    def test_ignores_unknown_fields(self):
        request = parse_request(FormData([("stream", "true"), ("include[]", "logprobs")]), create_config())
        self.assertEqual(request.response_format, "json")

    def test_temperature_falls_back_like_the_full_tab(self):
        options = parse_request(FormData([("temperature", "0.4")]), create_config()).options
        self.assertEqual([round(value, 1) for value in create_decode_options(options)["temperature"]], [0.4, 0.6, 0.8, 1.0])

        options = parse_request(FormData([("temperature", "0.4"), ("temperature_increment_on_fallback", "none")]), create_config()).options
        self.assertEqual(create_decode_options(options)["temperature"], [0.4])

class TestResolve(unittest.TestCase):
    def test_model(self):
        config = create_config()

        self.assertEqual(resolve_model(None, config), "large-v3")
        self.assertEqual(resolve_model("whisper-1", config), "large-v3")
        self.assertEqual(resolve_model("base", config), "base")

        with self.assertRaises(ApiError) as context:
            resolve_model("gpt-transcribe", config)
        self.assertEqual(context.exception.status, 404)
        self.assertEqual(context.exception.code, "model_not_found")

    def test_language(self):
        self.assertEqual(resolve_language("ja", create_config()), "japanese")
        self.assertEqual(resolve_language("Japanese", create_config()), "japanese")
        self.assertEqual(resolve_language("", create_config(language="English")), "english")
        self.assertIsNone(resolve_language(None, create_config()))

        with self.assertRaises(ApiError):
            resolve_language("xx", create_config())

class TestResponse(unittest.TestCase):
    JAPANESE = {
        "segments": [
            { "text": "こんにちは。", "start": 0.0, "end": 1.5, "words": [
                { "word": "こんにちは", "start": 0.0, "end": 1.2, "probability": 0.9 },
                { "word": "。", "start": 1.2, "end": 1.5, "probability": 0.9 } ] },
            { "text": "元気ですか？", "start": 1.5, "end": 3.0, "words": [], "longest_speaker": "SPEAKER_01" }
        ],
        "text": "こんにちは。 元気ですか？",
        "language": "ja",
        "duration": 3.0
    }

    def test_joins_segments_without_adding_spaces(self):
        self.assertEqual(create_response_body(self.JAPANESE, create_request()), { "text": "こんにちは。元気ですか？" })

        english = { "segments": [ { "text": " Hello.", "start": 0, "end": 1 }, { "text": " How are you?", "start": 1, "end": 2 } ] }
        self.assertEqual(create_response_body(english, create_request("text")), "Hello. How are you?")

    def test_verbose_json(self):
        body = create_response_body(self.JAPANESE, create_request("verbose_json"))

        self.assertEqual(body["language"], "japanese")
        self.assertEqual(body["duration"], 3.0)
        self.assertEqual(body["task"], "transcribe")
        self.assertEqual(body["segments"][1], { "id": 1, "seek": 0, "start": 1.5, "end": 3.0, "text": "元気ですか？", "speaker": "SPEAKER_01" })
        self.assertNotIn("speaker", body["segments"][0])
        self.assertNotIn("words", body)

    def test_verbose_json_with_words(self):
        body = create_response_body(self.JAPANESE, create_request("verbose_json", ["word"], word_timestamps=True))

        self.assertNotIn("segments", body)
        self.assertEqual(body["words"], [{ "word": "こんにちは", "start": 0.0, "end": 1.2 }, { "word": "。", "start": 1.2, "end": 1.5 }])

    def test_vtt(self):
        vtt = create_response_body(self.JAPANESE, create_request("vtt"))

        self.assertTrue(vtt.startswith("WEBVTT"))
        self.assertIn("00:01.500 --> 00:03.000\n(SPEAKER_01) 元気ですか？", vtt)

class FakeTranscriber:
    def __init__(self):
        self.model_cache = ModelCache()
        self.calls = []

    def transcribe_audio(self, model, audio_path, language, task, vadOptions, **decodeOptions):
        with open(audio_path, "rb") as file:
            self.calls.append(dict(model=model.model_name, path=audio_path, data=file.read(), language=language,
                                   task=task, vad=vadOptions.vad, decode=decodeOptions))
        return { "segments": [ { "text": "こんにちは", "start": 0.0, "end": 1.0, "words": [] } ], "language": "ja", "duration": 1.0 }

class TestRoute(unittest.TestCase):
    def setUp(self):
        self.transcriber = FakeTranscriber()
        app = FastAPI()
        register_openai_api(app, self.transcriber, create_config(api_key="secret"))
        self.client = TestClient(app)

    def post(self, headers = { "Authorization": "Bearer secret" }, **data):
        return self.client.post("/v1/audio/transcriptions", headers=headers, data=data,
                                files={ "file": ("segment.m4a", b"audio", "audio/mp4") })

    def test_requires_the_api_key(self):
        for headers in [{}, { "Authorization": "Bearer wrong" }]:
            response = self.post(headers)

            self.assertEqual(response.status_code, 401)
            self.assertEqual(response.json()["error"]["code"], "invalid_api_key")
        self.assertEqual(self.transcriber.calls, [])

    def test_transcribes_the_upload(self):
        response = self.post(model="large-v3", language="ja", prompt="前の文", response_format="verbose_json",
                             **{ "timestamp_granularities[]": "segment" })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["segments"][0]["text"], "こんにちは")

        call = self.transcriber.calls[0]
        self.assertEqual(call["model"], "large-v3")
        self.assertEqual(call["data"], b"audio")
        self.assertTrue(call["path"].endswith(".m4a"))
        self.assertEqual(call["language"], "japanese")
        self.assertEqual(call["task"], "transcribe")
        self.assertEqual(call["vad"], "none")
        self.assertEqual(call["decode"]["initial_prompt"], "前の文")
        self.assertFalse(os.path.exists(call["path"]))

    def test_unknown_model(self):
        response = self.post(model="gpt-transcribe")

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "model_not_found")

    def test_missing_file(self):
        response = self.client.post("/v1/audio/transcriptions", headers={ "Authorization": "Bearer secret" }, data={ "model": "base" })
        self.assertEqual(response.status_code, 400)

class TestRouteWithTranscriber(unittest.TestCase):
    def test_transcribes_with_the_dummy_implementation(self):
        # Imported here, as the app module loads Gradio
        from app import WhisperTranscriber

        config = create_config()
        app = FastAPI()
        register_openai_api(app, WhisperTranscriber(app_config=config), config)

        response = TestClient(app).post("/v1/audio/transcriptions", data={ "response_format": "text" },
                                        files={ "file": ("segment.wav", create_wav(), "audio/wav") })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text, "Dummy text for segment 0")

if __name__ == '__main__':
    unittest.main()
