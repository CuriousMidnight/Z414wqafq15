# Running Whisper on Google Colab

If you don't have a decent GPU or any experience in running command-line applications, you can run Whisper WebUI directly on Google Colab using a free T4 GPU:

* [Colab Notebook (`colab.ipynb`)](../colab.ipynb)
* [Google Colab - Whisper WebUI GPU (legacy)](https://colab.research.google.com/drive/1qeTSvi7Bt_5RMm88ipW4fkcsMOKlDDss?usp=sharing)
* [Screenshots](https://imgur.com/a/ZfY6uBO)

The runtime (`Runtime -> Change runtime type -> Hardware accelerator`) should be set to **T4 GPU**.

Then, sign in to Google if you haven't already, and click **Connect** at the top right.

Run the setup cells in [colab.ipynb](../colab.ipynb) (or clone the repository and install dependencies with `pip install -r requirements-fasterWhisper.txt` or `pip install -r requirements.txt`).

Once dependencies are installed, run the WebUI with `--share True`:
```bash
python app.py --whisper_implementation faster-whisper --input_audio_max_duration -1 --share True
```
This will launch the WebUI and print a public `gradio.live` link (expires in 72 hours).

The audio length in this version is not restricted, and `faster-whisper` with `float16` runs efficiently on the T4 GPU (16 GB VRAM), including the `large-v3` model. Note that the first run will take a moment to download the model weights.

Once you're done, interrupt the cell execution to stop the WebUI, and disconnect/terminate the runtime (`Runtime -> Manage sessions`) to avoid using up your compute units.