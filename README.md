# AI Study Assistant

A mini app that turns text into a summary, study cards or study recommendations using a Transformer model (`Qwen/Qwen2.5-1.5B-Instruct`) running on PyTorch, with a Gradio interface.

## Architecture
`app.py` (UI) -> `assistant.py` (templates, validation, inference) -> model

## Run
```bash
pip install -r requirements.txt
python app.py
```
Open the printed link. A GPU (Google Colab T4) is recommended. The first run downloads the model. The share link is public while the app runs; do not enter private data.

## Test
```bash
python -m unittest
```
This checks templates and input validation only. To test the model manually, pick each sample with each task, then try empty input.

## Limitations
The model can give wrong or badly formatted answers. Output is limited to 300 tokens and 90 seconds.
