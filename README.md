# What does the face say?

Take a photo. The app finds every face and names one of seven emotions.

| | Simple way | Network |
|---|---|---|
| Emotion, 7,178 test faces, correct | 37.9% (logistic regression on pixels) | **70.1%** (EfficientNet-B0) |
| Finding faces, 300 test photos, F1 | 32.1% (Haar, OpenCV) | **78.2%** (YOLOv8n) |

## Run it on your computer

You need Python 3.12. In this folder:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python fetch.py                  # downloads the model, 29 MB, once
uvicorn backend.app:app --port 8000
```

Then open http://localhost:8000. To run the tests, open the notebook or train again:

```bash
pip install -r requirements-train.txt
pytest
python train/train.py
```

`train/train.py` needs a graphics card (about 50 minutes on a Tesla T4) and downloads 2 GB. The notebook works on a CPU.

## Data

- FER2013 pictures, I. Goodfellow and others, 2013. Mirror marked MIT: https://huggingface.co/datasets/Teen-Different/Facial-Expression. The pictures were collected from the web.
- WIDER FACE, S. Yang and others, 2016, CC BY-NC-ND 4.0 (non-commercial): https://huggingface.co/datasets/CUHK-CSE/wider_face
- The detector starts from Ultralytics YOLOv8n, AGPL-3.0: https://github.com/ultralytics/ultralytics

## Limits

The mark is about the look of a face, not about what the person feels. 3 answers of 10 are wrong. It was not measured apart for different ages and skin colours. Do not use it to judge people.

The detector file `detector.onnx` is under AGPL-3.0. Code: MIT, Jamshid Erkinov. Live: https://jamshidbek-ml.work/face-emotion
