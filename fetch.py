"""Downloads the model (29 MB) from Hugging Face into model/download. Run it once:   python fetch.py"""
import hashlib
import time
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/Jamshidbek0722/face-emotion/resolve/a4000c0778f6bf5113a8a913624f6de166f2cb75/"   # one fixed version
FILES = {   # name: SHA-256
    "detector.onnx": "d3ceb30405654621295eddb39538c10678bee02bc803814563a5861cffb010a6",
    "emotion.onnx": "8e10312f6e09000922b84f260e1c82f929ef96d8f24c375dc7f6c9e582162011",
}
FOLDER = Path(__file__).resolve().parent / "model" / "download"


def right(path, sha):
    return path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha


def fetch(name, sha):
    path = FOLDER / Path(name).name
    FOLDER.mkdir(parents=True, exist_ok=True)
    for pause in (0, 10, 30, 60, 120, 120):   # Hugging Face sometimes asks to wait
        if right(path, sha):
            return
        time.sleep(pause)
        try:
            urllib.request.urlretrieve(URL + name, path)
        except OSError as error:
            print(name, error)
    if not right(path, sha):
        raise SystemExit(f"{name} did not download, try again later")


if __name__ == "__main__":
    for name, sha in FILES.items():
        fetch(name, sha)
        print(FOLDER / Path(name).name)
