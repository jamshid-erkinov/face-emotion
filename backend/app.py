"""Faces on a photo and their emotions. API and page.   uvicorn backend.app:app"""
import asyncio
import json
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles

from .faces import MOST, cut, feelings, find_twice, model, open_photo

ROOT = Path(__file__).resolve().parent.parent
MEMORY_MB = 180   # measured, with both networks in memory and a large photo
MAX_BYTES = 8_000_000
app = FastAPI(title="Faces and emotions")
one_at_a_time = asyncio.Lock()


async def work(function, *args):
    """The model runs in a thread, one visitor at a time. The website puts its own version here, shared by all its apps."""
    async with one_at_a_time:
        return await run_in_threadpool(function, *args)


@lru_cache(maxsize=1)
def report_data():
    report = json.loads((ROOT / "model" / "report.json").read_text())
    report["facts"] |= {"face_" + k: v for k, v in report["facts"].pop("detector").items()}
    return report | {"examples": json.loads((ROOT / "model" / "examples.json").read_text())}


def answer(data):
    try:
        image = open_photo(data)
    except Exception:   # Pillow raises many kinds of errors for a broken file
        raise HTTPException(422, "no_photo")
    try:
        boxes, sure = find_twice(image)
    except FileNotFoundError as error:
        raise HTTPException(503, str(error))
    boxes, labels, (w, h) = boxes[:MOST], report_data()["labels"], image.size
    chances = feelings([cut(image, box) for box in boxes]) if len(boxes) else []
    return {"faces": [{"box": [float(v) for v in (a / w, b / h, (c - a) / w, (d - b) / h)], "sure": float(s),
                       "emotions": [{"name": labels[i], "score": float(chance[i])} for i in chance.argsort()[::-1]]}
                      for (a, b, c, d), s, chance in zip(boxes, sure, chances)]}


@app.get("/api/report")
async def report():
    return report_data()


@app.get("/api/ready")
async def ready():
    return {"ready": model.cache_info().currsize > 0}


@app.post("/api/predict")
async def predict(request: Request):
    data = bytearray()   # the photo stays in memory only
    async for part in request.stream():
        data += part
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "big")
    return await work(answer, bytes(data))


app.mount("/", StaticFiles(directory=ROOT / "static", html=True))
