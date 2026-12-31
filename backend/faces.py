"""Photo -> faces -> emotion of every face. The app, the notebook and the examples use the same functions."""
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

FILES = Path(__file__).resolve().parent.parent / "model" / "download"
MAX_PIXELS = 16_000_000   # the page itself sends at most 1280 x 1280
SIZE, FACE = 640, 112     # input of the detector and of the emotion network
SURE, OVERLAP, MOST = 0.35, 0.5, 20   # MOST: faces in one answer


@lru_cache(maxsize=1)
def model():
    """Both networks: YOLOv8n finds faces, EfficientNet-B0 reads one face"""
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.enable_cpu_mem_arena = False   # give memory back after every photo
    if not (FILES / "emotion.onnx").exists():
        raise FileNotFoundError("The model is not here yet: python fetch.py")
    return [ort.InferenceSession(str(FILES / name), options, providers=["CPUExecutionProvider"]) for name in ("detector.onnx", "emotion.onnx")]


def open_photo(data):
    """Bytes -> picture, the right way up. Raises an error if it is not a photo."""
    image = Image.open(BytesIO(data), formats=["JPEG", "PNG", "WEBP", "GIF", "BMP"])
    image.draft("RGB", (1280, 1280))   # a large JPEG is read in a smaller size, this saves memory
    if image.width * image.height > MAX_PIXELS:
        raise ValueError("too many pixels")
    image = ImageOps.exif_transpose(image)
    image.thumbnail((1280, 1280))
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    return image if image.mode == "RGB" else image.convert("RGB")


def overlap(box, others):
    """Shared area of a box with other boxes, from 0 to 1. A box is left, top, right, bottom."""
    corner1, corner2 = np.maximum(box[:2], others[:, :2]), np.minimum(box[2:], others[:, 2:])
    both = np.prod(np.clip(corner2 - corner1, 0, None), 1)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return both / (area(box) + area(others) - both + 1e-9)


def find(image, sure=SURE):
    """Boxes of the faces in pixels of the photo, and how sure the detector is. The photo is put on a grey square of 640 px."""
    k = SIZE / max(image.size)
    small = image.resize([max(1, round(side * k)) for side in image.size], Image.Resampling.BILINEAR)
    square, left, top = Image.new("RGB", (SIZE, SIZE), (114, 114, 114)), (SIZE - small.width) // 2, (SIZE - small.height) // 2
    square.paste(small, (left, top))
    x = np.asarray(square, np.float32).transpose(2, 0, 1)[None] / 255
    found = model()[0].run(None, {"images": x})[0][0].T   # middle x, middle y, width, height, chance
    found = found[found[:, 4] >= sure]
    found = found[np.argsort(-found[:, 4])]
    boxes = np.concatenate([found[:, :2] - found[:, 2:4] / 2, found[:, :2] + found[:, 2:4] / 2], 1)
    keep, left_over = [], np.arange(len(boxes))
    while len(left_over):   # of boxes over one another only the surest stays
        first, left_over = left_over[0], left_over[1:]
        keep.append(first)
        left_over = left_over[overlap(boxes[first], boxes[left_over]) < OVERLAP]
    boxes = (boxes[keep] - [left, top, left, top]) / k
    return np.clip(boxes, 0, [*image.size, *image.size]), found[keep, 4]


def find_twice(image):
    """A face that fills the whole photo is easier to find when there is empty space around it, so that is the second try"""
    boxes, sure = find(image)
    if len(boxes):
        return boxes, sure
    w, h = image.size
    wide = Image.new("RGB", (2 * w, 2 * h), (114, 114, 114))
    wide.paste(image, (w // 2, h // 2))
    boxes, sure = find(wide)
    return np.clip(boxes - [w // 2, h // 2, w // 2, h // 2], 0, [w, h, w, h]), sure


def cut(image, box):
    """A square around the face, grey, 48 x 48: this is how the photos of FER2013 look"""
    side = max(box[2] - box[0], box[3] - box[1])
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return image.crop([round(v) for v in (x - side / 2, y - side / 2, x + side / 2, y + side / 2)]).convert("L").resize((48, 48), Image.Resampling.BILINEAR)


def feelings(faces):
    """Chance of every emotion for a list of grey faces"""
    batch = np.stack([np.asarray(f.convert("L").resize((FACE, FACE), Image.Resampling.BILINEAR), np.float32) / 255 for f in faces])
    logits = np.concatenate([model()[1].run(None, {"face": np.repeat((batch[i:i + 8, None] - 0.5) / 0.25, 3, 1)})[0] for i in range(0, len(batch), 8)])
    chance = np.exp(logits - logits.max(1, keepdims=True))
    return chance / chance.sum(1, keepdims=True)
