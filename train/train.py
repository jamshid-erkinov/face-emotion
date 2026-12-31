"""Train both networks of the app: YOLOv8n finds faces, EfficientNet-B0 names one of seven emotions.

    python train/train.py          # needs a graphics card (about 50 minutes on a Tesla T4); writes model/

The models of the app were trained with this code on Kaggle; model/report.json holds the numbers of that run.
Data, comes from Hugging Face by itself: FER2013 pictures (mirror Teen-Different/Facial-Expression, marked MIT) and
WIDER FACE (S. Yang and others, 2016), CC BY-NC-ND 4.0. The detector starts from Ultralytics YOLOv8n, AGPL-3.0.
"""
import json
import random
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.faces import FACE, feelings, find, overlap  # noqa: E402

MODEL, RAW = ROOT / "model", ROOT / "data" / "raw"
NAMES = ["angry", "disgusted", "fearful", "happy", "neutral", "sad", "surprised"]
SIZE, EPOCHS, SPEED = 128, 25, 8e-4
SOURCE = ("faces: WIDER FACE, CC BY-NC-ND 4.0; emotions: FER2013 images (mirror Teen-Different/Facial-Expression, marked MIT); "
          "detector: Ultralytics YOLOv8n, AGPL-3.0")


def unpack(repo, name, folder):
    if not (RAW / folder).exists():
        from huggingface_hub import hf_hub_download
        zipfile.ZipFile(hf_hub_download(repo, name, repo_type="dataset")).extractall(RAW / folder)
    return RAW / folder


# ---------- emotions

def emotions(part):
    """Grey faces of 48 x 48 pixels and their emotion (number in NAMES) from the authors' "train" or "test" part"""
    folder = unpack("Teen-Different/Facial-Expression", "Facial Expression Dataset.zip", "fer")
    files = [(p, i) for i, name in enumerate(NAMES) for p in sorted((folder / part / name).glob("*.png"))]
    return np.stack([np.asarray(Image.open(p).convert("L").resize((48, 48))) for p, _ in files]), np.array([i for _, i in files])


def scores(true, pred):
    return {"accuracy": 100 * float(accuracy_score(true, pred)), "f1": 100 * float(f1_score(true, pred, average="macro"))}


def baseline(x, y, x_test, y_test):
    """Logistic regression on the pixels"""
    flat = lambda a: a.reshape(len(a), -1).astype(np.float32) / 255
    return scores(y_test, LogisticRegression(C=0.01, max_iter=200).fit(flat(x), y).predict(flat(x_test)))


def finished(x):
    """Chances from the finished model with the code of the app"""
    return feelings([Image.fromarray(a) for a in x])


def split(count):
    """2,000 of the training faces are kept for choosing the epoch"""
    import torch
    torch.manual_seed(42)
    order = torch.randperm(count).numpy()
    return order[2000:], order[:2000]


def learn_emotions(x, y, train, val):
    import torch
    import torchvision
    net = torchvision.models.efficientnet_b0(weights="DEFAULT")
    net.classifier[-1] = torch.nn.Linear(net.classifier[-1].in_features, len(NAMES))
    net.cuda()
    x, y = torch.tensor(x, dtype=torch.float32)[:, None] / 255, torch.tensor(y)
    move = torchvision.transforms.Compose([torchvision.transforms.RandomHorizontalFlip(), torchvision.transforms.RandomAffine(12, (0.08, 0.08), (0.9, 1.1))])
    optimizer = torch.optim.AdamW(net.parameters(), lr=SPEED, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, SPEED, total_steps=EPOCHS * (len(train) // SIZE))

    def shape(a):
        a = torch.nn.functional.interpolate(a, (FACE, FACE), mode="bilinear", align_corners=False)
        return ((a - 0.5) / 0.25).repeat(1, 3, 1, 1)

    def predict(part):
        net.eval()
        with torch.no_grad():
            return torch.cat([net(shape(x[part[i:i + 256]].cuda())).argmax(1).cpu() for i in range(0, len(part), 256)]).numpy()

    best, kept = -1, None
    for epoch in range(EPOCHS):
        net.train()
        order = train[torch.randperm(len(train)).numpy()]
        for i in range(0, len(order) - SIZE + 1, SIZE):
            pick = order[i:i + SIZE]
            faces = torch.stack([move(a) for a in x[pick].cuda()])
            loss = torch.nn.functional.cross_entropy(net(shape(faces)), y[pick].cuda(), label_smoothing=0.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        right = scores(y[val].numpy(), predict(val))["accuracy"]
        print(f"epoch {epoch + 1}: validation accuracy {right:.1f}")
        if right > best:
            best, kept = right, {k: v.cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(kept)
    return net.eval().cpu()


# ---------- faces

def lists():
    """(photo, boxes) of WIDER FACE for training and for the test, mixed. A box is left, top, width, height."""
    folder, rng, parts = unpack("CUHK-CSE/wider_face", "data/wider_face_split.zip", "wider_lists"), random.Random(42), {}
    rng.sample(range(len(list((RAW / "fer" / "test").rglob("*.png")))), 40)   # the order in which the first run used the random numbers
    for part in ("train", "val"):
        rows, items, i = next(folder.rglob(f"wider_face_{part}_bbx_gt.txt")).read_text().split("\n"), [], 0
        while i < len(rows) and rows[i].strip():
            count = int(rows[i + 1])
            items.append((rows[i].strip(), [list(map(int, rows[i + 2 + k].split()[:4])) for k in range(count)]))
            i += 2 + max(count, 1)
        rng.shuffle(items)
        parts[part] = items
    return parts


def photos(part, count):
    """The first `count` photos that have a face larger than 8 pixels: path and boxes as left, top, right, bottom"""
    folder, out = unpack("CUHK-CSE/wider_face", f"data/WIDER_{part}.zip", f"wider_{part}"), []
    for name, boxes in lists()[part]:
        boxes = [[x, y, x + w, y + h] for x, y, w, h in boxes if w > 8 and h > 8]
        if boxes:
            out.append((folder / f"WIDER_{part}" / "images" / name, np.array(boxes, float)))
        if len(out) == count:
            return out


def hits(found, truth):
    """How many found boxes cover a real face by half or more; every face counts once"""
    left, count = truth.copy(), 0
    for box in np.asarray(found, float).reshape(-1, 4):
        if len(left) and (shared := overlap(box, left)).max() >= 0.5:
            left, count = np.delete(left, shared.argmax(), 0), count + 1
    return count


def rates(pairs):
    """pairs: (found boxes, real boxes) of every photo"""
    hit, said, real = (sum(v) for v in zip(*[(hits(a, b), len(a), len(b)) for a, b in pairs]))
    return {"precision": 100 * hit / max(said, 1), "recall": 100 * hit / real, "f1": 200 * hit / (said + real)}


def haar(path):
    """Baseline: the classic detector that comes with OpenCV (Viola and Jones, 2001)"""
    import cv2
    old = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return [(x, y, x + w, y + h) for x, y, w, h in old.detectMultiScale(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), 1.1, 5)]


def yolo_box(path):
    return find(Image.open(path).convert("RGB"), 0.25)[0]


def learn_faces():
    from ultralytics import YOLO
    folder = RAW / "yolo"
    for part, count, name in (("train", 6000, "train"), ("val", 1000, "val")):
        for kind in ("images", "labels"):
            (folder / kind / name).mkdir(parents=True, exist_ok=True)
        for path, boxes in photos(part, count):
            w, h = Image.open(path).size
            shutil.copy(path, folder / "images" / name / path.name)
            rows = [f"0 {(a + c) / 2 / w:.6f} {(b + d) / 2 / h:.6f} {(c - a) / w:.6f} {(d - b) / h:.6f}" for a, b, c, d in boxes]
            (folder / "labels" / name / f"{path.stem}.txt").write_text("\n".join(rows))
    (RAW / "face.yaml").write_text(f"path: {folder}\ntrain: images/train\nval: images/val\nnames: [face]\n")
    YOLO("yolov8n.pt").train(data=str(RAW / "face.yaml"), epochs=20, imgsz=640, batch=32, seed=42, device=0, plots=False, project=str(RAW / "runs"), name="face", exist_ok=True)
    best = YOLO(RAW / "runs" / "face" / "weights" / "best.pt")
    test = best.val(data=str(RAW / "face.yaml"), imgsz=640, device=0, plots=False)
    shutil.copy(best.export(format="onnx", imgsz=640, simplify=False, opset=17), MODEL / "download" / "detector.onnx")
    return {"map50": 100 * float(test.box.map50), "map": 100 * float(test.box.map)}


def page_examples(x_test, y_test):
    """Photos for the page: six test faces on one sheet, then single ones. They are from 40 random test faces; 20 is a mistake of the model."""
    chosen, folder, out = random.Random(42).sample(range(len(x_test)), 40), ROOT / "static" / "examples", []
    folder.mkdir(exist_ok=True)
    for name, numbers, columns in (("group", [15, 35, 13, 26, 12, 32], 3), ("surprised", [35], 1), ("angry", [18], 1), ("sad", [26], 1), ("happy", [15], 1), ("fearful", [20], 1)):
        side, gap = 192, 48
        rows = len(numbers) // columns
        sheet, faces = Image.new("L", (columns * (side + gap) + gap, rows * (side + gap) + gap), 38), []
        for k, number in enumerate(numbers):
            i, x, y = chosen[number], gap + k % columns * (side + gap), gap + k // columns * (side + gap)
            sheet.paste(Image.fromarray(x_test[i]).resize((side, side), Image.Resampling.BICUBIC), (x, y))
            faces.append({"x": (x + side / 2) / sheet.width, "y": (y + side / 2) / sheet.height, "true": NAMES[y_test[i]]})
        sheet.save(folder / f"{name}.jpg", quality=88)
        out.append({"file": f"examples/{name}.jpg", "faces": faces})
    (MODEL / "examples.json").write_text(json.dumps(out, indent=1))


def main():
    import torch
    (MODEL / "download").mkdir(parents=True, exist_ok=True)
    (x, y), (x_test, y_test) = emotions("train"), emotions("test")
    train, val = split(len(x))
    base = baseline(x[train], y[train], x_test, y_test)
    net, file = learn_emotions(x, y, train, val), MODEL / "download" / "emotion.onnx"
    torch.onnx.export(net, torch.zeros(1, 3, FACE, FACE), str(file), input_names=["face"], output_names=["logits"],
                      dynamic_axes={"face": {0: "b"}, "logits": {0: "b"}}, opset_version=17, dynamo=False)
    found = learn_faces()
    test = sorted(photos("val", 1000), key=lambda p: p[0].name)[:300]
    start = time.time()
    mine = rates([(yolo_box(path), boxes) for path, boxes in test])
    print(f"{1000 * (time.time() - start) / len(test):.0f} ms for a photo")
    old = rates([(haar(path), boxes) for path, boxes in test])
    facts = {"train": len(train), "test": len(y_test), **scores(y_test, finished(x_test).argmax(1)), "mb": file.stat().st_size / 1e6, **{"base_" + k: v for k, v in base.items()},
             "detector": {"train": 6000, "val": 1000, **found, "mb": (MODEL / "download" / "detector.onnx").stat().st_size / 1e6, **mine, **{"base_" + k: v for k, v in old.items()}}}
    (MODEL / "report.json").write_text(json.dumps({"facts": facts, "labels": NAMES, "data": SOURCE}, indent=1))
    page_examples(x_test, y_test)
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
