import sys
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.app import app  # noqa: E402

client = TestClient(app)


def send(data, status=200):
    reply = client.post("/api/predict", content=data, headers={"Content-Type": "image/jpeg"})
    assert reply.status_code == status, reply.text
    return reply.json()


def picture(mode="RGB", size=(300, 200), colour=0, kind="PNG"):
    out = BytesIO()
    Image.new(mode, size, colour).save(out, kind)
    return out.getvalue()


def example(name):
    return (ROOT / "static" / "examples" / f"{name}.jpg").read_bytes()


def test_pages():
    assert client.get("/").status_code == 200
    facts = client.get("/api/report").json()["facts"]
    assert facts["accuracy"] > facts["base_accuracy"] and facts["face_f1"] > facts["face_base_f1"]


def test_six_faces():
    faces = send(example("group"))["faces"]
    assert len(faces) == 6
    for x in client.get("/api/report").json()["examples"][0]["faces"]:
        found = [f for f in faces if abs(f["box"][0] + f["box"][2] / 2 - x["x"]) < 0.1 and abs(f["box"][1] + f["box"][3] / 2 - x["y"]) < 0.1]
        assert len(found) == 1 and found[0]["emotions"][0]["name"] == x["true"]


def test_one_face():
    for name in ("happy", "surprised", "angry", "sad"):
        faces = send(example(name))["faces"]
        assert len(faces) == 1 and faces[0]["emotions"][0]["name"] == name
        assert abs(sum(e["score"] for e in faces[0]["emotions"]) - 1) < 1e-3


def test_a_face_that_fills_the_photo():
    out = BytesIO()
    Image.open(BytesIO(example("happy"))).crop((48, 48, 240, 240)).save(out, "PNG")
    assert send(out.getvalue())["faces"][0]["emotions"][0]["name"] == "happy"


def test_photos_without_faces():
    for data in (picture(), picture("L"), picture("RGBA"), picture("P"), picture(size=(1, 1)), picture(size=(4000, 10)), picture(size=(9000, 6000), kind="JPEG"), picture(kind="WEBP")):
        assert send(data)["faces"] == []


def test_not_a_photo():
    for data in (b"", b"hello", picture()[:60], picture(size=(5000, 5000))):
        assert send(data, 422)["detail"] == "no_photo"
    assert send(b"\0" * 8_100_000, 413)["detail"] == "big"
