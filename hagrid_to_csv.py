import argparse
import csv
import io
import os
import random
import urllib.request
import zipfile

import mediapipe as mp
import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

REPO = "cj-mills/hagrid-sample-30k-384p"
ZIP_NAME = "hagrid-sample-30k-384p.zip"
MODEL_FILE = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# nama folder di zip -> label gesturmu
CLASS_MAP = {
    "fist": "idle",
    "one": "next",
    "peace": "prev",
    "palm": "blank",
    "like": "start",
}


def ensure_model():
    if not os.path.exists(MODEL_FILE):
        print("Mengunduh model hand_landmarker.task ...")
        try:
            urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
        except Exception as e:
            raise SystemExit(
                f"Gagal mengunduh model: {e}\n"
                f"Unduh manual dari {MODEL_URL}\n"
                f"lalu simpan sebagai {MODEL_FILE} di folder ini."
            )
    return os.path.abspath(MODEL_FILE)


def folder_to_class(folder):
    name = folder.replace("train_val_", "")
    return name if name in CLASS_MAP else None


def normalize(landmarks):
    pts = np.asarray(landmarks, dtype=np.float32)
    pts = pts - pts[0]
    scale = np.abs(pts).max()
    if scale == 0:
        return None
    return (pts / scale).flatten()


def extract(landmarker, pil_image):
    rgb = np.ascontiguousarray(np.array(pil_image.convert("RGB")))
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)
    if not result.hand_landmarks:
        return None
    lm = result.hand_landmarks[0]
    return normalize([[p.x, p.y, p.z] for p in lm])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=200)
    parser.add_argument("--out", default="gesture_features.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    model_path = ensure_model()
    zip_path = hf_hub_download(REPO, ZIP_NAME, repo_type="dataset")
    zf = zipfile.ZipFile(zip_path)

    by_class = {c: [] for c in CLASS_MAP}
    all_folders = set()
    for name in zf.namelist():
        if name.endswith("/"):
            continue
        parts = name.split("/")
        if len(parts) < 2:
            continue
        all_folders.add(parts[-2])
        if not name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        cls = folder_to_class(parts[-2])
        if cls:
            by_class[cls].append(name)

    if not any(by_class.values()):
        raise SystemExit(f"Folder kelas tidak cocok. Folder di zip: {sorted(all_folders)}")

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )

    rows = []
    with HandLandmarker.create_from_options(options) as landmarker:
        for cls, gesture in CLASS_MAP.items():
            files = by_class[cls]
            random.shuffle(files)
            ok = 0
            for name in files:
                img = Image.open(io.BytesIO(zf.read(name)))
                feat = extract(landmarker, img)
                if feat is None:
                    continue
                rows.append(list(feat) + [gesture])
                ok += 1
                if ok >= args.per_class:
                    break
            print(f"{gesture:6s} <- {cls}: {ok} sampel berhasil (dari {len(files)} gambar)")

    header = [f"f{i}" for i in range(63)] + ["label"]
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"Selesai: {len(rows)} baris -> {args.out}")


if __name__ == "__main__":
    main()