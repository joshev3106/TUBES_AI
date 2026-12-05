import argparse
import os
import time
import urllib.request

import cv2
import joblib
import mediapipe as mp
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_TASK = os.path.join(BASE_DIR, "hand_landmarker.task")
KNN_MODEL = os.path.join(BASE_DIR, "knn_model.joblib")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# gestur -> tombol keyboard di PowerPoint
ACTIONS = {
    "next": "right",   # slide maju
    "prev": "left",    # slide mundur
    "blank": "b",      # layar hitam (tekan lagi untuk kembali)
    "start": "f5",     # mulai slideshow
}


def ensure_model():
    """hand_landmarker.task ada di .gitignore, jadi hilang setelah clone: unduh otomatis."""
    if not os.path.exists(MODEL_TASK):
        print("Mengunduh model hand_landmarker.task ...")
        try:
            urllib.request.urlretrieve(MODEL_URL, MODEL_TASK)
        except Exception as e:
            raise SystemExit(
                f"Gagal mengunduh model: {e}\n"
                f"Unduh manual dari {MODEL_URL}\n"
                f"lalu simpan sebagai {MODEL_TASK}"
            )
    return MODEL_TASK


def load_pyautogui():
    try:
        import pyautogui
    except ImportError:
        raise SystemExit("pyautogui belum terpasang. Jalankan: pip install pyautogui")
    return pyautogui


def normalize(landmarks):
    """HARUS sama persis dengan yang dipakai saat membuat dataset."""
    pts = np.asarray(landmarks, dtype=np.float32)
    pts = pts - pts[0]
    scale = np.abs(pts).max()
    if scale == 0:
        return None
    return (pts / scale).flatten()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0, help="indeks kamera (0, 1, 2 ...)")
    ap.add_argument("--send", action="store_true", help="langsung kirim tombol ke PowerPoint")
    ap.add_argument("--stable", type=int, default=6, help="jumlah frame berturut-turut sebelum aksi")
    ap.add_argument("--cooldown", type=float, default=1.0, help="jeda minimal antar aksi (detik)")
    ap.add_argument("--min-prob", type=float, default=0.66, help="probabilitas minimal KNN")
    args = ap.parse_args()

    knn = joblib.load(KNN_MODEL)

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=ensure_model()),
        running_mode=RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Kamera {args.camera} tidak bisa dibuka. Coba --camera 1")

    pyautogui = load_pyautogui() if args.send else None
    sending = args.send
    win = "GestureSlide  (q = keluar, k = kirim tombol ON/OFF)"
    cv2.namedWindow(win)
    try:
        cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)  # jendela tetap di atas
    except cv2.error:
        pass

    candidate, count = None, 0
    locked = None            # gestur yang sudah dieksekusi, harus "dilepas" dulu
    last_time = 0.0
    last_action = "-"

    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Inferensi pada frame ASLI (tidak di-mirror), sama seperti data latih
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)

            label, prob = "idle", 0.0   # tidak ada tangan = idle
            vis = frame.copy()
            if result.hand_landmarks:
                lm = result.hand_landmarks[0]
                h, w = vis.shape[:2]
                for p in lm:
                    cv2.circle(vis, (int(p.x * w), int(p.y * h)), 4, (0, 255, 0), -1)
                feat = normalize([[p.x, p.y, p.z] for p in lm])
                if feat is not None:
                    proba = knn.predict_proba(feat.reshape(1, -1))[0]
                    best = int(np.argmax(proba))
                    label, prob = str(knn.classes_[best]), float(proba[best])
                    if prob < args.min_prob:
                        label = "idle"   # tidak yakin = anggap idle

            # Gestur harus stabil beberapa frame berturut-turut
            if label == candidate:
                count += 1
            else:
                candidate, count = label, 1

            now = time.time()
            if count >= args.stable:
                if label == "idle":
                    locked = None   # tangan rileks: gestur berikutnya boleh dieksekusi
                elif label != locked and now - last_time >= args.cooldown:
                    key = ACTIONS.get(label)
                    if key:
                        if sending:
                            pyautogui.press(key)
                        last_action = f"{label} -> {key}" + ("" if sending else " (simulasi)")
                        print(last_action)
                    locked = label
                    last_time = now

            # Tampilan di-mirror seperti cermin; teks digambar SETELAH flip
            disp = cv2.flip(vis, 1)
            cv2.putText(disp, f"Gestur: {label} ({prob:.2f})", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(disp, f"Aksi terakhir: {last_action}", (10, 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            status = "KIRIM TOMBOL: ON" if sending else "KIRIM TOMBOL: OFF (simulasi)"
            color = (0, 200, 0) if sending else (0, 0, 255)
            cv2.putText(disp, status, (10, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.imshow(win, disp)

            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("k"):
                if not sending and pyautogui is None:
                    pyautogui = load_pyautogui()
                sending = not sending

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
