"""Mengecek indeks kamera mana yang berfungsi. Pakai hasilnya untuk: python gestureslide.py --camera N"""
import cv2


def open_camera(index):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)   # Windows
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)
    return cap


def main():
    working = []
    for i in range(5):
        cap = open_camera(i)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        cap.release()
        if ok and frame is not None:
            h, w = frame.shape[:2]
            gelap = " (frame hitam, mungkin kamera virtual/mati)" if frame.mean() < 1 else ""
            print(f"Kamera {i}: OK, {w}x{h}{gelap}")
            if not gelap:
                working.append(i)
        else:
            print(f"Kamera {i}: tidak bisa dibuka")

    if not working:
        raise SystemExit("Tidak ada kamera yang berfungsi.")

    idx = working[0]
    print(f"\nMenampilkan kamera {idx}. Tekan q untuk keluar.")
    print(f"Jalankan aplikasi dengan: python gestureslide.py --camera {idx}")
    cap = open_camera(idx)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow(f"Tes kamera {idx} (q = keluar)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
