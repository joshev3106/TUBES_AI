# GestureSlide - Kontrol Presentasi Berbasis Gestur Tangan

Sistem pengendali presentasi (PowerPoint) berbasis pengenalan gestur tangan melalui webcam.
Landmark tangan diekstraksi dengan MediaPipe, lalu diklasifikasikan dengan algoritma **K-Nearest Neighbors (KNN)**.
Performa KNN dievaluasi pada berbagai nilai K.

Proyek ini dibuat untuk Tugas Besar Kecerdasan Buatan, topik *Pembelajaran Mesin untuk Pengenalan Pola*.

**Penulis:**

- Alwi Hamidurrofiq (101032400116)
- Joshev Imanuel Vivo Gedoan (101032430029)
- Pricilia Anastasia Damanik (101032400134)

## Cara Kerja

```
Webcam -> MediaPipe HandLandmarker (21 titik tangan) -> normalisasi (63 fitur)
       -> KNN klasifikasi gestur -> tombol keyboard dikirim ke PowerPoint
```

1. Webcam menangkap frame, MediaPipe mengambil 21 titik landmark tangan (x, y, z) sehingga menghasilkan 63 fitur.
2. Fitur dinormalisasi: digeser ke titik wrist sebagai titik asal, lalu dibagi nilai absolut terbesar.
3. KNN mengklasifikasikan pose tangan menjadi salah satu dari 5 gestur.
4. Gestur yang stabil beberapa frame berturut-turut dikirim sebagai tombol keyboard ke PowerPoint.

## Gestur

Pose diam, tangan kanan menghadap kamera.

| Gestur | Bentuk tangan | Aksi | Tombol |
|---|---|---|---|
| `idle` | Kepalan tangan | Tidak melakukan apa-apa | - |
| `next` | Telunjuk saja | Slide maju | Panah kanan |
| `prev` | Dua jari (peace) | Slide mundur | Panah kiri |
| `blank` | Telapak terbuka | Layar hitam (toggle) | B |
| `start` | Jempol ke atas | Mulai slideshow | F5 |

Kelas `idle` penting: tanpa kelas ini, tangan yang diam pun akan terbaca sebagai perintah.
Jika tidak ada tangan di kamera atau probabilitas KNN di bawah ambang (0,66), gestur dianggap `idle`.
Dengan K = 3, ambang 0,66 berarti minimal 2 dari 3 tetangga terdekat harus sepakat.

**Aturan pemakaian:** satu gestur hanya dieksekusi sekali. Setelah aksi terkirim, kembalikan tangan ke kepalan (`idle`)
sebentar sebelum gestur berikutnya. Ini mencegah slide loncat berkali-kali selama gestur ditahan.

## Dataset

Data latih diambil dari **HaGRID (HAnd Gesture Recognition Image Dataset)**, lewat mirror 384p di Hugging Face.
Lima kelas HaGRID dipetakan ke gestur sistem:

| HaGRID | Gestur sistem |
|---|---|
| `fist` | `idle` |
| `one` | `next` |
| `peace` | `prev` |
| `palm` | `blank` |
| `like` | `start` |

Dari tiap kelas diambil 200 gambar acak (seed 42) yang tangannya terdeteksi MediaPipe, sehingga total **1.000 sampel** (5 kelas x 200), melebihi syarat minimal 100 sampel.
Hasil ekstraksi disimpan di `gesture_features.csv` (63 kolom fitur `f0`-`f62` dan kolom `label`).

Referensi:

- Kapitanov, A., Kvanchiani, K., Nagaev, A., Kraynov, R., Makhliarchuk, A. "HaGRID - HAnd Gesture Recognition Image Dataset", WACV 2024. arXiv:2206.08219. https://arxiv.org/abs/2206.08219
- Repositori HaGRID: https://github.com/hukenovs/hagrid
- Mirror 384p: https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p (CC BY-SA 4.0; gambar telah di-downscale ke 384p)
- MediaPipe Hand Landmarker: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker

**Lisensi data:** HaGRID dan mirror-nya berlisensi CC BY-SA 4.0. File `gesture_features.csv` adalah data turunan dari dataset tersebut, sehingga dibagikan dengan lisensi yang sama (CC BY-SA 4.0).

## Struktur Repository

| File | Fungsi |
|---|---|
| `hagrid_to_csv.py` | Membaca gambar HaGRID dari zip, mengekstrak 63 fitur dengan MediaPipe, menyimpan `gesture_features.csv` |
| `knn_eval.py` | Evaluasi KNN untuk berbagai nilai K, grafik, confusion matrix, dan menyimpan `knn_model.joblib` |
| `gestureslide.py` | Aplikasi real-time: webcam, MediaPipe, KNN, kirim tombol ke PowerPoint |
| `camera_test.py` | (opsional) Mengecek kamera mana yang berfungsi |
| `requirements.txt` | Daftar library yang dibutuhkan |
| `gesture_features.csv` | Dataset fitur (1.000 sampel) |
| `knn_model.joblib` | Model KNN terlatih |
| `hasil_k.csv`, `akurasi_vs_k.png`, `confusion_matrix.png`, `laporan_klasifikasi.txt` | Hasil evaluasi |

## Instalasi

Diuji dengan Python 3.11 di Windows.

```
pip install -r requirements.txt
```

## Cara Menjalankan

`gesture_features.csv` dan `knn_model.joblib` sudah ada di repository, jadi langkah 1 dan 2 bersifat opsional
(hanya perlu jika ingin membuat ulang dataset dan model). Untuk langsung mencoba aplikasi, lompat ke langkah 3.
File `hand_landmarker.task` diunduh otomatis saat `gestureslide.py` pertama kali dijalankan.

1. **Buat dataset fitur** (mengunduh zip dataset sekitar 1 GB dan model `hand_landmarker.task` secara otomatis):
   ```
   python hagrid_to_csv.py --per-class 200 --out gesture_features.csv
   ```
2. **Evaluasi KNN dan latih model:**
   ```
   python knn_eval.py
   ```
3. **Jalankan aplikasi webcam.** Mulai dengan mode simulasi (tidak mengirim tombol):
   ```
   python gestureslide.py
   ```
   Jika gestur sudah terbaca benar, buka PowerPoint, jalankan dengan pengiriman tombol, lalu klik jendela PowerPoint agar aktif:
   ```
   python gestureslide.py --send
   ```

Kontrol di jendela kamera: `k` menyalakan atau mematikan pengiriman tombol, `q` untuk keluar.
Jika kamera tidak terbaca, coba `python gestureslide.py --camera 1`.

Opsi lain: `--stable` (jumlah frame berturut-turut sebelum aksi, bawaan 6), `--cooldown` (jeda antar aksi dalam detik, bawaan 1,0), `--min-prob` (probabilitas minimal KNN, bawaan 0,66).

## Hasil Evaluasi

Data dibagi 80% latih (800) dan 20% uji (200) dengan proporsi kelas yang sama. Nilai K dipilih dari akurasi cross-validation 5-fold pada data latih.

| K | Akurasi CV 5-fold | Akurasi uji |
|---|---|---|
| 1 | 0,9150 | 0,925 |
| **3** | **0,9212** | **0,925** |
| 5 | 0,9138 | 0,920 |
| 7 | 0,9113 | 0,920 |
| 9 | 0,9112 | 0,915 |
| 11 | 0,9075 | 0,915 |
| 15 | 0,9125 | 0,915 |
| 21 | 0,9113 | 0,915 |

K terbaik adalah 3, dengan akurasi uji **92,5%**. Perbedaan akurasi antar nilai K kecil (kurang dari 1,5 poin).

F1-score per gestur pada K = 3: `start` 0,988, `blank` 0,963, `prev` 0,933, `idle` 0,907, `next` 0,831.
Gestur `next` (telunjuk) paling sering salah dikenali.

![Akurasi vs K](akurasi_vs_k.png)

![Confusion matrix](confusion_matrix.png)

### Pengujian Real-Time (Webcam)

Tiap gestur diuji 20 kali. Isi tabel berikut setelah pengujian:

| Gestur | Percobaan | Benar | Akurasi |
|---|---|---|---|
| idle | 20 | | |
| next | 20 | | |
| prev | 20 | | |
| blank | 20 | | |
| start | 20 | | |

## Keterbatasan

- Data dibagi secara acak. Dataset ini tidak menyertakan identitas orang pada data yang dipakai, sehingga orang yang sama dapat muncul di data latih dan data uji, dan akurasi bisa sedikit optimistis.
- Data latih berupa foto dari berbagai orang dan latar, sedangkan penggunaan nyata memakai satu kamera dengan pencahayaan tertentu, sehingga akurasi real-time bisa berbeda.
- Dataset berisi tangan kiri dan kanan. Sistem dirancang dan diuji dengan tangan kanan, tetapi program tidak menolak tangan kiri.
- Sistem hanya membaca pose diam per frame, bukan gerakan.
- `knn_model.joblib` bergantung pada versi scikit-learn. Jika muncul peringatan versi, buat ulang model dengan menjalankan `knn_eval.py`.
- Tombol dikirim ke jendela yang sedang aktif, sehingga PowerPoint harus menjadi jendela aktif saat demo.
