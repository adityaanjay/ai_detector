# hand-yo

Deteksi tangan dan jari secara real-time pakai YOLO (ONNX), dibuat agar ringan dan bisa berjalan di **Termux (Android)**. Saat **ujung jempol dan ujung telunjuk bertemu (pinch)**, muncul teks **"yo"** di layar.

Model: [poptoz/yolo26-hand-pose-face-detection](https://huggingface.co/poptoz/yolo26-hand-pose-face-detection) — YOLO26s-pose yang dilatih pada dataset Hand Keypoints Ultralytics (21 keypoints per tangan, mAP50 pose 0.942). Output model sudah end-to-end (tanpa NMS), jadi post-processing sangat ringan.

## Fitur

- Deteksi tangan + 21 keypoints per tangan (YoloHandPose).
- Pinch detection: jarak ujung jempol (kpt 4) ke ujung telunjuk (kpt 8) relatif terhadap ukuran tangan, dengan debounce (2 frame untuk aktif, 4 frame untuk lepas) dan cooldown agar teks tidak spam.
- Dua backend inferensi: `onnxruntime` (utama) atau fallback `cv2.dnn` (tanpa dependensi tambahan).
- Mode preview GUI (PC / Termux X11) dan mode headless dengan `termux-toast`.

## Instalasi di Termux

```bash
pkg update -y
bash setup_termux.sh
```

Catatan: paket OpenCV (`python-opencv-python`) ada di repo X11 Termux, jadi skrip setup menjalankan `pkg install x11-repo` dulu. Jika dijalankan manual:

```bash
pkg install -y x11-repo
pkg update -y
pkg install -y python python-numpy python-opencv-python python-onnxruntime termux-api
```

Model (~43 MB) akan diunduh otomatis saat pertama kali dijalankan, atau manual:

```bash
mkdir -p models
curl -L -o models/yolo26_hand_pose_fp32.onnx \
  "https://huggingface.co/poptoz/yolo26-hand-pose-face-detection/resolve/main/models/yolo26_hand_pose_fp32.onnx"
```

## Cara Menjalankan

```bash
# PC / laptop (webcam bawaan)
python hand_yo.py --source 0

# Termux: kamera HP tidak bisa dibaca langsung oleh OpenCV, gunakan aplikasi
# "IP Webcam" (Play Store), lalu jalankan:
python hand_yo.py --source http://<IP-HP>:8080/video

# Mode headless (tanpa jendela): teks "yo" muncul lewat termux-toast
python hand_yo.py --source http://<IP-HP>:8080/video --no-show

# File video
python hand_yo.py --source video.mp4
```

Opsi penting:

| Opsi | Default | Keterangan |
|---|---|---|
| `--source` | `0` | nomor kamera, URL stream (IP Webcam), atau file video |
| `--conf` | `0.35` | ambang kepercayaan deteksi |
| `--pinch-ratio` | `0.27` | makin kecil = makin rapat jari harus bertemu |
| `--cooldown` | `1.5` | jeda antar "yo" (detik) |
| `--no-show` | off | tanpa jendela preview (headless) |
| `--no-mirror` | off | matikan efek cermin |
| `--fp16` | off | unduh model versi fp16 (21 MB, lebih ringan) |
| `--text` | `yo` | teks yang dimunculkan |

## Catatan Termux

- `cv2.imshow` butuh lingkungan GUI; di Termux polos, skrip otomatis beralih ke mode headless dan memunculkan "yo" lewat `termux-toast` (install `pkg install termux-api` plus aplikasi **Termux:API**).
- Agar hemat, pakai `--fp16` dan `--imgsz 480` pada HP dengan RAM kecil.
- Kinerja real-time tergantung HP; YOLO26s di CPU ARM biasanya sekitar 5–10 FPS.
