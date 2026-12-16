#!/data/data/com.termux/files/usr/bin/bash
set -e
echo "=== Setup hand-yo untuk Termux ==="

pkg update -y && pkg upgrade -y
pkg install -y x11-repo
pkg update -y
pkg install -y python python-pip python-numpy python-opencv-python python-onnxruntime termux-api

python3 -c "import cv2, numpy, onnxruntime" 2>/dev/null && echo "Semua dependensi OK" || {
  echo "Beberapa paket gagal, mencoba via pip..."
  pip install onnxruntime numpy
}

MODEL_DIR="$(dirname "$(readlink -f "$0")")/models"
mkdir -p "$MODEL_DIR"
if [ ! -f "$MODEL_DIR/yolo26_hand_pose_fp32.onnx" ]; then
  echo "Mengunduh model (~43 MB)..."
  curl -L -o "$MODEL_DIR/yolo26_hand_pose_fp32.onnx" \
    "https://huggingface.co/poptoz/yolo26-hand-pose-face-detection/resolve/main/models/yolo26_hand_pose_fp32.onnx"
fi

echo "Selesai. Jalankan dengan: python hand_yo.py --source <kamera-atau-URL>"
