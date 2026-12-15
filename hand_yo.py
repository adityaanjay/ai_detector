#!/usr/bin/env python3
"""Deteksi tangan + jari pakai YOLO (ONNX), ringan untuk Termux/Android.

Saat ujung jempol (keypoint 4) dan ujung telunjuk (keypoint 8) bertemu
(pinch), muncul teks "yo" di layar (dan termux-toast pada mode headless).

Contoh:
    python hand_yo.py --source 0
    python hand_yo.py --source http://192.168.1.10:8080/video
    python hand_yo.py --source video.mp4 --no-show
"""
import argparse
import os
import subprocess
import sys
import time
import urllib.request

import cv2
import numpy as np

MODEL_URL_FP32 = "https://huggingface.co/poptoz/yolo26-hand-pose-face-detection/resolve/main/models/yolo26_hand_pose_fp32.onnx"
MODEL_URL_FP16 = "https://huggingface.co/poptoz/yolo26-hand-pose-face-detection/resolve/main/models/yolo26_hand_pose_fp16.onnx"
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "yolo26_hand_pose_fp32.onnx")

SKELETON = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
THUMB_TIP, INDEX_TIP = 4, 8
WRIST, PINKY_MCP = 0, 17


def download_model(path: str, fp16: bool) -> None:
    url = MODEL_URL_FP16 if fp16 else MODEL_URL_FP32
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    print(f"Mengunduh model: {url}")
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, path)
    print(f"Model tersimpan di {path}")


class YoloHandPose:
    def __init__(self, model_path: str, conf: float, imgsz: int):
        self.model_path = model_path
        self.conf = conf
        self.imgsz = imgsz
        self.backend, self.session = self._load()

    def _load(self):
        try:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(self.model_path, sess_options=so, providers=["CPUExecutionProvider"])
            return "onnxruntime", session
        except ImportError:
            pass
        net = cv2.dnn.readNetFromONNX(self.model_path)
        return "cv2.dnn", net

    def _forward(self, blob: np.ndarray) -> np.ndarray:
        if self.backend == "onnxruntime":
            name = self.session.get_inputs()[0].name
            out = self.session.run(None, {name: blob})[0]
            return out
        self.session.setInput(blob)
        names = self.session.getUnconnectedOutLayersNames()
        outs = self.session.forward(names) if len(names) > 1 else [self.session.forward()]
        for o in outs:
            if o.ndim == 3 and o.shape[-1] == 69:
                return o
        return outs[-1]

    def infer(self, frame: np.ndarray):
        ih, iw = frame.shape[:2]
        r = min(self.imgsz / ih, self.imgsz / iw)
        nh, nw = round(ih * r), round(iw * r)
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        top, left = (self.imgsz - nh) // 2, (self.imgsz - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)[None]

        pred = self._forward(blob)
        pred = np.asarray(pred)
        if pred.ndim == 3:
            pred = pred[0]
        if pred.shape[0] == 69 and pred.shape[-1] != 69:
            pred = pred.T

        hands = []
        for det in pred:
            score = float(det[4])
            if score < self.conf:
                continue
            x1, y1, x2, y2 = det[0:4]
            x1 = (x1 - left) / r
            y1 = (y1 - top) / r
            x2 = (x2 - left) / r
            y2 = (y2 - top) / r
            kpts = det[6:].reshape(21, 3).copy()
            kpts[:, 0] = (kpts[:, 0] - left) / r
            kpts[:, 1] = (kpts[:, 1] - top) / r
            hands.append({
                "box": (int(x1), int(y1), int(x2), int(y2)),
                "score": score,
                "kpts": kpts,
            })
        hands.sort(key=lambda h: h["score"], reverse=True)
        return hands


def is_pinch(hand, threshold: float) -> bool:
    kpts = hand["kpts"]
    vis_t = kpts[THUMB_TIP, 2] if kpts.shape[1] > 2 else 1.0
    vis_i = kpts[INDEX_TIP, 2] if kpts.shape[1] > 2 else 1.0
    if vis_t < 0.3 or vis_i < 0.3:
        return False
    x1, y1, x2, y2 = hand["box"]
    scale = max(x2 - x1, y2 - y1, 1.0)
    dist = float(np.hypot(kpts[THUMB_TIP, 0] - kpts[INDEX_TIP, 0],
                          kpts[THUMB_TIP, 1] - kpts[INDEX_TIP, 1]))
    return dist / scale < threshold


def draw(frame, hands, pinch_active, text):
    for hand in hands:
        x1, y1, x2, y2 = hand["box"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
        kpts = hand["kpts"]
        for a, b in SKELETON:
            pa = (int(kpts[a, 0]), int(kpts[a, 1]))
            pb = (int(kpts[b, 0]), int(kpts[b, 1]))
            cv2.line(frame, pa, pb, (0, 220, 0), 2)
        for i in range(21):
            p = (int(kpts[i, 0]), int(kpts[i, 1]))
            color = (0, 0, 255) if i in (THUMB_TIP, INDEX_TIP) else (255, 120, 0)
            cv2.circle(frame, p, 4, color, -1)
        thumb = (int(kpts[THUMB_TIP, 0]), int(kpts[THUMB_TIP, 1]))
        index = (int(kpts[INDEX_TIP, 0]), int(kpts[INDEX_TIP, 1]))
        cv2.line(frame, thumb, index, (0, 255, 255) if pinch_active else (200, 200, 200), 2)
        cv2.putText(frame, f"{hand['score']:.2f}", (x1, max(y1 - 8, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
    if pinch_active:
        h, w = frame.shape[:2]
        cv2.putText(frame, text, (w // 2 - 60, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 255), 6)
        cv2.putText(frame, text, (w // 2 - 60, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 2)
    return frame


def open_source(source: str):
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Gagal membuka sumber video: {source}")
    return cap


def notify_headless(text: str):
    try:
        subprocess.run(["termux-toast", text], timeout=3,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (FileNotFoundError, subprocess.SubprocessError):
        print(text, flush=True)


def main():
    ap = argparse.ArgumentParser(description="YOLO hand pose pinch detector")
    ap.add_argument("--source", default="0", help="nomor kamera, URL stream, atau file video")
    ap.add_argument("--model", default=DEFAULT_MODEL_PATH, help="path file ONNX")
    ap.add_argument("--fp16", action="store_true", help="unduh model versi fp16 (lebih kecil)")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--pinch-ratio", type=float, default=0.27,
                    help="ambang jarak jempol-telunjuk relatif ke ukuran tangan")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--mirror", action="store_true", default=True)
    ap.add_argument("--no-mirror", dest="mirror", action="store_false")
    ap.add_argument("--no-show", action="store_true", help="tanpa jendela preview (mode headless)")
    ap.add_argument("--cooldown", type=float, default=1.5, help="jeda antar 'yo' (detik)")
    ap.add_argument("--text", default="yo")
    args = ap.parse_args()

    if not os.path.exists(args.model):
        download_model(args.model, args.fp16)

    model = YoloHandPose(args.model, args.conf, args.imgsz)
    print(f"Backend inferensi: {model.backend}")

    cap = open_source(args.source)
    show = not args.no_show
    window_ok = show
    pinch_frames = 0
    active = False
    last_trigger = 0.0
    on_needed, off_needed = 2, 4

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.mirror:
            frame = cv2.flip(frame, 1)

        hands = model.infer(frame)
        pinching = any(is_pinch(h, args.pinch_ratio) for h in hands)
        now = time.time()

        if pinching:
            pinch_frames = min(pinch_frames + 1, on_needed)
        else:
            pinch_frames = max(pinch_frames - 1, -off_needed)

        if not active and pinch_frames >= on_needed and now - last_trigger >= args.cooldown:
            active = True
            last_trigger = now
            if not window_ok:
                notify_headless(args.text)
        elif active and pinch_frames <= -off_needed:
            active = False

        frame = draw(frame, hands, active, args.text)

        if window_ok:
            try:
                cv2.imshow("hand-yo (q untuk keluar)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            except cv2.error:
                window_ok = False
                print("Tidak ada tampilan GUI, lanjut mode headless (termux-toast).")
        else:
            sys.stdout.write(f"\rhands={len(hands)} pinch={'YA' if pinching else 'tidak'} ")
            sys.stdout.flush()

    cap.release()
    if window_ok:
        cv2.destroyAllWindows()
    print("\nSelesai.")


if __name__ == "__main__":
    main()
