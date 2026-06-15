import argparse
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from torchvision import transforms

from src.inference import PatchCoreInference


class CameraStream:

    def __init__(self, camera_index=0, width=640, height=480):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.cap = None
        self.frame = None
        self.running = False
        self.thread = None
        self.lock = threading.Lock()

    def open(self):
        backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else 0
        self.cap = cv2.VideoCapture(self.camera_index, backend)

        if not self.cap.isOpened():
            self.cap.release()
            self.cap = cv2.VideoCapture(self.camera_index)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open camera index {self.camera_index}"
            )

        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()
        return self

    def _reader(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            with self.lock:
                self.frame = frame

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return True, self.frame.copy()

    def release(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()


def build_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def draw_status_panel(frame, label, score, fps, inference_ms):
    panel_height = 76
    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (0, 0),
        (frame.shape[1], panel_height),
        (0, 0, 0),
        -1
    )
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    color_map = {
        "NORMAL": (0, 255, 0),
        "DEFECTIVE": (0, 0, 255),
        "UNKNOWN OBJECT": (0, 165, 255)
    }
    color = color_map.get(label, (255, 255, 255))

    cv2.putText(
        frame,
        f"Status: {label}",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        color,
        2,
        cv2.LINE_AA
    )
    cv2.putText(
        frame,
        f"Score: {score:.2f}",
        (240, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        color,
        2,
        cv2.LINE_AA
    )
    cv2.putText(
        frame,
        f"Latency: {inference_ms:.0f} ms",
        (430, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )
    cv2.putText(
        frame,
        f"FPS: {fps}",
        (620, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )
    cv2.putText(
        frame,
        "Place Screw Inside Inspection Zone",
        (16, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (235, 235, 235),
        2,
        cv2.LINE_AA
    )
    cv2.putText(
        frame,
        "Q = Quit",
        (frame.shape[1] - 120, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (235, 235, 235),
        2,
        cv2.LINE_AA
    )

    return frame


def draw_roi_label(frame, x1, y1):
    label = "Inspection Zone"
    text_y = max(24, y1 - 12)
    text_x = max(8, x1)

    (text_w, text_h), baseline = cv2.getTextSize(
        label,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        2
    )
    cv2.rectangle(
        frame,
        (text_x - 4, text_y - text_h - 6),
        (text_x + text_w + 4, text_y + baseline + 4),
        (0, 0, 0),
        -1
    )
    cv2.putText(
        frame,
        label,
        (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )


def main():
    parser = argparse.ArgumentParser(
        description="Live PatchCore inspection with responsive webcam preview."
    )
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--memory-bank", default="models/memory_bank.npy")
    parser.add_argument("--max-index-vectors", type=int, default=None)
    parser.add_argument("--index-batch-size", type=int, default=5_000)
    parser.add_argument(
        "--inference-interval",
        type=float,
        default=0.50,
        help="Seconds between model runs."
    )
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--roi-size", type=int, default=224)
    parser.add_argument(
        "--show-heatmap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show the heatmap overlay on the inspection zone."
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    memory_bank_path = project_root / args.memory_bank
    if not memory_bank_path.exists():
        raise FileNotFoundError(f"Missing memory bank: {memory_bank_path}")

    detector = PatchCoreInference(
        str(memory_bank_path),
        index_batch_size=args.index_batch_size,
        max_index_vectors=args.max_index_vectors
    )
    transform = build_transform()

    stream = CameraStream(
        camera_index=args.camera_index,
        width=args.camera_width,
        height=args.camera_height
    ).open()

    window_name = "Industrial Defect Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1600, 1000)

    last_result = {
        "label": "WAITING",
        "score": 0.0,
        "heatmap": np.zeros((args.roi_size, args.roi_size), dtype=np.float32)
    }
    last_overlay = None
    last_inference_time = 0.0
    last_inference_ms = 0.0
    last_fps_time = time.perf_counter()
    frame_counter = 0
    fps = 0

    print("Press Q to quit.")

    try:
        while True:
            ret, frame = stream.read()
            if not ret:
                time.sleep(0.01)
                continue

            now = time.perf_counter()

            # FPS calculation over a rolling one-second window.
            frame_counter += 1
            if now - last_fps_time >= 1.0:
                fps = frame_counter
                frame_counter = 0
                last_fps_time = now

            display = frame.copy()
            h, w = display.shape[:2]
            roi_size = min(args.roi_size, h, w)
            x1 = max(0, w // 2 - roi_size // 2)
            y1 = max(0, h // 2 - roi_size // 2)
            x2 = x1 + roi_size
            y2 = y1 + roi_size

            # ROI extraction.
            roi = frame[y1:y2, x1:x2]
            gray = (
                cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                if roi.size != 0
                else None
            )

            should_run_inference = (
                roi.size != 0
                and gray is not None
                and gray.std() >= 15
                and (now - last_inference_time) >= args.inference_interval
            )

            if should_run_inference:
                try:
                    # Inference.
                    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                    image = Image.fromarray(roi_rgb)
                    image_tensor = transform(image).unsqueeze(0)

                    inference_start = time.perf_counter()
                    result = detector.predict(image_tensor)
                    last_inference_ms = (
                        time.perf_counter() - inference_start
                    ) * 1000.0

                    last_result = result
                    last_inference_time = now

                    # Overlay generation.
                    heatmap_uint8 = np.uint8(result["heatmap"] * 255)
                    colored_heatmap = cv2.applyColorMap(
                        heatmap_uint8,
                        cv2.COLORMAP_JET
                    )
                    colored_heatmap = cv2.resize(
                        colored_heatmap,
                        (roi_size, roi_size),
                        interpolation=cv2.INTER_LINEAR
                    )
                    roi_overlay = cv2.addWeighted(
                        roi,
                        0.85,
                        colored_heatmap,
                        0.15,
                        0
                    )
                    last_overlay = {
                        "coords": (x1, y1, x2, y2),
                        "image": roi_overlay
                    }
                except Exception as exc:
                    print(f"Inference failed: {exc}")

            cv2.rectangle(
                display,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )
            draw_roi_label(display, x1, y1)

            if args.show_heatmap and last_overlay is not None:
                ox1, oy1, ox2, oy2 = last_overlay["coords"]
                if (ox1, oy1, ox2, oy2) == (x1, y1, x2, y2):
                    display[y1:y2, x1:x2] = last_overlay["image"]

            display = draw_status_panel(
                display,
                last_result["label"],
                last_result["score"],
                fps,
                last_inference_ms
            )

            cv2.imshow(window_name, display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        stream.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
