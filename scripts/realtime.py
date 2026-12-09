"""Real-time CCTV demo: YOLO-Pose + ByteTrack -> per-ID FIFO (T = 64) -> student
every 8 frames. Dangerous actions are drawn in red and logged as JSON lines::

    python scripts/realtime.py --source rtsp://... --pose yolov8m-pose.pt --har export/student.onnx --show
    python scripts/realtime.py --source video.mp4 --har runs/cakd_cc/best.pt --save out.mp4 --events events.jsonl

``--pose`` also accepts a TensorRT engine exported by Ultralytics (``yolo export format=engine half=True``).
"""
from __future__ import annotations

import argparse
import json
import time

import _common  # noqa: F401

from cakd.data import HARUZ_CLASSES, HARUZ_DANGEROUS
from cakd.pipeline import HARBackend, RealtimeHAR


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="video file, RTSP URL or camera index")
    p.add_argument("--pose", default="yolov8m-pose.pt")
    p.add_argument("--har", required=True, help="student .onnx or .pt checkpoint")
    p.add_argument("--tracker", default="bytetrack.yaml")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--T", type=int, default=64)
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--min-frames", type=int, default=32)
    p.add_argument("--alarm", type=float, default=0.6, help="probability threshold for dangerous classes")
    p.add_argument("--show", action="store_true")
    p.add_argument("--save", default=None)
    p.add_argument("--events", default=None, help="JSON-lines file for dangerous-action events")
    a = p.parse_args()

    import cv2
    from ultralytics import YOLO

    backend = HARBackend(a.har)
    classes = backend.classes or list(HARUZ_CLASSES)
    dangerous = {i for i, c in enumerate(classes) if c in HARUZ_DANGEROUS}
    har = RealtimeHAR(backend, a.T, a.stride, a.min_frames)
    pose = YOLO(a.pose)
    src = int(a.source) if a.source.isdigit() else a.source
    writer, ev = None, open(a.events, "a") if a.events else None
    t0, n = time.perf_counter(), 0
    for fi, res in enumerate(pose.track(src, stream=True, persist=True, tracker=a.tracker,
                                        imgsz=a.imgsz, conf=a.conf, verbose=False)):
        frame = res.orig_img
        boxes = res.boxes
        if boxes is not None and boxes.id is not None and res.keypoints is not None:
            ids = boxes.id.int().cpu().numpy()
            kps = res.keypoints.data.cpu().numpy()                    # n,17,3
            xyxy = boxes.xyxy.cpu().numpy()
            har.update(fi, ids, kps)
            cur = har.current()
            for tid, box in zip(ids, xyxy):
                x1, y1, x2, y2 = map(int, box)
                label, color = f"ID {tid}", (200, 200, 200)
                if int(tid) in cur:
                    pr = cur[int(tid)]
                    c = int(pr.argmax())
                    label += f" {classes[c]} {pr[c]:.2f}"
                    alarm = c in dangerous and pr[c] >= a.alarm
                    color = (0, 0, 255) if alarm else (0, 200, 0)
                    if alarm and ev:
                        ev.write(json.dumps({"frame": fi, "time": time.time(), "id": int(tid),
                                             "action": classes[c], "prob": float(pr[c]),
                                             "box": [x1, y1, x2, y2]}) + "\n")
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        n += 1
        fps = n / (time.perf_counter() - t0)
        cv2.putText(frame, f"{fps:.1f} fps", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        if a.save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
            writer.write(frame)
        if a.show:
            cv2.imshow("CA-KD", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    if writer:
        writer.release()
    if ev:
        ev.close()
    print(f"{n} frames, {n / (time.perf_counter() - t0):.1f} fps")


if __name__ == "__main__":
    main()
