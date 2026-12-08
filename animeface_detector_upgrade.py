#!/usr/bin/env python3
"""Anime face detector with a legacy OpenCV cascade and an optional YOLOv8 backend.

The cascade backend keeps compatibility with lbpcascade_animeface.xml. It tries
three grayscale preprocessing variants and merges overlapping detections. This
can improve practical recall on some images, but is not a retrained classifier
and will not be better on every image. The YOLO backend requires Ultralytics
and a separately downloaded anime-face YOLO weights file.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]
Candidate = Tuple[int, int, int, int, int]  # x, y, w, h, preprocessing-view id


def iou(a: Box, b: Box) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def merge_detections(candidates: List[Candidate], overlap_threshold: float,
                     min_views: int) -> List[Box]:
    """Merge overlapping boxes and optionally require agreement across views."""
    if not candidates:
        return []

    # Larger boxes first tends to make the cluster representative more stable.
    candidates = sorted(candidates, key=lambda r: r[2] * r[3], reverse=True)
    clusters: List[List[Candidate]] = []

    for candidate in candidates:
        box = candidate[:4]
        best_cluster = None
        best_iou = 0.0
        for cluster in clusters:
            # Compare with the current cluster's median box.
            arr = np.array([item[:4] for item in cluster], dtype=np.float32)
            median_box = tuple(int(round(v)) for v in np.median(arr, axis=0))
            score = iou(box, median_box)  # type: ignore[arg-type]
            if score >= overlap_threshold and score > best_iou:
                best_iou, best_cluster = score, cluster
        if best_cluster is None:
            clusters.append([candidate])
        else:
            best_cluster.append(candidate)

    merged: List[Box] = []
    for cluster in clusters:
        distinct_views = len({item[4] for item in cluster})
        if distinct_views < min_views:
            continue
        arr = np.array([item[:4] for item in cluster], dtype=np.float32)
        x, y, w, h = (int(round(v)) for v in np.median(arr, axis=0))
        merged.append((max(0, x), max(0, y), max(1, w), max(1, h)))
    return merged


def cascade_detect(image: np.ndarray, xml_path: Path, mode: str) -> List[Box]:
    cascade = cv2.CascadeClassifier(str(xml_path))
    if cascade.empty():
        raise RuntimeError(f"OpenCV tidak dapat memuat cascade XML: {xml_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    equalized = cv2.equalizeHist(gray)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    views = [gray, equalized, clahe]

    if mode == "recall":
        scale_factor, min_neighbors, min_size, min_views = 1.05, 3, (24, 24), 1
    elif mode == "precision":
        scale_factor, min_neighbors, min_size, min_views = 1.10, 7, (32, 32), 2
    else:  # balanced
        scale_factor, min_neighbors, min_size, min_views = 1.07, 4, (24, 24), 2

    candidates: List[Candidate] = []
    for view_id, view in enumerate(views):
        detected = cascade.detectMultiScale(
            view,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size,
        )
        for x, y, w, h in detected:
            candidates.append((int(x), int(y), int(w), int(h), view_id))

    return merge_detections(candidates, overlap_threshold=0.35, min_views=min_views)


def yolo_detect(image: np.ndarray, model_path: Path, conf: float, iou_threshold: float,
                imgsz: int, device: str) -> List[Box]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Backend YOLO memerlukan Ultralytics. Pasang dengan: pip install ultralytics"
        ) from exc

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Bobot YOLO tidak ditemukan: {model_path}\n"
            "Unduh bobot anime-face dari repositori yang dicantumkan di panduan, "
            "lalu berikan lokasinya lewat --model."
        )

    model = YOLO(str(model_path))
    result = model.predict(
        source=image,
        conf=conf,
        iou=iou_threshold,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )[0]
    if result.boxes is None or len(result.boxes) == 0:
        return []

    out: List[Box] = []
    for xyxy in result.boxes.xyxy.cpu().numpy():
        x1, y1, x2, y2 = (int(round(v)) for v in xyxy.tolist())
        out.append((x1, y1, max(1, x2 - x1), max(1, y2 - y1)))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Deteksi wajah anime menggunakan cascade lawas atau model YOLO modern."
    )
    parser.add_argument("image", help="Path gambar input")
    parser.add_argument("--backend", choices=("cascade", "yolo"), default="cascade")
    parser.add_argument(
        "--model", default=None,
        help="Cascade XML (backend cascade) atau bobot YOLO .pt (backend yolo)."
    )
    parser.add_argument("--mode", choices=("recall", "balanced", "precision"), default="balanced",
                        help="Mode cascade: recall menangkap lebih banyak; precision lebih ketat.")
    parser.add_argument("--conf", type=float, default=0.30, help="Confidence YOLO (default: 0.30)")
    parser.add_argument("--iou", type=float, default=0.50, help="IoU NMS YOLO (default: 0.50)")
    parser.add_argument("--imgsz", type=int, default=1280, help="Ukuran inferensi YOLO (default: 1280)")
    parser.add_argument("--device", default="cpu", help="Perangkat YOLO, misalnya cpu, 0")
    parser.add_argument("--output", default=None, help="Path gambar hasil (default: <nama>_detected.png)")
    args = parser.parse_args()

    input_path = Path(args.image)
    if not input_path.is_file():
        print(f"ERROR: gambar tidak ditemukan: {input_path}", file=sys.stderr)
        return 2

    # cv2.imread gagal pada path Windows yang berisi karakter non-ASCII; baca lewat numpy.
    try:
        raw = np.fromfile(str(input_path), dtype=np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    except OSError:
        image = None
    if image is None:
        print(f"ERROR: file bukan gambar yang dapat dibaca: {input_path}", file=sys.stderr)
        return 2

    try:
        if args.backend == "cascade":
            xml_path = Path(args.model) if args.model else Path(__file__).with_name("lbpcascade_animeface.xml")
            boxes = cascade_detect(image, xml_path, args.mode)
        else:
            if not args.model:
                parser.error("--model wajib diisi saat --backend yolo")
            boxes = yolo_detect(image, Path(args.model), args.conf, args.iou, args.imgsz, args.device)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    annotated = image.copy()
    for idx, (x, y, w, h) in enumerate(boxes, 1):
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 180, 255), 2)
        cv2.putText(annotated, str(idx), (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 180, 255), 2, cv2.LINE_AA)

    output_path = Path(args.output) if args.output else input_path.with_name(f"{input_path.stem}_detected.png")
    try:
        ok, encoded = cv2.imencode(output_path.suffix or ".png", annotated)
        if ok:
            encoded.tofile(str(output_path))
    except (OSError, cv2.error):
        ok = False
    if not ok:
        print(f"ERROR: gagal menyimpan hasil: {output_path}", file=sys.stderr)
        return 1

    print(f"Backend: {args.backend}")
    print(f"Mode: {args.mode if args.backend == 'cascade' else 'YOLO conf=' + str(args.conf)}")
    print(f"Jumlah kotak terdeteksi: {len(boxes)}")
    print(f"Hasil disimpan: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
