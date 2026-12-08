"""Batch detector wajah anime/kartun: OpenCV cascade atau YOLOv8 anime-face.

Default tetap ringan: python deteksi_wajah_dari_screenshot.py
YOLO:                python deteksi_wajah_dari_screenshot.py --backend yolo
Auto/verifikasi:     python deteksi_wajah_dari_screenshot.py --backend auto
Mode auto menjalankan Cascade dan YOLO pada setiap gambar untuk membandingkan hasil.
"""
from __future__ import annotations
import argparse, csv, sys, urllib.request
from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
INPUT = BASE / "screenshot_mentah"
OUTPUT = BASE / "hasil_crop"
PREVIEW = BASE / "hasil_deteksi"
CASCADE_DEFAULT = BASE / "lbpcascade_animeface.xml"
CASCADE_URL = "https://raw.githubusercontent.com/nagadomi/lbpcascade_animeface/master/lbpcascade_animeface.xml"
YOLO_REPO = "Fuyucchi/yolov8_animeface"
YOLO_FILE = "yolov8x6_animeface.pt"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
Box = Tuple[int, int, int, int]


def read_image(path: Path):
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except (OSError, ValueError):
        return None


def write_image(path: Path, image: np.ndarray) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        return False
    try:
        data.tofile(str(path))
        return True
    except OSError:
        return False


def iou(a: Box, b: Box) -> float:
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    x1, y1, x2, y2 = max(ax, bx), max(ay, by), min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def merge_boxes(candidates, min_views: int) -> List[Box]:
    """Gabungkan kotak beririsan yang didapat dari tiga varian preprocessing."""
    clusters = []
    for item in sorted(candidates, key=lambda q: q[2] * q[3], reverse=True):
        box = item[:4]; best = None; best_iou = 0.0
        for cluster in clusters:
            med = tuple(int(round(v)) for v in np.median(np.array([c[:4] for c in cluster]), axis=0))
            overlap = iou(box, med)
            if overlap >= 0.35 and overlap > best_iou:
                best, best_iou = cluster, overlap
        if best is None:
            clusters.append([item])
        else:
            best.append(item)
    result = []
    for cluster in clusters:
        if len({q[4] for q in cluster}) < min_views:
            continue
        x, y, w, h = (int(round(v)) for v in np.median(np.array([q[:4] for q in cluster]), axis=0))
        result.append((max(0, x), max(0, y), max(1, w), max(1, h)))
    return result


def detect_cascade(image: np.ndarray, cascade, mode: str) -> List[Box]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    views = [gray, cv2.equalizeHist(gray), cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)]
    if mode == "recall":
        scale, neighbors, min_size, min_views = 1.05, 3, (24, 24), 1
    elif mode == "precision":
        scale, neighbors, min_size, min_views = 1.10, 7, (32, 32), 2
    else:
        scale, neighbors, min_size, min_views = 1.07, 4, (24, 24), 2
    candidates = []
    for view_id, view in enumerate(views):
        for x, y, w, h in cascade.detectMultiScale(view, scaleFactor=scale, minNeighbors=neighbors, minSize=min_size):
            candidates.append((int(x), int(y), int(w), int(h), view_id))
    return merge_boxes(candidates, min_views)


def load_yolo(model_path: Optional[Path]):
    try:
        from ultralytics import YOLO
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("Backend YOLO memerlukan dependensi tambahan. Jalankan: python -m pip install -r requirements-yolo.txt") from exc
    if model_path:
        if not model_path.is_file():
            raise FileNotFoundError(f"Bobot YOLO tidak ditemukan: {model_path}")
        weights = str(model_path)
    else:
        print("Mengambil bobot YOLO dari Hugging Face jika belum tersedia di cache (sekitar 195 MB).")
        weights = hf_hub_download(repo_id=YOLO_REPO, filename=YOLO_FILE)
    return YOLO(weights)


def detect_yolo(image: np.ndarray, model, conf: float, nms_iou: float, imgsz: int, device: str):
    result = model.predict(source=image, conf=conf, iou=nms_iou, imgsz=imgsz, device=device, verbose=False)[0]
    detections = []
    if result.boxes is not None:
        for coords, score in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = [int(round(v)) for v in coords.tolist()]
            detections.append(((max(0, x1), max(0, y1), max(1, x2 - x1), max(1, y2 - y1)), float(score)))
    return detections


def crop(image: np.ndarray, box: Box, padding: float) -> np.ndarray:
    x, y, w, h = box
    H, W = image.shape[:2]
    px, py = int(round(w * padding)), int(round(h * padding))
    return image[max(0, y-py):min(H, y+h+py), max(0, x-px):min(W, x+w+px)]


def make_preview(image: np.ndarray, boxes, backend: str) -> np.ndarray:
    out = image.copy()
    for index, item in enumerate(boxes, 1):
        box = item[0] if backend == "yolo" else item
        score = item[1] if backend == "yolo" else None
        x, y, w, h = box
        cv2.rectangle(out, (x, y), (x+w, y+h), (0, 180, 255), 2)
        label = str(index) + (f" {score:.2f}" if score is not None else "")
        cv2.putText(out, label, (x, max(18, y-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 255), 2, cv2.LINE_AA)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Deteksi dan crop wajah anime dari screenshot_mentah.")
    parser.add_argument("--backend", choices=("cascade", "yolo", "auto"), default="cascade", help="cascade, yolo, atau auto (jalankan Cascade dan YOLO pada setiap gambar lalu bandingkan hasil).")
    parser.add_argument("--model", default=None, help="Path XML Cascade (backend cascade/auto) atau bobot YOLO .pt (backend yolo).")
    parser.add_argument("--yolo-model", default=None, help="Path bobot YOLO lokal khusus mode auto; jika kosong, bobot diunduh/cache otomatis.")
    parser.add_argument("--mode", choices=("recall", "balanced", "precision"), default="balanced", help="Mode untuk cascade.")
    parser.add_argument("--conf", type=float, default=0.30, help="Confidence YOLO (default 0.30).")
    parser.add_argument("--iou", type=float, default=0.50, help="IoU/NMS YOLO (default 0.50).")
    parser.add_argument("--imgsz", type=int, default=960, help="Ukuran inferensi YOLO; 640 lebih ringan, 1280 lebih detail.")
    parser.add_argument("--device", default="cpu", help="YOLO device, misalnya cpu atau 0 untuk GPU NVIDIA.")
    parser.add_argument("--auto-iou-match", type=float, default=0.30, help="Ambang IoU untuk menyatakan kotak Cascade dan YOLO cocok pada mode auto (default 0.30).")
    parser.add_argument("--padding", type=float, default=0.15, help="Margin crop 0..1, default 0.15.")
    parser.add_argument("--input-dir", default=str(INPUT), help="Folder gambar input.")
    parser.add_argument("--output-dir", default=str(OUTPUT), help="Folder crop wajah.")
    parser.add_argument("--preview-dir", default=str(PREVIEW), help="Folder pratinjau deteksi.")
    parser.add_argument("--no-preview", action="store_true", help="Jangan menyimpan gambar pratinjau.")
    args = parser.parse_args()

    if not (0 <= args.padding <= 1 and 0 <= args.conf <= 1 and 0 <= args.iou <= 1 and 0 <= args.auto_iou_match <= 1) or args.imgsz < 320:
        print("ERROR: padding/conf/iou/auto-iou-match harus 0..1 dan imgsz minimal 320.", file=sys.stderr)
        return 2

    input_dir, output_dir, preview_dir = map(lambda x: Path(x).expanduser().resolve(), (args.input_dir, args.output_dir, args.preview_dir))
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_preview:
        preview_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTS)
    if not image_paths:
        print(f"Folder input kosong: {input_dir}\nMasukkan gambar JPG/PNG/WEBP lalu jalankan ulang.")
        return 0

    try:
        cascade_detector = None
        yolo_detector = None
        if args.backend in ("cascade", "auto"):
            # In auto mode --model remains the Cascade XML path; YOLO weights are loaded/downloaded separately.
            xml = Path(args.model).expanduser().resolve() if (args.model and args.backend in ("cascade", "auto")) else CASCADE_DEFAULT
            if not xml.is_file():
                print("XML cascade tidak ditemukan; mencoba mengunduh dari repositori aslinya...")
                xml.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(CASCADE_URL, str(xml))
            cascade_detector = cv2.CascadeClassifier(str(xml))
            if cascade_detector.empty():
                raise RuntimeError(f"OpenCV tidak dapat membaca XML: {xml}")
        if args.backend in ("yolo", "auto"):
            # For auto, --model is reserved for Cascade compatibility; use cached/downloaded YOLO weights.
            yolo_weights_arg = args.yolo_model if (args.backend == "auto" and args.yolo_model) else (args.model if args.backend == "yolo" else None)
            yolo_detector = load_yolo(Path(yolo_weights_arg).expanduser().resolve() if yolo_weights_arg else None)
        if args.backend == "cascade":
            detector = cascade_detector
            print(f"Backend cascade | {xml} | mode={args.mode}")
        elif args.backend == "yolo":
            detector = yolo_detector
            print(f"Backend YOLO | confidence={args.conf:.2f} | imgsz={args.imgsz} | device={args.device}")
        else:
            detector = (cascade_detector, yolo_detector)
            print(f"Backend AUTO | Cascade mode={args.mode} + YOLO confidence={args.conf:.2f}, imgsz={args.imgsz}, device={args.device}")
            print("AUTO memeriksa SETIAP gambar dengan kedua detektor; bila hasil berbeda, YOLO menjadi sumber crop utama.")
    except Exception as exc:
        print(f"ERROR saat menyiapkan detektor: {exc}", file=sys.stderr)
        if args.backend == "auto":
            print("Untuk mode auto, pastikan dependensi YOLO tersedia: python -m pip install -r requirements-yolo.txt", file=sys.stderr)
        return 1

    # Nama dasar yang sama dengan ekstensi berbeda (a.png & a.jpg) akan saling menimpa crop
    # dan preview; beri akhiran ekstensi hanya pada file yang bentrok.
    stem_count: dict = {}
    for p_ in image_paths:
        stem_count[p_.stem.lower()] = stem_count.get(p_.stem.lower(), 0) + 1

    def out_stem(p_: Path) -> str:
        return p_.stem if stem_count[p_.stem.lower()] == 1 else f"{p_.stem}_{p_.suffix.lstrip('.').lower()}"

    total, without_faces, skipped = 0, 0, 0
    report = output_dir / "laporan_deteksi.csv"
    auto_report = output_dir / "laporan_auto_verifikasi.csv"
    auto_status_counts = {}

    def matching_boxes_count(cascade_boxes, yolo_boxes, threshold):
        """Hitung pasangan satu-ke-satu dengan IoU minimal threshold; ini indikasi kesesuaian, bukan ground truth."""
        pairs = []
        for ci, cb in enumerate(cascade_boxes):
            for yi, yitem in enumerate(yolo_boxes):
                yb = yitem[0]
                overlap = iou(cb, yb)
                if overlap >= threshold:
                    pairs.append((overlap, ci, yi))
        used_c, used_y = set(), set()
        for overlap, ci, yi in sorted(pairs, reverse=True):
            if ci not in used_c and yi not in used_y:
                used_c.add(ci); used_y.add(yi)
        return len(used_c)

    with report.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "backend", "wajah_ke", "x", "y", "lebar", "tinggi", "confidence", "file_crop"])
        auto_file = auto_report.open("w", newline="", encoding="utf-8-sig") if args.backend == "auto" else None
        try:
            auto_writer = csv.writer(auto_file) if auto_file else None
            if auto_writer:
                auto_writer.writerow(["file", "jumlah_cascade", "jumlah_yolo", "pasangan_cocok_iou", "ambang_iou", "sumber_crop_final", "status", "perlu_tinjau_manual"])
            for path in image_paths:
                image = read_image(path)
                if image is None:
                    print(f"[LEWAT] tidak bisa membaca {path.name}"); skipped += 1
                    if auto_writer: auto_writer.writerow([path.name, "", "", "", args.auto_iou_match, "tidak ada", "GAGAL_BACA", "ya"])
                    continue

                effective_backend = args.backend
                auto_status = ""
                cascade_boxes = []
                yolo_boxes = []
                cascade_error = ""
                yolo_error = ""
                try:
                    if args.backend == "cascade":
                        boxes = detect_cascade(image, detector, args.mode)
                    elif args.backend == "yolo":
                        boxes = detect_yolo(image, detector, args.conf, args.iou, args.imgsz, args.device)
                    else:
                        try:
                            cascade_boxes = detect_cascade(image, cascade_detector, args.mode)
                        except Exception as exc:
                            cascade_error = str(exc)
                        try:
                            yolo_boxes = detect_yolo(image, yolo_detector, args.conf, args.iou, args.imgsz, args.device)
                        except Exception as exc:
                            yolo_error = str(exc)

                        matched = matching_boxes_count(cascade_boxes, yolo_boxes, args.auto_iou_match)
                        if yolo_error:
                            # Keep Cascade results as provisional fallback, clearly requiring review.
                            boxes = cascade_boxes
                            effective_backend = "cascade"
                            auto_status = "YOLO_ERROR_CASCADE_FALLBACK_TINJAU_MANUAL"
                            print(f"[AUTO-PERINGATAN] {path.name}: YOLO gagal ({yolo_error}); fallback Cascade.")
                        elif yolo_boxes:
                            # YOLO is the primary source when it returned at least one detection.
                            boxes = yolo_boxes
                            effective_backend = "yolo"
                            if not cascade_error and len(cascade_boxes) == len(yolo_boxes) == matched:
                                auto_status = "SEPAKAT_CASCADE_YOLO"
                            else:
                                auto_status = "BERBEDA_YOLO_DIPAKAI_TINJAU_MANUAL"
                                print(f"[AUTO-TINJAU] {path.name}: Cascade={len(cascade_boxes)}, YOLO={len(yolo_boxes)}, cocok={matched}; crop final dari YOLO.")
                        elif cascade_boxes:
                            # Both were run; YOLO found none, so preserve Cascade candidates as tentative fallback.
                            boxes = cascade_boxes
                            effective_backend = "cascade"
                            auto_status = "YOLO_KOSONG_CASCADE_FALLBACK_TINJAU_MANUAL"
                            print(f"[AUTO-TINJAU] {path.name}: YOLO tidak menemukan wajah; {len(cascade_boxes)} kandidat Cascade dipertahankan untuk pemeriksaan manual.")
                        else:
                            boxes = []
                            effective_backend = "yolo"
                            auto_status = "KEDUA_DETEKTOR_TIDAK_MENDETEKSI"
                        if cascade_error:
                            if yolo_error:
                                auto_status = "BOTH_DETECTORS_ERROR_TINJAU_MANUAL"
                            elif yolo_boxes:
                                auto_status = "CASCADE_ERROR_YOLO_DIPAKAI_TINJAU_MANUAL"
                            else:
                                auto_status = "CASCADE_ERROR_YOLO_KOSONG_TINJAU_MANUAL"
                            print(f"[AUTO-PERINGATAN] {path.name}: Cascade error ({cascade_error}).")
                        auto_status_counts[auto_status] = auto_status_counts.get(auto_status, 0) + 1
                        if auto_writer:
                            auto_writer.writerow([path.name, len(cascade_boxes) if not cascade_error else "ERROR", len(yolo_boxes) if not yolo_error else "ERROR", matched, args.auto_iou_match, effective_backend, auto_status, "ya" if ("TINJAU" in auto_status or "ERROR" in auto_status) else "tidak"])
                except Exception as exc:
                    print(f"[ERROR] {path.name}: {exc}"); skipped += 1
                    if auto_writer:
                        auto_writer.writerow([path.name, "", "", "", args.auto_iou_match, "tidak ada", f"ERROR:{exc}", "ya"])
                    continue

                count = len(boxes)
                if count == 0:
                    without_faces += 1
                    print(f"[KOSONG] {path.name}: tidak ada wajah terpilih")
                else:
                    for index, item in enumerate(boxes, 1):
                        if effective_backend == "yolo":
                            box, score = item
                        else:
                            box, score = item, None
                        crop_img = crop(image, box, args.padding)
                        crop_path = output_dir / f"{out_stem(path)}_wajah{index}.png"
                        if crop_img.size == 0 or not write_image(crop_path, crop_img):
                            print(f"[ERROR] gagal menyimpan crop {crop_path.name}"); continue
                        x, y, w, h = box
                        writer.writerow([path.name, f"auto:{effective_backend}" if args.backend == "auto" else effective_backend, index, x, y, w, h,
                                         f"{score:.4f}" if score is not None else "", crop_path.name])
                        total += 1
                    print(f"[OK] {path.name}: {count} crop (sumber={effective_backend}{'; '+auto_status if auto_status else ''})")

                if not args.no_preview:
                    prev_path = preview_dir / f"{out_stem(path)}_deteksi.png"
                    if not write_image(prev_path, make_preview(image, boxes, effective_backend)):
                        print(f"[PERINGATAN] gagal menyimpan pratinjau {prev_path.name}")
        finally:
            if auto_file:
                auto_file.close()

    print("\n=== Ringkasan ===")
    print(f"Gambar ditemukan       : {len(image_paths)}")
    print(f"Gambar dilewati/error  : {skipped}")
    print(f"Gambar tanpa deteksi   : {without_faces}")
    print(f"Crop wajah tersimpan   : {total}")
    print(f"Folder crop            : {output_dir}")
    print(f"Laporan CSV            : {report}")
    if args.backend == "auto":
        print(f"Laporan verifikasi AUTO: {auto_report}")
        print("Status AUTO:")
        for status, amount in sorted(auto_status_counts.items()): print(f"  {status}: {amount} gambar")
        print("Kesepakatan antar-detektor bukan jaminan kebenaran; tinjau crop/status berbeda secara manual.")
    if not args.no_preview:
        print(f"Pratinjau               : {preview_dir}")
    print("Periksa hasil crop secara manual sebelum memasukkannya ke dataset ekspresi.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
