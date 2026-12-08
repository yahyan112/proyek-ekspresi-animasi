#!/usr/bin/env python3
"""Ekspor fitur LBP 4.096 dimensi per gambar mengikuti pipeline proyek.

Struktur dataset yang diharapkan:
    dataset/
      senang/*.png
      sedih/*.png
      marah/*.png
      terkejut/*.png
      netral/*.png

Contoh:
    python ekspor_fitur_lbp.py
    python ekspor_fitur_lbp.py --dataset "D:/proyek/dataset" --output "D:/proyek/hasil_fitur_lbp"
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

try:
    import cv2
    import numpy as np
    from skimage.feature import local_binary_pattern
except ImportError as exc:
    raise SystemExit(
        "Dependensi belum tersedia. Instal dengan:\n"
        "python -m pip install opencv-python scikit-image numpy\n"
        f"Detail: {exc}"
    )

IMG_SIZE = (128, 128)
LBP_P, LBP_R = 8, 1
LBP_GRID = (4, 4)
VALID_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
FEATURE_COUNT = LBP_GRID[0] * LBP_GRID[1] * (2 ** LBP_P)


def read_gray(path: Path):
    """Membaca citra grayscale dengan pendekatan yang sama dengan skrip proyek."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except (OSError, ValueError):
        return None


def extract_lbp(gray: np.ndarray) -> np.ndarray:
    """Resize -> LBP P=8/R=1 -> histogram 4x4 -> normalisasi -> 4096 fitur."""
    gray = cv2.resize(gray, IMG_SIZE, interpolation=cv2.INTER_AREA)
    lbp = local_binary_pattern(gray, LBP_P, LBP_R, method='default')
    h, w = lbp.shape
    gy, gx = LBP_GRID
    features = []
    for i in range(gy):
        for j in range(gx):
            block = lbp[i * h // gy:(i + 1) * h // gy,
                        j * w // gx:(j + 1) * w // gx]
            hist, _ = np.histogram(block, bins=np.arange(0, 2 ** LBP_P + 1))
            hist = hist.astype('float32')
            hist /= (hist.sum() + 1e-7)
            features.append(hist)
    result = np.concatenate(features).astype(np.float32, copy=False)
    if result.size != FEATURE_COUNT:
        raise ValueError(f'Dimensi fitur tidak sesuai: {result.size}, seharusnya {FEATURE_COUNT}')
    return result


def main() -> int:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='Ekspor vektor fitur LBP untuk setiap crop wajah.')
    parser.add_argument('--dataset', default=str(base / 'dataset'),
                        help='Folder dataset berisi subfolder per kelas (default: ./dataset).')
    parser.add_argument('--output', default=str(base / 'hasil_fitur_lbp'),
                        help='Folder output CSV/NPZ (default: ./hasil_fitur_lbp).')
    args = parser.parse_args()

    dataset_dir = Path(args.dataset).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    if not dataset_dir.is_dir():
        print(f'ERROR: folder dataset tidak ditemukan: {dataset_dir}', file=sys.stderr)
        return 2

    class_dirs = sorted([p for p in dataset_dir.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
    if len(class_dirs) < 2:
        print('ERROR: dataset harus memiliki minimal dua subfolder kelas.', file=sys.stderr)
        print('Contoh: dataset/senang/*.png dan dataset/sedih/*.png', file=sys.stderr)
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)
    feature_names = [f'fitur_{i + 1:04d}' for i in range(FEATURE_COUNT)]
    csv_path = output_dir / 'lbp_fitur_4096.csv'
    npz_path = output_dir / 'lbp_fitur_4096.npz'
    summary_path = output_dir / 'ringkasan_kelas.csv'
    errors_path = output_dir / 'gambar_gagal.csv'

    all_features = []
    all_labels = []
    all_files = []
    summary = []
    errors = []
    start = time.time()

    # Tulis CSV bertahap supaya hasil utama tidak perlu ditahan sebagai tabel pandas.
    with csv_path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['file', 'label', 'path_relatif'] + feature_names)
        for class_dir in class_dirs:
            img_paths = sorted(
                [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXT],
                key=lambda p: p.name.lower()
            )
            ok_count = 0
            for path in img_paths:
                gray = read_gray(path)
                if gray is None:
                    errors.append([class_dir.name, path.name, 'gagal membaca gambar'])
                    continue
                try:
                    feature = extract_lbp(gray)
                    rel_path = str(path.relative_to(dataset_dir))
                    writer.writerow([path.name, class_dir.name, rel_path] + [float(v) for v in feature])
                    all_features.append(feature)
                    all_labels.append(class_dir.name)
                    all_files.append(path.name)
                    ok_count += 1
                except Exception as exc:
                    errors.append([class_dir.name, path.name, repr(exc)])
            summary.append([class_dir.name, len(img_paths), ok_count,
                            (ok_count / max(1, sum(1 for c in class_dirs for p in c.iterdir()
                                                  if p.is_file() and p.suffix.lower() in VALID_EXT))) * 100])
            print(f"{class_dir.name}: {ok_count}/{len(img_paths)} gambar berhasil")

    if not all_features:
        print('ERROR: tidak ada gambar yang berhasil diproses.', file=sys.stderr)
        return 1

    X = np.vstack(all_features).astype(np.float32, copy=False)
    y = np.asarray(all_labels, dtype=str)
    file_names = np.asarray(all_files, dtype=str)
    np.savez_compressed(npz_path, X=X, y=y, files=file_names,
                        feature_names=np.asarray(feature_names, dtype=str))

    with summary_path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['kelas', 'gambar_valid_ditemukan', 'gambar_berhasil_diproses', 'catatan_persentase_dari_total_valid_ditemukan'])
        writer.writerows(summary)
    with errors_path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['label', 'file', 'alasan'])
        writer.writerows(errors)

    print('\n=== Ringkasan ===')
    print(f'Gambar berhasil diproses : {len(X)}')
    print(f'Jumlah kelas             : {len(np.unique(y))}')
    print(f'Dimensi per gambar       : {X.shape[1]} fitur')
    print(f'Matriks fitur            : {X.shape[0]} × {X.shape[1]}')
    print(f'Waktu                    : {time.time() - start:.1f} detik')
    print(f'CSV fitur                : {csv_path}')
    print(f'NPZ fitur                : {npz_path}')
    print(f'Ringkasan kelas          : {summary_path}')
    print(f'Log gambar gagal         : {errors_path}')
    print('\nCSV bisa dibuka di Excel. File NPZ lebih praktis untuk pemrosesan machine learning berikutnya.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
