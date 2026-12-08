#!/usr/bin/env python3
"""Buat/perbarui katalog metadata screenshot dan crop wajah.

Menelusuri screenshot_mentah/ dan dataset/<kelas>/, membuat katalog_dataset.xlsx.
Jika workbook sudah ada, kolom metadata manual dipertahankan untuk path yang sama.
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from typing import Dict, Iterable

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

BASE_DIR = Path(__file__).resolve().parent
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
CLASSES = ("senang", "sedih", "marah", "terkejut", "netral")
HEADERS = [
    "nama_file", "path_relatif", "tahap", "label_ekspresi", "judul_episode",
    "karakter", "sumber_url", "tanggal_pengambilan", "kualitas_citra", "catatan",
]
MANUAL_FIELDS = {"judul_episode", "karakter", "sumber_url", "tanggal_pengambilan", "kualitas_citra", "catatan"}


def scan_images() -> Dict[str, dict]:
    records: Dict[str, dict] = {}
    roots = [(BASE_DIR / "screenshot_mentah", "screenshot_mentah", "screenshot mentah", "")]
    # Kelas standar lebih dulu, lalu folder kelas lain yang ada di dataset/ (eksperimen juga membacanya).
    dataset_dir = BASE_DIR / "dataset"
    extra = sorted(p.name for p in dataset_dir.iterdir() if p.is_dir() and p.name not in CLASSES) if dataset_dir.is_dir() else []
    roots.extend((dataset_dir / label, f"dataset/{label}", "crop berlabel", label) for label in (*CLASSES, *extra))
    for folder, rel_root, stage, label in roots:
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in EXTS:
                continue
            rel = path.relative_to(BASE_DIR).as_posix()
            records[rel] = {
                "nama_file": path.name,
                "path_relatif": rel,
                "tahap": stage,
                "label_ekspresi": label,
                "judul_episode": "",
                "karakter": "",
                "sumber_url": "",
                "tanggal_pengambilan": "",
                "kualitas_citra": "",
                "catatan": "",
            }
    return records


def load_existing(path: Path) -> Dict[str, dict]:
    if not path.is_file():
        return {}
    try:
        wb = load_workbook(path, read_only=True, data_only=True)
        ws = wb.active
        rows = ws.iter_rows(values_only=True)
        headers = next(rows, ())
        indexes = {str(h).strip(): i for i, h in enumerate(headers) if h is not None}
        if "path_relatif" not in indexes:
            return {}
        saved: Dict[str, dict] = {}
        for row in rows:
            rel = row[indexes["path_relatif"]] if indexes["path_relatif"] < len(row) else None
            if not rel:
                continue
            saved[str(rel)] = {
                field: (row[indexes[field]] if indexes.get(field, 9999) < len(row) else "") or ""
                for field in MANUAL_FIELDS
            }
        wb.close()
        return saved
    except Exception as exc:
        print(f"[PERINGATAN] Workbook lama tidak dapat dibaca; metadata lama tidak dipakai: {exc}")
        return {}


def write_workbook(path: Path, records: Dict[str, dict]) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Katalog"
    ws.append(HEADERS)
    for rel in sorted(records):
        rec = records[rel]
        ws.append([rec.get(h, "") for h in HEADERS])
    header_fill = PatternFill("solid", fgColor="17365D")
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    widths = [26, 40, 20, 18, 24, 20, 40, 22, 18, 36]
    for i, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = width
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    ws.row_dimensions[1].height = 32
    ws.sheet_view.showGridLines = False
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Buat/perbarui katalog_dataset.xlsx.")
    parser.add_argument("--output", default=str(BASE_DIR / "katalog_dataset.xlsx"), help="Path keluaran XLSX.")
    args = parser.parse_args()
    output = Path(args.output).expanduser().resolve()
    old_meta = load_existing(output)
    records = scan_images()
    preserved = 0
    for rel, rec in records.items():
        if rel in old_meta:
            for field, value in old_meta[rel].items():
                rec[field] = value
            preserved += 1
    try:
        write_workbook(output, records)
    except PermissionError:
        print(f"ERROR: tidak dapat menulis {output}. Tutup file di Excel lalu jalankan ulang.")
        return 1
    raw_count = sum(1 for r in records.values() if r["tahap"] == "screenshot mentah")
    labels_found = list(CLASSES) + sorted({r["label_ekspresi"] for r in records.values()
                                           if r["label_ekspresi"] and r["label_ekspresi"] not in CLASSES})
    per_class = {label: sum(1 for r in records.values() if r["label_ekspresi"] == label) for label in labels_found}
    print(f"Katalog disimpan: {output}")
    print(f"Total gambar ditemukan: {len(records)} (screenshot mentah: {raw_count})")
    for label in labels_found:
        print(f"  {label}: {per_class[label]}")
    print(f"Metadata manual dipertahankan untuk {preserved} path yang cocok.")
    if not records:
        print("Belum ada gambar; workbook dibuat dengan header saja. Masukkan gambar terlebih dahulu.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
