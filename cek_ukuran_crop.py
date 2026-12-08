"""Cek cepat ukuran crop dataset (hanya membaca header gambar, tidak mengubah/menghapus berkas).

Pemakaian (dari folder proyek):
    python cek_ukuran_crop.py                 # batas default 128 piksel (sisi terpendek)
    python cek_ukuran_crop.py --batas 96
Keluaran: ringkasan per kelas dan per sumber di terminal + ukuran_crop.csv (semua berkas).
"""
import argparse
import csv
import os
import statistics as st
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def sumber(nama):
    """Sumber ditebak dari awalan nama berkas sebelum garis bawah pertama (mis. 86, makeine)."""
    return nama.split("_")[0]


def baca(dataset):
    baris = []
    for kelas in sorted(os.listdir(dataset)):
        d = os.path.join(dataset, kelas)
        if not os.path.isdir(d):
            continue
        for nama in sorted(os.listdir(d)):
            if not nama.lower().endswith(EXT):
                continue
            try:
                with Image.open(os.path.join(d, nama)) as im:
                    w, h = im.size
            except Exception as e:
                print(f"[LEWAT] {kelas}/{nama}: {e}")
                continue
            baris.append((kelas, sumber(nama), nama, w, h, min(w, h)))
    return baris


def ringkas(judul, kunci, baris, batas):
    print(f"\n== {judul} (sisi terpendek, piksel) ==")
    print(f"{'':<14}{'jumlah':>7}{'min':>6}{'median':>8}{'maks':>7}{'<32':>6}{'<64':>6}{'<96':>6}{f'<{batas}':>7}")
    grup = {}
    for b in baris:
        grup.setdefault(kunci(b), []).append(b[5])
    for k in sorted(grup):
        v = grup[k]
        print(f"{k:<14}{len(v):>7}{min(v):>6}{int(st.median(v)):>8}{max(v):>7}"
              f"{sum(x < 32 for x in v):>6}{sum(x < 64 for x in v):>6}{sum(x < 96 for x in v):>6}{sum(x < batas for x in v):>7}")
    v = [b[5] for b in baris]
    print(f"{'SEMUA':<14}{len(v):>7}{min(v):>6}{int(st.median(v)):>8}{max(v):>7}"
          f"{sum(x < 32 for x in v):>6}{sum(x < 64 for x in v):>6}{sum(x < 96 for x in v):>6}{sum(x < batas for x in v):>7}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(BASE, "dataset"))
    ap.add_argument("--batas", type=int, default=128, help="sisi terpendek minimum (piksel)")
    a = ap.parse_args()
    baris = baca(a.dataset)
    if not baris:
        raise SystemExit("Tidak ada gambar ditemukan.")
    ringkas("Per kelas", lambda b: b[0], baris, a.batas)
    ringkas("Per sumber (awalan nama berkas)", lambda b: b[1], baris, a.batas)
    print(f"\n== Sumber x kelas: jumlah citra < {a.batas} px ==")
    kelas = sorted({b[0] for b in baris})
    print(f"{'':<14}" + "".join(f"{k:>10}" for k in kelas))
    for s in sorted({b[1] for b in baris}):
        print(f"{s:<14}" + "".join(
            f"{sum(1 for b in baris if b[0] == k and b[1] == s and b[5] < a.batas):>10}" for k in kelas))
    out = os.path.join(BASE, "ukuran_crop.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["kelas", "sumber", "berkas", "lebar", "tinggi", "sisi_terpendek", f"kurang_dari_{a.batas}"])
        for b in baris:
            w.writerow([*b, "ya" if b[5] < a.batas else "tidak"])
    print(f"\nDaftar lengkap: {out}")
