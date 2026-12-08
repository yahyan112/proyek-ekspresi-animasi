"""
eksperimen_lbp_knn.py
Eksperimen pembanding untuk LBP + k-NN (tanpa mengubah skrip utama).

Letakkan SEJAJAR dengan klasifikasi_ekspresi_lbp_knn.py (folder dataset/ ada di sebelahnya).

Yang diuji (semua opsional, bisa dikombinasikan):
  --ukuran     ukuran resize, mis. 128 256 512
  --k          nilai k TETAP, mis. 1 5 11 (tanpa memilih k dari data -> adil antar ukuran)
  --radius     radius LBP, mis. 1 2 4   | --radius-skala = radius ikut ukuran (128->1, 256->2, 512->4)
  --lbp        default (256 bin) | uniform (59 bin)
  --jarak      euclidean | chi2 (chi-square, umumnya lebih cocok untuk histogram)
  --interpolasi area | linear
  --pad        pad-to-square sebelum resize (wajah tidak gepeng)
  --seimbang   evaluasi tambahan: sampel acak sama banyak per kelas, diulang --ulang kali
  --per-anime  uji leave-one-anime-out (dikelompokkan dari awalan nama berkas sebelum "_")

Evaluasi memakai stratified K-fold CV (default 5) pada SELURUH data, prediksi digabung
(n = jumlah semua citra), sehingga lebih stabil daripada satu split uji ~190 citra.

Contoh:
  python eksperimen_lbp_knn.py
  python eksperimen_lbp_knn.py --ukuran 128 --k 5 11 --jarak euclidean chi2 --lbp default uniform
  python eksperimen_lbp_knn.py --ukuran 128 256 512 --radius-skala --k 5 11 --seimbang
"""
import argparse
import csv
import itertools
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.metrics.pairwise import additive_chi2_kernel, euclidean_distances
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset")
OUT_DIR = os.path.join(BASE_DIR, "hasil_eksperimen")
VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
LBP_P = 8
GRID = (4, 4)
SEED = 42


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for st in self.streams:
            st.write(data)

    def flush(self):
        for st in self.streams:
            st.flush()


# ---------------- Muat & fitur ----------------
def baca_gray(path):
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def daftar_berkas(folder):
    if not os.path.isdir(folder):
        raise SystemExit(f"Folder dataset tidak ditemukan: {folder}")
    kelas = sorted(d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d)))
    if len(kelas) < 2:
        raise SystemExit("Dataset butuh minimal 2 sub-folder kelas.")
    paths, labels = [], []
    for k in kelas:
        for nama in sorted(os.listdir(os.path.join(folder, k))):
            if nama.lower().endswith(VALID_EXT):
                paths.append(os.path.join(folder, k, nama))
                labels.append(k)
    return paths, np.array(labels), kelas


def siapkan(gray, ukuran, interp, pad):
    if pad:
        h, w = gray.shape
        s = max(h, w)
        atas = (s - h) // 2
        kiri = (s - w) // 2
        gray = cv2.copyMakeBorder(gray, atas, s - h - atas, kiri, s - w - kiri, cv2.BORDER_REPLICATE)
    return cv2.resize(gray, (ukuran, ukuran), interpolation=interp)


def fitur_lbp(gray, radius, metode):
    if metode == "uniform":
        lbp = local_binary_pattern(gray, LBP_P, radius, method="nri_uniform")   # 0..58
        bins = 59
    else:
        lbp = local_binary_pattern(gray, LBP_P, radius, method="default")        # 0..255
        bins = 256
    h, w = lbp.shape
    gy, gx = GRID
    out = []
    for i in range(gy):
        for j in range(gx):
            blok = lbp[i * h // gy:(i + 1) * h // gy, j * w // gx:(j + 1) * w // gx]
            hist, _ = np.histogram(blok, bins=np.arange(0, bins + 1))
            hist = hist.astype("float32")
            hist /= (hist.sum() + 1e-7)
            out.append(hist)
    return np.concatenate(out)


def ekstrak_semua(paths, ukuran, radius, metode, interp, pad):
    X, ok = [], []
    for i, p in enumerate(paths):
        g = baca_gray(p)
        if g is None:
            print(f"[LEWAT] gagal baca: {p}")
            continue
        X.append(fitur_lbp(siapkan(g, ukuran, interp, pad), radius, metode))
        ok.append(i)
    return np.array(X), np.array(ok)


def matriks_jarak(X, jarak):
    if jarak == "chi2":
        return -additive_chi2_kernel(X)          # chi-square: sum((x-y)^2/(x+y))
    return euclidean_distances(X)


# ---------------- Evaluasi ----------------
def cv_prediksi(D, y, idx, k, n_lipat):
    ys = y[idx]
    pred = np.empty_like(ys)
    n_lipat = max(2, min(n_lipat, int(np.bincount(ys).min())))
    skf = StratifiedKFold(n_lipat, shuffle=True, random_state=SEED)
    for tr, te in skf.split(idx, ys):
        a, b = idx[tr], idx[te]
        m = KNeighborsClassifier(n_neighbors=min(k, len(a)), metric="precomputed").fit(D[np.ix_(a, a)], y[a])
        pred[te] = m.predict(D[np.ix_(b, a)])
    return ys, pred


def metrik(ys, pred, n_kelas):
    share = np.bincount(pred, minlength=n_kelas) / len(pred)
    return {
        "acc": accuracy_score(ys, pred) * 100,
        "bal": balanced_accuracy_score(ys, pred) * 100,
        "f1": f1_score(ys, pred, average="macro", zero_division=0) * 100,
        "top": share.max() * 100,                 # porsi prediksi kelas terbanyak (indikator kolaps)
    }


def evaluasi_penuh(D, y, k, n_lipat, n_kelas):
    idx = np.arange(len(y))
    return metrik(*cv_prediksi(D, y, idx, k, n_lipat), n_kelas)


def evaluasi_seimbang(D, y, k, n_lipat, n_kelas, ulang):
    n_min = int(np.bincount(y).min())
    hasil = []
    for s in range(ulang):
        rng = np.random.RandomState(SEED + s)
        idx = np.sort(np.concatenate([rng.choice(np.where(y == c)[0], n_min, replace=False)
                                      for c in range(n_kelas)]))
        hasil.append(metrik(*cv_prediksi(D, y, idx, k, n_lipat), n_kelas))
    ms = {}
    for key in hasil[0]:
        v = np.array([h[key] for h in hasil])
        ms[key], ms[key + "_sd"] = v.mean(), v.std()
    return ms, n_min


def evaluasi_per_anime(D, y, grup, k, n_kelas):
    hasil = {}
    for g in sorted(set(grup)):
        te = np.where(grup == g)[0]
        tr = np.where(grup != g)[0]
        if len(te) < 20 or len(tr) < k:
            continue
        m = KNeighborsClassifier(n_neighbors=k, metric="precomputed").fit(D[np.ix_(tr, tr)], y[tr])
        pred = m.predict(D[np.ix_(te, tr)])
        base = np.bincount(y[te], minlength=n_kelas).max() / len(te) * 100
        hasil[g] = (len(te), accuracy_score(y[te], pred) * 100, base)
    return hasil


# ---------------- Utama ----------------
def main():
    ap = argparse.ArgumentParser(description="Eksperimen LBP + k-NN")
    ap.add_argument("--ukuran", type=int, nargs="+", default=[128, 256, 512])
    ap.add_argument("--k", type=int, nargs="+", default=[1, 5, 11])
    ap.add_argument("--radius", type=int, nargs="+", default=[1])
    ap.add_argument("--radius-skala", action="store_true", help="radius = ukuran/128 (1, 2, 4)")
    ap.add_argument("--lbp", nargs="+", choices=["default", "uniform"], default=["default"])
    ap.add_argument("--jarak", nargs="+", choices=["euclidean", "chi2"], default=["euclidean"])
    ap.add_argument("--interpolasi", choices=["area", "linear"], default="area")
    ap.add_argument("--pad", action="store_true")
    ap.add_argument("--seimbang", action="store_true")
    ap.add_argument("--ulang", type=int, default=10)
    ap.add_argument("--per-anime", action="store_true")
    ap.add_argument("--lipat", type=int, default=5)
    ap.add_argument("--dataset", default=DATASET_PATH)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    log_path = os.path.join(OUT_DIR, "log_eksperimen.txt")
    with open(log_path, "w", encoding="utf-8") as log:
        asli = sys.stdout
        sys.stdout = Tee(asli, log)
        try:
            jalankan(args)
            print(f"\nLog disimpan: {log_path}")
        finally:
            sys.stdout = asli


def jalankan(args):
    print(f"Waktu mulai: {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"Argumen: {vars(args)}\n")
    paths, labels_str, kelas = daftar_berkas(args.dataset)
    interp = cv2.INTER_AREA if args.interpolasi == "area" else cv2.INTER_LINEAR
    n_kelas = len(kelas)
    print(f"Kelas: {kelas} | total berkas: {len(paths)}")
    cnt = {c: int((labels_str == c).sum()) for c in kelas}
    print(f"Jumlah per kelas: {cnt}")
    print(f"Baseline tebak-kelas-terbanyak: {max(cnt.values()) / len(paths) * 100:.1f}% | "
          f"peluang acak (seimbang): {100 / n_kelas:.1f}%\n")

    baris = []
    t0 = time.time()
    kombinasi = []
    for u in args.ukuran:
        radii = [max(1, round(u / 128))] if args.radius_skala else args.radius
        for r, lb in itertools.product(radii, args.lbp):
            kombinasi.append((u, r, lb))

    for (u, r, lb) in kombinasi:
        print(f"== Ekstraksi: ukuran={u}, radius={r}, LBP={lb}, interpolasi={args.interpolasi}, pad={args.pad} ==")
        X, ok = ekstrak_semua(paths, u, r, lb, interp, args.pad)
        y = np.array([kelas.index(l) for l in labels_str[ok]])
        grup = np.array([os.path.basename(paths[i]).split("_")[0] for i in ok])
        for jr in args.jarak:
            D = matriks_jarak(X, jr)
            for k in args.k:
                m = evaluasi_penuh(D, y, k, args.lipat, n_kelas)
                baris.append({"mode": "penuh", "ukuran": u, "radius": r, "lbp": lb, "jarak": jr, "k": k,
                              "n": len(y), **{kk: round(v, 2) for kk, v in m.items()}})
                if args.seimbang:
                    ms, n_min = evaluasi_seimbang(D, y, k, args.lipat, n_kelas, args.ulang)
                    baris.append({"mode": f"seimbang({n_min}/kelas x{args.ulang})", "ukuran": u, "radius": r,
                                  "lbp": lb, "jarak": jr, "k": k, "n": n_min * n_kelas,
                                  **{kk: round(v, 2) for kk, v in ms.items()}})
            if args.per_anime:
                print(f"  -- leave-one-anime-out (ukuran={u}, R={r}, {lb}, {jr}, k={args.k[0]}) --")
                if len(set(grup)) < 2:
                    print("  [INFO] hanya satu kelompok dari awalan nama berkas; dilewati.")
                else:
                    for g, (n, a, b) in evaluasi_per_anime(D, y, grup, args.k[0], n_kelas).items():
                        print(f"  uji={g:<12} n={n:4d} akurasi={a:5.1f}% | baseline kelas terbanyak di kelompok itu={b:5.1f}%")
        print(f"   (selesai, {time.time() - t0:.0f} dtk)\n")

    print("== RINGKASAN (stratified {}-fold CV, prediksi digabung) ==".format(args.lipat))
    print(f"{'mode':<24}{'uk':>5}{'R':>3} {'lbp':<8}{'jarak':<10}{'k':>3} {'n':>5} "
          f"{'akurasi':>9}{'bal.acc':>9}{'macroF1':>9}{'pred-top%':>10}")
    for b in baris:
        sd = lambda key: f"±{b[key + '_sd']:.1f}" if (key + "_sd") in b else ""
        print(f"{b['mode']:<24}{b['ukuran']:>5}{b['radius']:>3} {b['lbp']:<8}{b['jarak']:<10}{b['k']:>3} {b['n']:>5} "
              f"{b['acc']:>6.1f}{sd('acc'):<3}{b['bal']:>6.1f}{'':<3}{b['f1']:>6.1f}{'':<3}{b['top']:>7.1f}")
    print("\nCatatan: 'pred-top%' = porsi prediksi yang jatuh ke satu kelas terbanyak; makin jauh di atas porsi kelas "
          "aslinya, makin kuat kolaps ke satu kelas. Frame yang mirip dari adegan sama dapat bocor antar lipatan, "
          "sehingga angka CV bisa sedikit terlalu optimis.")
    csv_path = os.path.join(OUT_DIR, "hasil_eksperimen.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["mode", "ukuran", "radius", "lbp", "jarak", "k", "n",
                                          "acc", "acc_sd", "bal", "bal_sd", "f1", "f1_sd", "top", "top_sd"],
                           restval="")
        w.writeheader()
        w.writerows(baris)
    print(f"CSV disimpan: {csv_path}")


if __name__ == "__main__":
    main()
