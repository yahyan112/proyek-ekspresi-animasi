"""
klasifikasi_ekspresi_lbp_knn.py
Klasifikasi Ekspresi Wajah Karakter Animasi 2D menggunakan LBP dan k-NN.

Konfigurasi akhir: citra abu-abu 128x128 (INTER_AREA) -> LBP default (P=8, R=1, 256 bin) per blok 4x4
-> 4096 fitur -> k-NN dengan jarak chi-square (k dipilih lewat cross-validation).
(Varian LBP uniform 59 bin / 944 fitur: ubah LBP_METHOD dan LBP_BINS di bawah; hasilnya setara.)

Alur: muat dataset -> ekstraksi LBP -> cari k terbaik (cross-validation)
      -> evaluasi hold-out 80:20 -> K-fold CV -> uji leave-one-anime-out
      -> confusion matrix -> simpan model_knn.pkl (dilatih ulang pada SELURUH data)

Jalankan training :  python klasifikasi_ekspresi_lbp_knn.py
Prediksi 1 gambar :  python klasifikasi_ekspresi_lbp_knn.py --prediksi path\\gambar.png
(atau panggil fungsi prediksi_ekspresi("path/gambar.png") dari skrip lain)
"""
import argparse
import csv
import os
import sys
from datetime import datetime
import cv2
import joblib
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import local_binary_pattern
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay, f1_score)
from sklearn.metrics.pairwise import additive_chi2_kernel

# ---------------- Konfigurasi ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset")
MODEL_PATH = os.path.join(BASE_DIR, "model_knn.pkl")
OUT_DIR = os.path.join(BASE_DIR, "hasil_klasifikasi")   # log, laporan, daftar salah prediksi
K_NEIGHBORS = 5            # dipakai jika pencarian k otomatis dimatikan
CARI_K_TERBAIK = True      # True = cari k terbaik lewat cross-validation
TEST_SIZE = 0.2
RANDOM_STATE = 42

IMG_SIZE = (128, 128)      # ukuran citra setelah resize
LBP_P, LBP_R = 8, 1        # 8 tetangga, radius 1
LBP_METHOD = "default"     # "default" = 256 bin; "nri_uniform" = 59 bin (eksperimen pembanding)
LBP_BINS = 256             # 256 untuk default, 59 untuk nri_uniform
LBP_GRID = (4, 4)          # 4x4 = 16 blok -> 16 x 256 = 4096 fitur
VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class Tee:
    """Menyalin semua keluaran terminal ke file log (bukti eksekusi untuk laporan)."""
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for st in self.streams:
            st.write(data)
    def flush(self):
        for st in self.streams:
            st.flush()


# ---------------- Ekstraksi fitur LBP ----------------
def baca_gray(path):
    try:
        data = np.fromfile(path, dtype=np.uint8)   # aman untuk path Windows
    except OSError:
        return None
    if data.size == 0:                             # file 0 byte membuat imdecode melempar error
        return None
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def ekstrak_lbp(gray, grid=LBP_GRID):
    gray = cv2.resize(gray, IMG_SIZE, interpolation=cv2.INTER_AREA)
    lbp = local_binary_pattern(gray, LBP_P, LBP_R, method=LBP_METHOD)
    h, w = lbp.shape
    gy, gx = grid
    fitur = []
    for i in range(gy):
        for j in range(gx):
            blok = lbp[i * h // gy:(i + 1) * h // gy, j * w // gx:(j + 1) * w // gx]
            hist, _ = np.histogram(blok, bins=np.arange(0, LBP_BINS + 1))
            hist = hist.astype("float32")
            hist /= (hist.sum() + 1e-7)
            fitur.append(hist)
    return np.concatenate(fitur)


def muat_dataset(folder):
    if not os.path.isdir(folder):
        raise SystemExit(f"Folder dataset tidak ditemukan: {folder}")
    kelas = sorted(d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d)))
    if len(kelas) < 2:
        raise SystemExit("Dataset butuh minimal 2 sub-folder kelas (mis. senang, sedih).")
    X, y, paths = [], [], []
    for k in kelas:
        n = 0
        for nama in sorted(os.listdir(os.path.join(folder, k))):
            if not nama.lower().endswith(VALID_EXT):
                continue
            img = baca_gray(os.path.join(folder, k, nama))
            if img is None:
                print(f"[LEWAT] gagal baca: {k}/{nama}")
                continue
            X.append(ekstrak_lbp(img))
            y.append(k)
            paths.append(f"{k}/{nama}")
            n += 1
        print(f"Kelas '{k}': {n} citra")
    return np.array(X), np.array(y), paths


# ---------------- k-NN dengan jarak chi-square ----------------
def jarak_chi2(A, B):
    """Jarak chi-square: sum((a-b)^2/(a+b)). Dihitung sebagai negatif dari additive_chi2_kernel."""
    return -additive_chi2_kernel(A, B)


def buat_knn(k):
    return KNeighborsClassifier(n_neighbors=k, metric="precomputed")


def cv_akurasi(D, y, k, n_lipat):
    """Rata-rata akurasi stratified K-fold memakai matriks jarak yang sudah dihitung."""
    skf = StratifiedKFold(n_lipat, shuffle=True, random_state=RANDOM_STATE)
    skor = []
    for tr, te in skf.split(np.zeros(len(y)), y):
        m = buat_knn(min(k, len(tr))).fit(D[np.ix_(tr, tr)], y[tr])
        skor.append(accuracy_score(y[te], m.predict(D[np.ix_(te, tr)])))
    return float(np.mean(skor))


def uji_per_anime(D, y, paths, k, kelas_n):
    """Leave-one-anime-out; kelompok = awalan nama berkas sebelum '_' (mis. 86, makeine)."""
    grup = np.array([os.path.basename(p).split("_")[0] for p in paths])
    print("== Uji leave-one-anime-out (latih di anime lain, uji di anime ini) ==")
    if len(set(grup)) < 2:
        print("[INFO] hanya satu kelompok dari awalan nama berkas; uji ini dilewati.\n")
        return
    for g in sorted(set(grup)):
        te, tr = np.where(grup == g)[0], np.where(grup != g)[0]
        if len(te) < 20:
            print(f"  [LEWAT] kelompok '{g}' hanya {len(te)} citra")
            continue
        pred = buat_knn(k).fit(D[np.ix_(tr, tr)], y[tr]).predict(D[np.ix_(te, tr)])
        base = np.bincount(y[te], minlength=kelas_n).max() / len(te) * 100
        print(f"  uji={g:<12} n={len(te):4d} akurasi={accuracy_score(y[te], pred)*100:5.1f}% "
              f"| baseline kelas terbanyak={base:5.1f}%")
    print()


# ---------------- Training & evaluasi ----------------
def latih(tampilkan=False):
    print("== Memuat dataset & ekstraksi fitur LBP ==")
    X, y, paths = muat_dataset(DATASET_PATH)
    if len(y) == 0 or X.size == 0:
        raise SystemExit("Dataset belum berisi citra. Masukkan crop wajah ke dataset/<kelas>/ terlebih dahulu.")
    encoder = LabelEncoder()
    y = encoder.fit_transform(y)
    jumlah = np.unique(y, return_counts=True)[1]
    if len(jumlah) < 2:
        raise SystemExit("Dataset harus memiliki minimal dua kelas yang berisi citra.")
    if jumlah.min() < 3:
        raise SystemExit("Setiap kelas butuh minimal 3 citra untuk split stratified (disarankan 50-100 per kelas).")
    print(f"Total: {len(y)} citra | dimensi fitur: {X.shape[1]}")
    print(f"Baseline tebak-kelas-terbanyak: {jumlah.max()/len(y)*100:.1f}% | peluang acak: {100/len(jumlah):.1f}%\n")

    D = jarak_chi2(X, X)           # matriks jarak seluruh data (dipakai ulang untuk semua evaluasi)

    # Target 80:20; jika dataset kecil, pastikan test set dapat memuat minimal
    # satu citra per kelas sehingga stratifikasi tidak gagal karena ukuran test set.
    test_count = max(int(np.ceil(TEST_SIZE * len(y))), len(encoder.classes_))
    if len(y) - test_count < len(encoder.classes_):
        raise SystemExit(
            f"Dataset terlalu kecil untuk split stratified: {len(y)} citra untuk "
            f"{len(encoder.classes_)} kelas. Tambahkan citra per kelas."
        )
    # Pembagian dilakukan pada indeks agar nama berkas data uji dapat dilacak.
    idx_tr, idx_te = train_test_split(
        np.arange(len(y)), test_size=test_count, stratify=y, random_state=RANDOM_STATE)
    y_tr, y_te = y[idx_tr], y[idx_te]
    D_tr = D[np.ix_(idx_tr, idx_tr)]
    print(f"Data latih: {len(y_tr)} | Data uji: {len(y_te)}\n")

    best_k = K_NEIGHBORS
    if CARI_K_TERBAIK:
        n_splits = max(2, min(5, int(np.unique(y_tr, return_counts=True)[1].min())))
        print(f"== Mencari k terbaik ({n_splits}-fold CV pada data latih, jarak chi-square) ==")
        terbaik = -1
        # Batasi k agar setiap fold training memiliki cukup sampel untuk tetangga.
        max_k_cv = len(y_tr) - int(np.ceil(len(y_tr) / n_splits))
        for k in range(1, min(15, max_k_cv) + 1, 2):
            skor = cv_akurasi(D_tr, y_tr, k, n_splits)
            print(f"k={k:2d} -> akurasi CV {skor*100:.2f}%")
            if skor > terbaik:
                best_k, terbaik = k, skor
        print(f"\nk terbaik = {best_k}\n")

    model = buat_knn(best_k).fit(D_tr, y_tr)
    pred = model.predict(D[np.ix_(idx_te, idx_tr)])
    label = np.arange(len(encoder.classes_))
    acc = accuracy_score(y_te, pred) * 100
    print("== Hasil pada data uji ==")
    print(f"Akurasi: {acc:.2f}%")
    print(f"Balanced accuracy: {balanced_accuracy_score(y_te, pred)*100:.2f}% | "
          f"Macro-F1: {f1_score(y_te, pred, average='macro', zero_division=0)*100:.2f}%\n")
    laporan = classification_report(y_te, pred, labels=label, target_names=encoder.classes_, zero_division=0)
    print(laporan)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(f"k terbaik = {best_k}\nAkurasi data uji = {acc:.2f}%\n\n{laporan}")

    # Daftar prediksi data uji + khusus yang salah (untuk analisis Subbab 4.2 laporan)
    baris = [(paths[i], encoder.classes_[t], encoder.classes_[p])
             for i, t, p in zip(idx_te, y_te, pred)]
    with open(os.path.join(OUT_DIR, "prediksi_data_uji.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["berkas", "label_asli", "prediksi", "benar"])
        for b in baris:
            w.writerow([*b, "ya" if b[1] == b[2] else "tidak"])
    salah = [b for b in baris if b[1] != b[2]]
    with open(os.path.join(OUT_DIR, "salah_prediksi.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["berkas", "label_asli", "prediksi"]); w.writerows(salah)
    print(f"Salah prediksi: {len(salah)} dari {len(baris)} citra uji -> {os.path.join(OUT_DIR, 'salah_prediksi.csv')}")
    for b in salah:
        print(f"  [SALAH] {b[0]}: asli={b[1]}, prediksi={b[2]}")
    print()

    # K-Fold CV pada seluruh data (seperti paper acuan: 5-fold & 10-fold)
    min_kelas = int(jumlah.min())
    for nf in (5, 10):
        if nf > min_kelas:
            print(f"[INFO] {nf}-fold dilewati (citra per kelas hanya {min_kelas}).")
            continue
        print(f"{nf}-Fold CV: rata-rata {cv_akurasi(D, y, best_k, nf)*100:.2f}%")
    print("(Catatan: frame yang mirip dari adegan sama dapat bocor antar lipatan, angka CV bisa sedikit optimis.)\n")

    uji_per_anime(D, y, paths, best_k, len(encoder.classes_))

    # Confusion matrix
    cm = confusion_matrix(y_te, pred, labels=label)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=encoder.classes_).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix LBP + k-NN (k={best_k}, chi-square)")
    fig.tight_layout()
    out = os.path.join(BASE_DIR, "confusion_matrix.png")
    fig.savefig(out, dpi=150)
    print(f"Confusion matrix disimpan: {out}")

    # Model akhir dilatih ulang pada SELURUH data (hasil evaluasi di atas tetap dari pembagian latih/uji).
    final = buat_knn(best_k).fit(D, y)
    joblib.dump({"model": final, "X_latih": X, "grid": LBP_GRID, "encoder": encoder,
                 "k": best_k, "jarak": "chi2", "lbp": LBP_METHOD}, MODEL_PATH)
    print(f"Model disimpan (dilatih pada seluruh {len(y)} citra): {MODEL_PATH}")
    # plt.show() memblokir program sampai jendela ditutup; itu merusak pengukuran
    # benchmark_monitor.py dan membuat skrip menggantung di server tanpa layar.
    if tampilkan:
        plt.show()
    plt.close(fig)


# ---------------- Prediksi ----------------
def prediksi_ekspresi(path_gambar):
    """Memprediksi ekspresi dari satu citra wajah (sudah di-crop)."""
    if not os.path.exists(MODEL_PATH):
        raise SystemExit("model_knn.pkl belum ada. Jalankan training dulu.")
    bundle = joblib.load(MODEL_PATH)
    img = baca_gray(path_gambar)
    if img is None:
        raise SystemExit(f"Gambar tidak bisa dibaca: {path_gambar}")
    fitur = ekstrak_lbp(img, grid=bundle["grid"]).reshape(1, -1)
    d = jarak_chi2(fitur, bundle["X_latih"])
    pred_num = int(bundle["model"].predict(d)[0])
    encoder = bundle.get("encoder")
    label = str(encoder.inverse_transform([pred_num])[0]) if encoder is not None else str(pred_num)
    proba = bundle["model"].predict_proba(d)[0]
    print(f"{os.path.basename(path_gambar)} -> {label} (keyakinan {proba.max()*100:.0f}%)")
    return label


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prediksi", help="path gambar untuk diprediksi (tanpa training)")
    ap.add_argument("--tampilkan", action="store_true",
                    help="tampilkan jendela confusion matrix setelah training (default: hanya disimpan ke PNG)")
    args = ap.parse_args()
    if args.prediksi:
        prediksi_ekspresi(args.prediksi)
    else:
        os.makedirs(OUT_DIR, exist_ok=True)
        log_path = os.path.join(OUT_DIR, "log_eksekusi.txt")
        with open(log_path, "w", encoding="utf-8") as log:
            asli = sys.stdout
            sys.stdout = Tee(asli, log)
            try:
                print(f"Waktu mulai: {datetime.now():%Y-%m-%d %H:%M:%S}")
                latih(tampilkan=args.tampilkan)
                print(f"Log eksekusi disimpan: {log_path}")
            finally:
                sys.stdout = asli
