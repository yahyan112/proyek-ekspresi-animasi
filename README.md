# Proyek Klasifikasi Ekspresi Wajah Karakter Animasi 2D

Proyek ini menyediakan alur kerja untuk mendeteksi dan memotong wajah karakter anime/animasi dari screenshot, menyusun dataset ekspresi, lalu mengklasifikasikan ekspresi menggunakan **Local Binary Pattern (LBP) dan k-Nearest Neighbors (k-NN)**.

Metode utama klasifikasi pada proyek ini adalah LBP + k-NN dengan jarak chi-square. Skrip eksperimen tambahan digunakan untuk membandingkan beberapa konfigurasi LBP dan k-NN, bukan untuk membandingkan HOG atau SVM.

## Alur kerja proyek

1. Masukkan screenshot ke folder `screenshot_mentah/`.
2. Jalankan deteksi wajah untuk menghasilkan crop wajah.
3. Periksa crop secara manual, lalu masukkan wajah yang sesuai ke folder kelas pada `dataset/`.
4. Periksa ukuran crop dan distribusi gambar bila diperlukan.
5. Jalankan klasifikasi LBP + k-NN untuk melatih model dan mengevaluasi hasilnya.
6. Ekspor fitur atau jalankan eksperimen parameter tambahan bila diperlukan.

Detektor hanya mencari lokasi wajah. Penentuan apakah wajah termasuk ekspresi **marah, netral, sedih, senang, atau terkejut** tetap harus dilakukan dan diperiksa secara manual.

## Isi proyek

### Skrip deteksi wajah

- `deteksi_wajah_dari_screenshot.py` — mendeteksi wajah secara batch dari `screenshot_mentah/`, menyimpan crop wajah ke `hasil_crop/`, pratinjau ke `hasil_deteksi/`, dan laporan CSV. Mendukung backend `cascade`, `yolo`, serta `auto`.
- `animeface_detector_upgrade.py` — mendeteksi wajah dari satu gambar dan menyimpan gambar beranotasi dengan kotak deteksi. Skrip ini tidak membuat crop wajah atau laporan CSV.
- `lbpcascade_animeface.xml` — bobot cascade anime-face yang digunakan oleh backend Cascade. File ini disertakan dalam ZIP.
- `PANDUAN_UPGRADE_ANIMEFACE.md` — panduan singkat penggunaan backend Cascade dan YOLO.

### Skrip klasifikasi dan pengolahan dataset

- `klasifikasi_ekspresi_lbp_knn.py` — skrip utama klasifikasi. Mengekstrak fitur LBP 4 × 4, mencari nilai k melalui cross-validation pada data latih, mengevaluasi data uji, menyimpan laporan, confusion matrix, dan model `model_knn.pkl`.
- `ekspor_fitur_lbp.py` — mengekstrak fitur LBP untuk semua gambar yang ditemukan langsung di dalam subfolder kelas, lalu menyimpannya ke CSV dan NPZ. Skrip ini hanya mengekspor fitur, bukan melatih classifier.
- `eksperimen_lbp_knn.py` — eksperimen variasi ukuran citra, radius LBP, jenis LBP, jarak, dan nilai k. Evaluasi menggunakan stratified K-fold cross-validation. Opsi tambahan tersedia untuk evaluasi dataset seimbang dan leave-one-anime-out.
- `cek_ukuran_crop.py` — memeriksa ukuran gambar dalam dataset dan membuat ringkasan ukuran per kelas serta perkiraan sumber berdasarkan awalan nama file. Skrip ini hanya membaca gambar; tidak mengubah atau menghapusnya.

### File dan artefak yang disertakan

- `model_knn.pkl` — file model k-NN yang sudah tersimpan dari proses pelatihan sebelumnya. Model akan ditimpa ketika skrip klasifikasi dijalankan kembali.
- `confusion_matrix.png` — confusion matrix hasil proses pelatihan sebelumnya. File ini akan ditimpa ketika pelatihan dijalankan kembali.
- `requirements.txt` — dependensi utama untuk deteksi Cascade, ekstraksi fitur, klasifikasi, dan pengolahan hasil.
- `requirements-yolo.txt` — dependensi tambahan untuk backend YOLO.

## Struktur folder

Lima folder kelas sudah disediakan di dalam `dataset/`. File gambar dataset tidak disertakan dalam ZIP; folder kelas berisi placeholder `.gitkeep` sampai gambar dimasukkan.

```text
proyek-ekspresi-animasi/
├── dataset/
│   ├── marah/
│   ├── netral/
│   ├── sedih/
│   ├── senang/
│   └── terkejut/
├── screenshot_mentah/       # tempat screenshot sumber
├── hasil_crop/              # crop wajah dan laporan deteksi
├── hasil_deteksi/           # pratinjau kotak deteksi
├── hasil_klasifikasi/       # log, laporan, dan CSV evaluasi
├── hasil_fitur_lbp/         # hasil ekspor fitur LBP
├── hasil_eksperimen/        # hasil eksperimen LBP + k-NN
├── deteksi_wajah_dari_screenshot.py
├── animeface_detector_upgrade.py
├── klasifikasi_ekspresi_lbp_knn.py
├── eksperimen_lbp_knn.py
├── ekspor_fitur_lbp.py
├── cek_ukuran_crop.py
├── lbpcascade_animeface.xml
├── model_knn.pkl
├── confusion_matrix.png
├── requirements.txt
└── requirements-yolo.txt
```

Folder keluaran seperti `screenshot_mentah/`, `hasil_crop/`, dan folder hasil lainnya dapat dibuat otomatis oleh skrip yang menggunakannya. Folder input `screenshot_mentah/` juga dapat dibuat sendiri sebelum menjalankan detektor.

## 1. Instalasi

Disarankan menggunakan Python 3.10 atau 3.11 dan environment virtual. Jalankan perintah dari folder `proyek-ekspresi-animasi/`.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Jika PowerShell menolak menjalankan skrip aktivasi, jalankan perintah berikut satu kali pada PowerShell:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Catatan dependensi:** `cek_ukuran_crop.py` menggunakan Pillow (`PIL`), sedangkan Pillow belum tercantum di `requirements.txt`. Untuk menggunakan skrip tersebut, pasang tambahan:

```bash
python -m pip install pillow
```

Backend YOLO bersifat opsional dan membutuhkan dependensi tambahan:

```bash
python -m pip install -r requirements-yolo.txt
```

## 2. Deteksi dan crop wajah dari screenshot

Buat folder `screenshot_mentah/` jika belum ada, lalu letakkan file gambar langsung di dalam folder tersebut. Detektor batch membaca file pada folder itu (bukan subfolder di dalamnya). Format yang didukung antara lain JPG, JPEG, PNG, BMP, WEBP, TIF, dan TIFF.

### Menggunakan Cascade

Cascade adalah backend default dan dapat menggunakan `lbpcascade_animeface.xml` yang sudah disertakan.

```bash
python deteksi_wajah_dari_screenshot.py
```

Mode Cascade dapat diatur berdasarkan prioritas deteksi:

```bash
python deteksi_wajah_dari_screenshot.py --backend cascade --mode recall
python deteksi_wajah_dari_screenshot.py --backend cascade --mode balanced
python deteksi_wajah_dari_screenshot.py --backend cascade --mode precision
```

- `recall` lebih agresif dalam mencari kandidat wajah, tetapi dapat menghasilkan lebih banyak false positive.
- `balanced` menjadi pilihan awal yang seimbang.
- `precision` lebih ketat dan berisiko melewatkan sebagian wajah.

Cascade memeriksa tiga tampilan grayscale: gambar asli, histogram equalization, dan CLAHE. Kotak yang beririsan kemudian digabungkan. Proses ini bukan pelatihan ulang model cascade dan tidak menjamin hasil lebih baik pada setiap gambar.

### Menggunakan YOLO

Pasang dependensi YOLO terlebih dahulu, kemudian jalankan:

```bash
python deteksi_wajah_dari_screenshot.py --backend yolo --imgsz 640 --device cpu
```

Jika bobot belum tersedia di cache, skrip akan mengambil `yolov8x6_animeface.pt` dari Hugging Face. Pengunduhan pertama membutuhkan koneksi internet dan ukuran bobot sekitar 195 MB. Ukuran inferensi yang lebih besar, misalnya `--imgsz 1280`, dapat menghasilkan pemrosesan yang lebih berat dan lebih lambat.

Contoh pengaturan confidence:

```bash
python deteksi_wajah_dari_screenshot.py --backend yolo --conf 0.25
python deteksi_wajah_dari_screenshot.py --backend yolo --conf 0.45
```

Confidence yang lebih rendah cenderung menangkap lebih banyak kandidat tetapi dapat menambah false positive. Confidence yang lebih tinggi membuat deteksi lebih ketat.

### Mode Auto: Cascade dan YOLO

Mode `auto` menjalankan kedua detektor pada setiap gambar untuk membandingkan hasilnya:

```bash
python deteksi_wajah_dari_screenshot.py --backend auto --imgsz 640 --device cpu
```

Aturan pemilihan crop pada mode Auto:

- Jika YOLO menemukan wajah, crop final diambil dari kotak YOLO. Hasil Cascade tetap dicatat sebagai pembanding.
- Jika YOLO tidak menemukan wajah tetapi Cascade menemukan kandidat, kandidat Cascade disimpan sebagai fallback sementara dan perlu diperiksa manual.
- Jika YOLO mengalami error, hasil Cascade dapat digunakan sebagai fallback sementara jika tersedia.
- Jika kedua detektor tidak menemukan wajah, tidak ada crop yang dibuat untuk gambar tersebut.

Untuk menggunakan bobot YOLO lokal pada mode Auto:

```bash
python deteksi_wajah_dari_screenshot.py --backend auto --imgsz 640 --device cpu --yolo-model "path/ke/yolov8x6_animeface.pt"
```

Kesesuaian kotak antara Cascade dan YOLO dihitung berdasarkan IoU. Nilai IoU tersebut hanya menunjukkan kesesuaian lokasi deteksi, bukan bukti bahwa wajah benar-benar terdeteksi dengan benar. Periksa crop dan status yang berbeda, fallback, atau error secara manual.

### Keluaran deteksi batch

- `hasil_crop/` — crop wajah hasil deteksi.
- `hasil_crop/laporan_deteksi.csv` — daftar crop, koordinat kotak, backend, dan nama file crop.
- `hasil_crop/laporan_auto_verifikasi.csv` — laporan perbandingan Cascade dan YOLO; hanya dibuat pada mode `auto`.
- `hasil_deteksi/` — gambar pratinjau dengan kotak deteksi. Gunakan `--no-preview` untuk menonaktifkan penyimpanan pratinjau.

Semua crop harus diperiksa sebelum dimasukkan ke dataset. Hasil detektor yang salah atau crop yang hanya berisi sebagian wajah dapat memengaruhi kualitas klasifikasi.

## 3. Deteksi satu gambar

Untuk memeriksa satu gambar menggunakan Cascade:

```bash
python animeface_detector_upgrade.py "screenshot_mentah/gambar.png"
```

Secara default, gambar hasil disimpan di samping gambar input dengan akhiran `_detected.png`.

Skrip satu gambar juga mendukung YOLO, tetapi bobot harus disediakan melalui `--model`:

```bash
python animeface_detector_upgrade.py "screenshot_mentah/gambar.png" --backend yolo --model "path/ke/yolov8x6_animeface.pt" --imgsz 640
```

Skrip ini hanya menyimpan gambar beranotasi. Untuk menghasilkan crop wajah dan laporan CSV secara batch, gunakan `deteksi_wajah_dari_screenshot.py`.

## 4. Menyusun dataset ekspresi

Pindahkan crop wajah yang telah diperiksa ke folder kelas yang sesuai:

```text
dataset/
├── marah/
├── netral/
├── sedih/
├── senang/
└── terkejut/
```

Pastikan label sesuai dengan ekspresi yang terlihat pada gambar. Hindari memberi label hanya berdasarkan konteks adegan atau dugaan emosi karakter. Usahakan jumlah gambar antarkelas seimbang dan gunakan variasi karakter, sumber animasi, ukuran wajah, serta bentuk ekspresi.

Skrip klasifikasi membaca gambar yang berada langsung di dalam masing-masing folder kelas. Format yang dibaca adalah JPG, JPEG, PNG, BMP, dan WEBP.

Untuk memeriksa ukuran crop:

```bash
python cek_ukuran_crop.py
```

Batas ukuran sisi terpendek secara default adalah 128 piksel. Batas dapat diubah, misalnya:

```bash
python cek_ukuran_crop.py --batas 96
```

Skrip menampilkan ringkasan ukuran per kelas dan perkiraan sumber berdasarkan bagian nama file sebelum garis bawah pertama. Daftar lengkap disimpan ke `ukuran_crop.csv`. Pemeriksaan ini hanya membaca ukuran gambar dan tidak mengubah file.

**Pola nama file untuk analisis per sumber/anime:** skrip eksperimen mengelompokkan sumber dari awalan nama file sebelum garis bawah pertama. Gunakan awalan secara konsisten, misalnya `makeine_001.png`, `makeine_002.png`, atau `animeB_001.png`. Pengelompokan ini bergantung pada pola nama file, bukan pembacaan metadata isi gambar.

## 5. Klasifikasi utama LBP + k-NN

Setelah dataset berisi gambar dari minimal dua kelas dan setiap kelas memiliki sedikitnya tiga gambar, jalankan:

```bash
python klasifikasi_ekspresi_lbp_knn.py
```

Konfigurasi utama yang digunakan:

- Citra dibaca sebagai grayscale dan diubah ukurannya menjadi 128 × 128 piksel.
- LBP menggunakan `P=8`, `R=1`, dan metode `default` dengan 256 bin.
- Histogram LBP dihitung pada grid 4 × 4. Setiap blok menghasilkan 256 nilai, sehingga totalnya **4.096 fitur per gambar**.
- k-NN menggunakan jarak chi-square.
- Nilai k dipilih dari bilangan ganjil 1 sampai 15 melalui cross-validation pada data latih.
- Evaluasi utama menggunakan pembagian data stratified sekitar 80% data latih dan 20% data uji.

Hasil evaluasi mencakup akurasi, balanced accuracy, macro-F1, classification report, serta daftar prediksi yang benar dan salah.

### Keluaran klasifikasi

- `hasil_klasifikasi/log_eksekusi.txt` — catatan proses pelatihan dan evaluasi.
- `hasil_klasifikasi/classification_report.txt` — ringkasan k terpilih, akurasi data uji, dan classification report.
- `hasil_klasifikasi/prediksi_data_uji.csv` — label asli dan prediksi untuk setiap gambar pada data uji.
- `hasil_klasifikasi/salah_prediksi.csv` — daftar gambar yang salah diklasifikasikan.
- `confusion_matrix.png` — confusion matrix untuk data uji.
- `model_knn.pkl` — model akhir yang dilatih ulang menggunakan seluruh gambar dataset setelah evaluasi selesai.

Skrip juga mencetak hasil 5-fold dan 10-fold cross-validation jika jumlah gambar per kelas mencukupi, serta uji leave-one-anime-out berdasarkan awalan nama file. Hasil tambahan tersebut perlu dibaca sesuai skema pengujiannya dan tidak menggantikan evaluasi utama pada data uji.

### Prediksi satu gambar

Setelah `model_knn.pkl` tersedia, prediksi satu gambar wajah yang sudah di-crop:

```bash
python klasifikasi_ekspresi_lbp_knn.py --prediksi "hasil_crop/gambar_wajah1.png"
```

Untuk menampilkan jendela confusion matrix setelah pelatihan, tambahkan:

```bash
python klasifikasi_ekspresi_lbp_knn.py --tampilkan
```

Nilai keyakinan yang dicetak pada prediksi berasal dari `predict_proba` k-NN. Nilai tersebut bukan jaminan bahwa probabilitas prediksi sudah terkalibrasi.

## 6. Ekspor fitur LBP ke CSV dan NPZ

Gunakan skrip ini apabila ingin melihat atau mengolah vektor fitur LBP secara terpisah dari proses training:

```bash
python ekspor_fitur_lbp.py
```

Secara default, skrip membaca `dataset/` dan menyimpan hasil ke `hasil_fitur_lbp/`. Lokasi input dan output dapat diubah:

```bash
python ekspor_fitur_lbp.py --dataset "D:/proyek/dataset" --output "D:/proyek/hasil_fitur_lbp"
```

Konfigurasi ekstraksinya mengikuti pipeline utama: grayscale 128 × 128, LBP `P=8` dan `R=1`, histogram grid 4 × 4, serta 4.096 fitur per gambar.

File yang dihasilkan:

- `lbp_fitur_4096.csv` — nama file, label, path relatif, dan 4.096 kolom fitur.
- `lbp_fitur_4096.npz` — matriks fitur, label, nama file, dan nama fitur dalam format NumPy terkompresi.
- `ringkasan_kelas.csv` — jumlah gambar yang ditemukan dan berhasil diproses per kelas.
- `gambar_gagal.csv` — daftar gambar yang gagal dibaca atau diproses.

Skrip ekspor membaca file gambar yang berada langsung di dalam folder kelas, bukan menelusuri subfolder bertingkat.

## 7. Eksperimen variasi LBP + k-NN

`eksperimen_lbp_knn.py` digunakan untuk menguji konfigurasi LBP dan k-NN, misalnya variasi ukuran gambar, radius, metode LBP, ukuran k, dan metrik jarak.

Jalankan konfigurasi default:

```bash
python eksperimen_lbp_knn.py
```

Konfigurasi default menguji ukuran citra 128, 256, dan 512; nilai k 1, 5, dan 11; radius 1; LBP `default`; jarak Euclidean; interpolasi area; serta stratified 5-fold cross-validation.

Contoh menguji beberapa jenis jarak dan LBP:

```bash
python eksperimen_lbp_knn.py --ukuran 128 256 --k 5 11 --radius 1 --lbp default uniform --jarak euclidean chi2
```

Contoh dengan radius mengikuti ukuran gambar, penyeimbangan sampel, dan evaluasi per sumber/anime:

```bash
python eksperimen_lbp_knn.py --ukuran 128 256 512 --k 5 11 --radius-skala --lbp default uniform --jarak euclidean chi2 --seimbang --ulang 10 --per-anime
```

Opsi penting:

- `--ukuran` — satu atau beberapa ukuran resize.
- `--k` — nilai k yang ingin diuji.
- `--radius` — satu atau beberapa radius LBP.
- `--radius-skala` — menyesuaikan radius terhadap ukuran gambar (misalnya 128 → 1, 256 → 2, 512 → 4).
- `--lbp` — `default` (256 bin) atau `uniform` (59 bin).
- `--jarak` — `euclidean` atau `chi2`.
- `--interpolasi` — `area` atau `linear`.
- `--pad` — menambahkan padding hingga gambar berbentuk persegi sebelum resize.
- `--seimbang` — menjalankan evaluasi tambahan dengan jumlah sampel yang sama per kelas.
- `--ulang` — jumlah pengulangan evaluasi seimbang; default 10.
- `--per-anime` — menjalankan leave-one-anime-out berdasarkan awalan nama file.
- `--lipat` — jumlah fold cross-validation; default 5.
- `--dataset` — lokasi folder dataset alternatif.

Hasil disimpan ke `hasil_eksperimen/hasil_eksperimen.csv` dan log proses ke `hasil_eksperimen/log_eksperimen.txt`. Eksperimen ini tetap menggunakan fitur LBP dan classifier k-NN; bukan eksperimen HOG atau SVM.

## 8. Catatan evaluasi dan batasan

- ZIP ini menyertakan struktur folder dataset, tetapi **tidak menyertakan gambar dataset**. Masukkan gambar berlabel sebelum menjalankan training atau eksperimen.
- Model `model_knn.pkl` dan `confusion_matrix.png` yang ada di ZIP merupakan artefak hasil pelatihan sebelumnya. Jalankan ulang training setelah dataset diperbarui agar model dan confusion matrix mencerminkan data yang sedang digunakan.
- Pembagian stratified acak 80:20 dan K-fold biasa dapat menempatkan frame yang sangat mirip atau berasal dari adegan yang sama ke bagian data berbeda. Kondisi ini berisiko menyebabkan kebocoran data dan membuat skor terlihat lebih baik daripada kemampuan generalisasi sebenarnya.
- Uji leave-one-anime-out dapat membantu memeriksa kemampuan model pada sumber yang tidak ikut dilatih, tetapi pengelompokannya bergantung pada awalan nama file sebelum `_`. Kelompok dengan jumlah gambar uji terlalu sedikit dapat dilewati oleh skrip.
- Periksa distribusi kelas, baseline kelas terbanyak, balanced accuracy, macro-F1, confusion matrix, dan daftar salah prediksi. Jangan menilai model hanya dari akurasi.
- Prediksi gambar di luar dataset merupakan demonstrasi penggunaan model. Untuk evaluasi independen, gunakan data uji terpisah yang tidak digunakan untuk melatih model.
- Hasil deteksi wajah perlu ditinjau manual. Kesepakatan antara Cascade dan YOLO bukan bukti bahwa deteksi tersebut benar.

Untuk backend YOLO, bobot model diambil dari repositori <https://huggingface.co/Fuyucchi/yolov8_animeface>. Panduan proyek mencatat lisensi AGPL-3.0 pada repositori tersebut. Periksa ketentuan lisensi sebelum mendistribusikan atau menggunakannya dalam produk komersial.
#   p r o y e k - e k s p r e s i - a n i m a s i 
 
 
