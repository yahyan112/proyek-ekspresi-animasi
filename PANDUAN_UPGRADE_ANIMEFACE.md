# Panduan Upgrade Detektor Anime Face

Paket proyek menyertakan dua pilihan deteksi dan dua alur kerja:

- **`deteksi_wajah_dari_screenshot.py`** memproses sekumpulan gambar dari `screenshot_mentah/`, lalu menyimpan crop, preview, dan laporan CSV. Backend `auto` menjalankan Cascade dan YOLO pada semua gambar serta membuat laporan perbandingan deteksi.
- **`animeface_detector_upgrade.py`** memproses satu gambar, lalu menyimpan gambar dengan kotak deteksi. Backend YOLO untuk skrip satu gambar memerlukan path bobot lokal lewat `--model`.
- **Cascade XML** ringan dan bisa dipakai offline. Skrip batch mencoba grayscale, histogram equalization, dan CLAHE lalu menggabungkan kotak beririsan. XML tidak dilatih ulang, dan preprocessing tambahan tidak menjamin hasil lebih akurat untuk semua gambar.
- **YOLOv8 anime-face** adalah pilihan model deteksi yang lebih modern, tetapi memerlukan dependensi dan bobot terpisah. Skrip batch mengunduh bobot otomatis jika belum ada di cache; skrip satu gambar menggunakan `--model` lokal.

## Perintah yang sering dipakai

```bash
# Cascade untuk batch gambar
python deteksi_wajah_dari_screenshot.py --mode balanced

# YOLO untuk batch, cocok untuk dicoba di CPU
python -m pip install -r requirements-yolo.txt
python deteksi_wajah_dari_screenshot.py --backend yolo --imgsz 640 --device cpu

# Auto: kedua detektor memeriksa semua gambar
python deteksi_wajah_dari_screenshot.py --backend auto --imgsz 640 --device cpu
# Opsional: gunakan bobot YOLO lokal
python deteksi_wajah_dari_screenshot.py --backend auto --imgsz 640 --device cpu --yolo-model "models/yolov8x6_animeface.pt"

# Cascade untuk satu gambar
python animeface_detector_upgrade.py "screenshot_mentah/gambar.png"

# YOLO untuk satu gambar (gunakan path bobot lokal)
python animeface_detector_upgrade.py "screenshot_mentah/gambar.png" --backend yolo --model "models/yolov8x6_animeface.pt"
```

Repositori model upstream: <https://huggingface.co/Fuyucchi/yolov8_animeface>. Ia melaporkan precision 0.957, recall 0.924, dan mAP@0.5 0.955 pada dataset uji proyek asal. Itu bukan hasil pengujian pada screenshot proyek ini. Bobot sekitar 195 MB tidak disertakan dalam ZIP. Repositori menyatakan lisensi AGPL-3.0; periksa syaratnya sebelum redistribusi atau penggunaan komersial.

## Cara kerja dan batasan mode Auto

Mode Auto bukan sekadar fallback untuk gambar kosong: Cascade dan YOLO sama-sama dijalankan untuk setiap gambar. Saat YOLO menghasilkan kotak, kotak YOLO menjadi crop utama; bila YOLO kosong tetapi Cascade punya kandidat, kandidat Cascade disimpan sebagai fallback sementara dan harus ditinjau manual. Hasil kesesuaian kotak di `hasil_crop/laporan_auto_verifikasi.csv` menggunakan IoU, tetapi kesepakatan dua detektor tidak membuktikan deteksi benar. Periksa hasil yang berbeda, fallback, atau error secara manual. Mode ini memerlukan paket `requirements-yolo.txt` dan bobot YOLO (diunduh otomatis atau ditentukan dengan `--yolo-model`).
