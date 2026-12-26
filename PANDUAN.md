# CornVision - Aplikasi Penyortiran Benih Jagung Berbasis Citra

## A. Menjalankan aplikasi
Butuh Python 3.10-3.12 (disarankan 3.11, dari python.org). Internet hanya diperlukan saat pemasangan pertama.

- macOS: buka Terminal, ketik `bash ` lalu seret `mulai_mac.command` ke Terminal, tekan Enter.
  Alamat: http://127.0.0.1:5001
- Windows: klik dua kali `mulai_windows.bat`. Alamat: http://127.0.0.1:5000

Akses dari HP di Wi-Fi yang sama (hanya di jaringan pribadi, tanpa kata sandi):
`CORNVISION_HOST=0.0.0.0 CORNVISION_PORT=5001 .venv/bin/python app.py`, lalu buka `http://IP-LAPTOP:5001`.
Di HP gunakan tombol pilih foto (kamera langsung hanya aktif di localhost).

## B. Melatih model (wajib, sekali)
1. Buka https://colab.research.google.com, unggah `latih_cornvision.ipynb`, aktifkan GPU.
2. Simpan zip dataset di Google Drive, lalu Runtime > Run all. Hasil ada di Drive folder `cornvision_penelitian`.
3. Pasang `hasil_model.zip` di menu Model.

## C. Alur penelitian
1. Hasil data uji pelatihan: menu Pengujian bagian 1.
2. Uji foto berlabel: ekstrak `foto_uji.zip`, unggah per kelas di menu Pengujian.
3. Uji lapangan (paling penting): foto benih petani, sortir, isi label asli semua biji oleh ahli.
   Foto latar dan kamera sendiri bisa berbeda dari dataset, sehingga akurasi bisa turun.
   Jika turun, tambahkan foto benih sendiri (satu biji, sudah dilabeli) ke dataset lalu latih ulang.
4. Uji daya tumbuh: bandingkan tanpa sortir, lolos, dan ditolak.

## Data
Tersimpan di folder `data/` (basis data dan foto). Salin folder itu untuk cadangan.
