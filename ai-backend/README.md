---
title: Ardi Studio Pro AI - Formal Photo
emoji: 📸
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.23.0
app_file: app.py
pinned: false
---

# Ardi's Studio Pro AI — generative prototype

Backend eksperimen untuk mengubah foto menjadi foto formal menggunakan model open-weight InstructPix2Pix.

## Batasan penting
- Ini prototipe, bukan jaminan hasil pas foto sempurna.
- Model generatif dapat mengubah detail wajah, tangan, rambut, atau pakaian. Selalu bandingkan dengan foto asli.
- Model ini tidak menjamin pose badan benar-benar tegap; prompt pose adalah instruksi generatif, bukan rigging tubuh presisi.
- ZeroGPU gratis memiliki kuota dan antrean terbatas. Pemakaian di luar kuota bisa memerlukan pembayaran; jangan aktifkan kredit berbayar jika ingin tetap gratis.
- Foto yang diunggah dikirim ke runtime Space untuk diproses. Jangan mengunggah foto sensitif. Kode tidak sengaja menyimpan foto ke disk permanen.

## Deploy di Hugging Face Spaces
1. Buka https://huggingface.co/new-space
2. Buat Space baru dengan SDK **Gradio** dan pilih hardware **ZeroGPU** jika tersedia di akun.
3. Salin isi folder `ai-backend` dari repo GitHub ini ke root Space baru (`app.py`, `requirements.txt`, dan `README.md`).
4. Tunggu Space selesai membangun dan mengunduh model.
5. Uji dengan foto non-sensitif. Kuota ZeroGPU gratis terbatas.

## Lisensi
Periksa lisensi model `timbrooks/instruct-pix2pix` dan dependensi sebelum penggunaan komersial. Jangan anggap semua model open-weight bebas untuk semua tujuan.
