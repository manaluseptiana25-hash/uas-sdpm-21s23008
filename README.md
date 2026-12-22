# uas-sdpm-21s23008

•	Penyusun: Septiana Manalu (NIM: 21S23008)
•	Program Studi: S-1 Manajemen Rekayasa, Fakultas Teknologi Industri, Institut Teknologi Del
•	Tahun Akademik: 2026/2027
•	Jalur Proyek: Digital/Jasa (Prediksi Risiko Churn Pelanggan Layanan Digital)

## Ringkasan Proyek
Proyek individual ini menerapkan sains data, machine learning, Artificial Neural Network (ANN), dan deep learning untuk menganalisis risiko churn pelanggan layanan digital serta mendukung keputusan retensi berbasis bukti. Seluruh alur kerja dirancang agar dapat ditelusuri mulai dari pencegahan data leakage, pembuktian matematis manual, perbandingan model, sepuluh eksperimen dinamis, hingga perumusan tiga keputusan bisnis, analisis tren teknologi, dan mitigasi keamanan siber defensif.

## Sumber Data dan Etika
•	Jenis Data: Data sintetis berlabel untuk simulasi dan pengujian awal (1.500 baris, 5 fitur masukan: tenure, monthly_charge, support_tickets, usage_hours, contract_monthly, serta target biner churn); bukan observasi lapangan nyata.
•	Tanggal Akses / Pembuatan: Desember 2026.
•	Keterbatasan: Karena masih menggunakan data sintetis berlabel untuk pengujian alur kerja, hasil eksperimen tidak diklaim sebagai performa aktual pada dataset publik eksternal maupun dampak finansial nyata.
•	Keamanan & Privasi: Repositori ini tidak memuat data pribadi teridentifikasi, kredensial, token, kata sandi, API key, atau dataset berlisensi terbatas.

## Struktur Repositori
•	`uas_sdpm_notebook.ipynb`: Notebook utama berisi persiapan data, perhitungan manual, pemodelan, dan eksperimen.
•	`uas_sdpm_pipeline.py`: Skrip inti Python untuk split anti-leakage, komponen neuron manual NumPy, pelatihan model, dan evaluasi threshold.
•	`Dashboard_dan_Log_Eksperimen_UAS_SDPM.xlsx`: Workbook rekap metrik model, log eksperimen E1–E10, keputusan bisnis, dan threat model.
•	`Laporan_UAS_SDPM_21S23008-v2.docx`: Laporan proyek terstruktur.
•	`Naskah_dan_Tahapan_Video_40_50_Menit-v2.docx`: Rundown dan naskah demonstrasi video 40–50 menit.

## Cara Menjalankan
1.	Unggah `uas_sdpm_notebook.ipynb` ke Google Colab atau buka langsung di lingkungan Python 3.10+.
2.	Pasang dependensi utama: `numpy`, `pandas`, `scikit-learn`, serta framework deep learning yang digunakan pada sesi demonstrasi.
3.	Jalankan sel secara berurutan dari atas ke bawah; untuk eksekusi skrip langsung, jalankan `python uas_sdpm_pipeline.py`.

## Ringkasan Eksperimen dan Portofolio Model
•	Portofolio Model: Baseline (Logistic Regression), ANN/MLP standar, serta konfigurasi deep learning dengan regularisasi (L2 / early stopping / pembanding arsitektur).
•	Komponen Manual: Perhitungan weighted sum, aktivasi sigmoid, binary cross-entropy loss, dan pembaruan bobot gradient descent menggunakan NumPy.
•	Eksperimen Dinamis (E1–E10): Mencakup penanganan outlier/data, scaling fitur, seleksi fitur, parameter baseline, komponen neuron manual, kapasitas hidden layer, fungsi aktivasi, learning rate/optimizer, regularisasi, dan threshold klasifikasi.

## Keputusan Bisnis, Tren, dan Keamanan Defensif
•	Keputusan Bisnis: Prioritas kampanye retensi, verifikasi manual keluhan (human-in-the-loop), dan alokasi kapasitas layanan mingguan berdasarkan ambang risiko serta evaluasi FP/FN.
•	Tren & Keamanan: Meninjau delapan tren AI dengan pendalaman pada Explainable/Responsible AI, MLOps, dan Generative AI, disertai threat model defensif (data poisoning, adversarial attacks, model theft, model inversion, prompt injection, API abuse, dan supply-chain vulnerabilities).

## Pengungkapan Penggunaan AI
Generative AI hanya digunakan untuk brainstorming, penyusunan kerangka, dan pemeriksaan bahasa. Seluruh eksekusi kode inti, pengujian eksperimen, evaluasi metrik, dan interpretasi hasil diverifikasi secara mandiri oleh mahasiswa.


