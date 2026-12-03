# Analisis Sensitivitas dan Kesalahan Klasifikasi Tanda Retinopati Diabetik Menggunakan k-Nearest Neighbors dan Decision Tree

**Mini Project Machine Learning Bioinformatika, Kelompok 7**

Laporan akhir menggunakan judul ringkas: *Perbandingan k-Nearest Neighbors dan Decision Tree untuk Klasifikasi Tanda Retinopati Diabetik Berdasarkan Fitur Citra Retina*.

**Dokumen proyek:** [Laporan akhir (PDF)](dokumentasi/laporan_akhir/Laporan_Kelompok_7_Retinopati_Diabetik.pdf) dan [notebook perbandingan Rakan](notebooks/perbandingan/Perbandingan_Model_Kelompok_7.ipynb).

Proyek ini membandingkan k-Nearest Neighbors (k-NN) dan Decision Tree untuk mengklasifikasikan tanda retinopati diabetik berdasarkan fitur numerik hasil ekstraksi citra fundus retina. Fokus evaluasi diberikan pada sensitivity/recall kelas positif dan false negative (FN), selain accuracy, precision, F1-score, dan ROC-AUC.

> **Batasan:** Proyek ini merupakan eksperimen akademik pada dataset tabular, bukan alat diagnosis atau skrining klinis. Data yang digunakan adalah fitur hasil ekstraksi citra retina, bukan foto fundus mentah.

Repository ini dikelola dan disusun oleh Fajar Dhuha Zafran sebagai tempat terpusat untuk menghimpun pekerjaan kolaboratif Kelompok 7. Eksperimen dan materi berasal dari kontribusi anggota sesuai pembagian tugas.

## Ringkasan hasil

Pada hasil asli anggota, Decision Tree dengan 17 fitur memperoleh recall tertinggi (0,6393), F1-score 0,6812, dan 44 FN. Namun, prosedur tuning awal kedua algoritma berbeda. Setelah prosedur disamakan dengan Stratified 10-fold CV dan kriteria pemilihan F1, hasil kedua model menjadi lebih berdekatan. Karena eksperimen penyamaan prosedur dilakukan setelah hasil data uji diketahui, hasil tersebut diperlakukan sebagai analisis eksploratif, bukan estimasi final yang bebas bias.

### Hasil asli anggota pada data uji

Semua konfigurasi dievaluasi pada test set yang sama, berisi 230 observasi dengan 122 sampel positif.

| Model | Fitur | Accuracy | Precision | Recall | Specificity | F1-score | ROC-AUC | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| k-NN | 19 | 0,6304 | 0,6832 | 0,5656 | 0,7037 | 0,6188 | 0,7050 | 32 | 53 |
| Decision Tree | 19 | 0,6261 | 0,6607 | 0,6066 | 0,6481 | 0,6325 | 0,6785 | 38 | 48 |
| k-NN | 17 | 0,5826 | 0,6354 | 0,5000 | 0,6759 | 0,5596 | 0,6781 | 35 | 61 |
| Decision Tree | 17 | 0,6826 | 0,7290 | 0,6393 | 0,7315 | 0,6812 | 0,7329 | 29 | 44 |

Pada 19 fitur, Decision Tree memiliki recall dan F1 lebih tinggi, sedangkan k-NN memiliki accuracy, precision, dan ROC-AUC lebih tinggi. Pada 17 fitur, Decision Tree memperoleh nilai lebih tinggi pada seluruh metrik di tabel. Hasil ini merupakan perbandingan deskriptif dari prosedur tuning masing-masing anggota, bukan bukti bahwa Decision Tree selalu lebih baik.

### Perbandingan setelah prosedur tuning disamakan

Kedua algoritma diulang menggunakan Stratified 10-fold CV dengan kriteria F1. Scaler k-NN di-fit ulang di dalam setiap fold. Hasil ini bersifat eksploratif karena prosedur penyamaan dilakukan setelah hasil test set sebelumnya diketahui.

| Model | Fitur | Accuracy | Precision | Recall | Specificity | F1-score | ROC-AUC | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| k-NN | 19 | 0,6174 | 0,6700 | 0,5492 | 0,6944 | 0,6036 | 0,7031 | 33 | 55 |
| Decision Tree | 19 | 0,6261 | 0,6837 | 0,5492 | 0,7130 | 0,6091 | 0,6850 | 31 | 55 |
| k-NN | 17 | 0,5826 | 0,6354 | 0,5000 | 0,6759 | 0,5596 | 0,6781 | 35 | 61 |
| Decision Tree | 17 | 0,6261 | 0,6915 | 0,5328 | 0,7315 | 0,6019 | 0,6862 | 29 | 57 |

Pada 19 fitur, recall kedua model sama (0,5492). Pada 17 fitur, selisih recall juga lebih kecil dibanding hasil asli. Dengan prosedur yang disamakan, tidak terlihat keunggulan besar dan konsisten dari salah satu algoritma.

### Perbandingan dengan kriteria recall

Notebook perbandingan Rakan juga menjalankan pencarian dengan kriteria recall sebagai analisis pembanding. Hasilnya tidak menggantikan analisis utama berkriteria F1.

| Model | Fitur | Accuracy | Precision | Recall | Specificity | F1-score | ROC-AUC | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| k-NN | 19 | 0,5565 | 0,5962 | 0,5082 | 0,6111 | 0,5487 | 0,5597 | 42 | 60 |
| Decision Tree | 19 | 0,6217 | 0,6842 | 0,5328 | 0,7222 | 0,5991 | 0,6842 | 30 | 57 |
| k-NN | 17 | 0,5957 | 0,6408 | 0,5410 | 0,6574 | 0,5867 | 0,6368 | 37 | 56 |
| Decision Tree | 17 | 0,6217 | 0,6923 | 0,5164 | 0,7407 | 0,5915 | 0,6847 | 28 | 59 |

Pada kriteria recall, k-NN memilih k=1 untuk 19 fitur dan k=3 untuk 17 fitur. Arah perbedaan recall tidak konsisten pada kedua skenario fitur. Ini memperkuat alasan untuk tidak menarik kesimpulan bahwa satu algoritma selalu lebih unggul.

### Ketidakpastian hasil

Bootstrap 5.000 ulangan menunjukkan bahwa interval 95% selisih recall dan F1 pada hasil asli 17 fitur berada di atas nol. Namun, temuan ini perlu dibaca hati-hati karena pemilihan konfigurasi dilakukan setelah hasil test set diketahui dan tidak ada koreksi untuk pengujian berganda. Pada prosedur F1 yang disamakan, interval 95% selisih recall, F1, dan ROC-AUC mencakup nol.

Uji McNemar pada laporan menguji perbedaan pola prediksi benar/salah yang berpasangan pada observasi yang sama. **P-value McNemar bukan pengujian langsung atas selisih recall, F1-score, atau ROC-AUC.** Nilai p yang sama pada beberapa metrik dalam tabel berasal dari satu perbandingan pasangan prediksi, bukan pengujian terpisah untuk setiap metrik.

## Dataset

Dataset **Diabetic Retinopathy Debrecen** diperoleh dari [UCI Machine Learning Repository, ID 329](https://archive.ics.uci.edu/dataset/329/diabetic+retinopathy+debrecen), DOI [10.24432/C5XP4P](https://doi.org/10.24432/C5XP4P).

- Data awal: 1.151 observasi, 19 fitur prediktor, dan satu target biner.
- Kelas 0: tidak ada tanda retinopati diabetik.
- Kelas 1: ada tanda retinopati diabetik.
- Tidak ditemukan missing values; terdapat lima baris duplikat identik.
- Setelah lima duplikat dihapus, tersisa 1.146 observasi.

Fitur mencakup kualitas citra, pre-screening, microaneurysms, exudates, jarak makula ke diskus optik, diameter diskus optik, dan klasifikasi AM/FM.

## EDA dan preprocessing

Pembagian data dilakukan secara stratified 80:20 dengan `random_state=42`: 916 data latih (432 negatif, 484 positif) dan 230 data uji (108 negatif, 122 positif). StandardScaler untuk k-NN di-fit hanya pada data latih. Decision Tree menggunakan fitur pada skala aslinya.

Dua skenario fitur dievaluasi:
- **19 fitur:** seluruh fitur prediktor.
- **17 fitur:** tanpa `quality` dan `pre_screening`.

Temuan EDA terpilih:
- Median `ma3` kelas positif adalah 39, dibanding 24 pada kelas negatif.
- Median `exudate4` hampir sama: sekitar 4,37 pada kelas positif dan 4,58 pada kelas negatif.
- `ma1` dan `ma2` berkorelasi tinggi (r sekitar 0,996).
- `exudate3` dan `exudate4` identik pada data yang dianalisis.

Temuan tersebut bersifat deskriptif dan tidak menunjukkan hubungan sebab-akibat.

## Eksperimen k-NN

Notebook k-NN menggunakan Euclidean distance, uniform weights, kandidat k ganjil 1 sampai 35, dan Stratified 10-fold CV pada data latih. Pada notebook asli Elvin, pemilihan k menggunakan F1 tertinggi. Hasilnya k=21 untuk 19 fitur dan k=17 untuk 17 fitur.

| Metrik | 19 fitur | 17 fitur |
|---|---:|---:|
| Accuracy | 63,04% | 58,26% |
| Precision | 68,32% | 63,54% |
| Recall / sensitivity | 56,56% | 50,00% |
| F1-score | 61,88% | 55,96% |
| ROC-AUC | 0,7050 | 0,6781 |
| TP | 69 | 61 |
| TN | 76 | 73 |
| FP | 32 | 35 |
| FN | 53 | 61 |

Pada skenario 19 fitur, 53 dari 122 sampel positif tidak terdeteksi. Pada skenario 17 fitur, terdapat 61 FN. Notebook asli memuat output eksekusi tersimpan dan artefak evaluasi yang cocok; notebook belum dijalankan ulang secara independen saat integrasi repository.

## Eksperimen Decision Tree

Decision Tree menggunakan fitur tanpa scaling. Tuning awal memakai GridSearchCV dengan Stratified 5-fold CV dan refit berdasarkan recall. Parameter yang dicari mencakup `max_depth`, `min_samples_leaf`, `min_samples_split`, dan `ccp_alpha`.

| Fitur | Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | FN |
|---|---|---:|---:|---:|---:|---:|---:|
| 19 | Baseline | 0,6000 | 0,6316 | 0,5902 | 0,6102 | 0,6006 | 50 |
| 19 | Tuned | 0,6261 | 0,6607 | 0,6066 | 0,6325 | 0,6785 | 48 |
| 17 | Baseline | 0,6435 | 0,6786 | 0,6230 | 0,6496 | 0,6448 | 46 |
| 17 | Tuned | 0,6826 | 0,7290 | 0,6393 | 0,6812 | 0,7329 | 44 |

Pada model tuned, konfigurasi 17 fitur mencatat recall 0,6393 dan 44 FN. Fitur `ma1` memiliki Gini importance terbesar pada kedua konfigurasi. Feature importance menunjukkan kontribusi dalam model, bukan hubungan sebab-akibat.

## Fitur pemeriksaan awal

Dampak penghapusan `quality` dan `pre_screening` tidak konsisten. Pada hasil asli, penghapusan keduanya menurunkan recall k-NN (0,5656 menjadi 0,5000), tetapi menaikkan recall Decision Tree (0,6066 menjadi 0,6393). Pada prosedur F1 yang disamakan, recall kedua model justru menurun ketika kedua fitur dihapus. Karena itu, tidak dapat disimpulkan bahwa kedua fitur tersebut selalu membantu atau selalu merugikan klasifikasi.

## Kesimpulan

- Kedua algoritma masih melewatkan banyak sampel positif. Pada hasil asli, recall berada pada rentang 0,5000 sampai 0,6393.
- Decision Tree 17 fitur memperoleh hasil terbaik pada tabel hasil asli, tetapi keunggulannya perlu ditafsirkan hati-hati karena prosedur tuning awal berbeda dan pemilihan konfigurasi dilakukan setelah hasil test set diketahui.
- Setelah prosedur tuning disamakan, hasil k-NN dan Decision Tree lebih berdekatan. Belum ada dasar kuat untuk menyatakan satu algoritma unggul secara umum.
- `ma1` merupakan fitur paling dominan pada Decision Tree. Dampak `quality` dan `pre_screening` tidak konsisten.
- Model belum layak digunakan untuk skrining atau diagnosis klinis.

## Keterbatasan dan saran

- Evaluasi menggunakan satu pembagian data uji berisi 230 observasi.
- Pada eksperimen k-NN asli, scaler di-fit pada seluruh data latih sebelum cross-validation; pipeline dengan scaling di dalam setiap fold digunakan pada analisis penyamaan prosedur.
- Sejumlah fitur memiliki korelasi tinggi.
- Belum ada validasi eksternal atau validasi klinis.
- Pekerjaan lanjutan dapat mempertimbangkan repeated/nested cross-validation, seleksi fitur atau PCA, penyesuaian threshold berdasarkan data latih, dan model ensemble. Saran ini merupakan pengembangan, bukan bagian dari hasil yang sudah diuji pada proyek ini.

## Struktur repository

```text
README.md
requirements.txt
data/
  README.md
notebooks/
  eda/
  preprocessing/
  knn/
  decision_tree/
hasil/
  eda/
  preprocessing/
  knn/
  decision_tree/
```

- `notebooks/` berisi notebook analisis anggota.
- `hasil/` berisi CSV, TXT, PDF, PNG, scaler, dan model hasil eksperimen.
- Dataset mentah tidak disertakan; cara memperolehnya dijelaskan di [data/README.md](data/README.md).
- Proposal asli tidak disertakan karena memuat NIM anggota.

## Menjalankan proyek

```bash
git clone https://github.com/FDZ3006/mini-projek-ml-bioinformatika-kelompok-7.git
cd mini-projek-ml-bioinformatika-kelompok-7
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook
```

Buka Jupyter dari direktori utama repository agar notebook dapat menemukan artefak pada folder `hasil/`. Beberapa notebook sebelumnya dirancang untuk Google Colab dan mungkin memerlukan penyesuaian path atau mekanisme pemuatan file saat dijalankan secara lokal.

## Anggota dan pembagian tugas

| Anggota | NIM | Tanggung jawab |
|---|---|---|
| Fajar Dhuha Zafran | G0401241009 | EDA dan analisis biologis |
| Isnaini Tiana Hayu | G0401241021 | Dataset dan preprocessing |
| Elvin Ramadhani | G0401241052 | k-NN |
| Abid Ra'fad Aziz | G0401241029 | Decision Tree |
| Rakan Fawwaz Irawadi | G0401241032 | Perbandingan model dan dokumentasi |

## Referensi

- Antal, B. dan Hajdu, A. (2014). *An ensemble-based system for automatic screening of diabetic retinopathy*. Knowledge-Based Systems, 60, 20-27. [https://doi.org/10.1016/j.knosys.2013.12.023](https://doi.org/10.1016/j.knosys.2013.12.023)
- UCI Machine Learning Repository. *Diabetic Retinopathy Debrecen*, dataset 329. [https://doi.org/10.24432/C5XP4P](https://doi.org/10.24432/C5XP4P)

## Status

EDA, preprocessing, eksperimen k-NN, Decision Tree, dan perbandingan model telah dihimpun dalam repository. Notebook perbandingan Rakan mereproduksi hasil asli anggota, menjalankan analisis prosedur setara dengan kriteria F1 dan recall, serta menyajikan bootstrap dan McNemar. Laporan akhir kelompok menjadi dokumen utama untuk rincian metode, tabel, visualisasi, dan pembahasan.
