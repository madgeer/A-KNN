# 🧠 Praktikum Non-Linearity, ANN & KNN

Notebook praktikum ini mengeksplorasi konsep **non-linearitas dalam Machine Learning** melalui perbandingan model linear, Artificial Neural Network (ANN), dan K-Nearest Neighbors (KNN) pada studi kasus nyata klasifikasi kredit dan multiclass classification.

## 📋 Daftar Isi

- [Tujuan Praktikum](#-tujuan-praktikum)
- [Struktur Notebook](#-struktur-notebook)
- [Dataset](#-dataset)
- [Model yang Dieksperimen](#-model-yang-dieksperimen)
- [Hasil Eksperimen](#-hasil-eksperimen)
- [Requirements](#-requirements)
- [Output](#-output)

## 🎯 Tujuan Praktikum

- Memahami konsep non-linearitas dalam Machine Learning
- Mengidentifikasi keterbatasan model linear
- Menggunakan ANN dan KNN dalam masalah nyata
- Memahami peran fungsi aktivasi non-linear dalam ANN
- Membandingkan performa model linear vs ANN vs KNN
- Memvisualisasikan decision boundary yang terbentuk tiap model
- Mengeksplorasi pengaruh arsitektur jaringan dan hyperparameter pada performa model
- Menerapkan dan membandingkan ANN vs KNN pada multiclass classification


## 📁 Struktur Notebook

```
A-KNN.ipynb
│
├── 1. EKSPERIMEN BINARY CLASSIFICATION
│   ├── A. Persiapan Data
│   │   ├── Load dataset kredit
│   │   ├── Visualisasi data scatter plot
│   │   ├── Normalisasi fitur (MinMaxScaler)
│   │   └── Train-test split (80:20, stratified)
│   │
│   ├── B. Eksperimen Model Logistic Regression (LOGREG)
│   │   ├── Training & evaluasi train/test
│   │   └── Visualisasi decision boundary
│   │
│   ├── C. Eksperimen Model SGDClassifier
│   │   ├── Training & evaluasi train/test
│   │   └── Visualisasi decision boundary
│   │
│   └── D. Eksperimen Model ANN (MLPClassifier)
│       ├── Variasi fungsi aktivasi (identity, logistic, tanh, relu)
│       ├── Variasi arsitektur jaringan (kedalaman & lebar layer)
│       └── Visualisasi decision boundary per arsitektur
│
├── 2. REKAP EKSPERIMEN BINARY CLASSIFICATION
│   ├── Tabel perbandingan semua model
│   ├── Analisis model terbaik berdasarkan F1 Score
│   ├── Kelebihan & keterbatasan tiap model
│   └── Karakteristik decision boundary tiap model
│
└── 3. EKSPERIMEN MULTICLASS CLASSIFICATION (KNN)
    ├── Variasi n_neighbors (2 hingga 8)
    ├── Evaluasi performa tiap nilai k
    ├── Perbandingan KNN vs ANN untuk multiclass
    └── Analisis kekurangan KNN dibanding ANN
```

## 📊 Dataset

### `dataset/dataset_kredit.csv`

Dataset kredit untuk studi kasus klasifikasi risiko pinjaman.

| Fitur | Tipe | Deskripsi |
|-------|------|-----------|
| `rasio_hutang` | Numerik | Rasio utang terhadap pendapatan nasabah |
| `stabilitas` | Numerik | Stabilitas arus kas bulanan nasabah |
| `resiko` | Kategorikal (Label) | `0` = kredit lancar, `1` = berisiko macet |

**Preprocessing:**
- Normalisasi fitur input menggunakan `MinMaxScaler` (skala 0–1)
- Pembagian data: **80% training / 20% testing** dengan stratified split
- Random seed: `42` (untuk reproducibility)


## 🤖 Model yang Dieksperimen

### Binary Classification

| Model | Konfigurasi Utama |
|-------|-------------------|
| `LOGREG` | `LogisticRegression`, solver=liblinear, C=1 |
| `SGDClassifier` | loss=log_loss, lr=constant, eta0=0.01, alpha=0.01 |
| `ANN_identity_4` | hidden=(4,), activation=identity |
| `ANN_logistic_4` | hidden=(4,), activation=logistic |
| `ANN_tanh_4` | hidden=(4,), activation=tanh |
| `ANN_relu_4` | hidden=(4,), activation=relu |
| `ANN_tanh_8_4` | hidden=(8,4), activation=tanh |
| `ANN_relu_8_4` | hidden=(8,4), activation=relu |
| `ANN_tanh_16_8_4` | hidden=(16,8,4), activation=tanh |
| `ANN_relu_16_8_4` | hidden=(16,8,4), activation=relu |
| `ANN_relu_32_16_8_4` | hidden=(32,16,8,4), activation=relu |
| `ANN_relu_64_32_16_8_4` | hidden=(64,32,16,8,4), activation=relu |

### Multiclass Classification (KNN)

Variasi `n_neighbors` yang diuji: **2, 3, 4, 5, 6, 7, 8**


## 📈 Hasil Eksperimen

### 1. Binary Classification — Perbandingan F1 Score (Test Set)

| Model | Test F1 | Test Acc |
|-------|:-------:|:--------:|
| LOGREG | 0.7813 | 0.7667 |
| SGDClassifier | 0.7937 | 0.7833 |
| ANN_identity_4 | 0.8000 | 0.7833 |
| ANN_logistic_4 | 0.7813 | 0.7667 |
| ANN_tanh_4 | 0.8000 | 0.7833 |
| ANN_relu_4 | 0.8000 | 0.7833 |
| ANN_tanh_8_4 | 0.8000 | 0.7833 |
| ANN_relu_8_4 | 0.0000 ⚠️ | 0.5000 |
| ANN_tanh_16_8_4 | 0.8182 | 0.8000 |
| ANN_relu_16_8_4 | 0.9231 | 0.9167 |
| **ANN_relu_32_16_8_4** | **0.9524** 🏆 | **0.9500** |
| ANN_relu_64_32_16_8_4 | 0.9355 | 0.9333 |

> **🏆 Model ANN terbaik:** `ANN_relu_32_16_8_4` dengan arsitektur funnel (32→16→8→4) dan aktivasi ReLU. F1 Test = **0.9524**, Recall = **1.0000** (tidak ada false negative).

> **⚠️ Anomali:** `ANN_relu_8_4` gagal total (F1=0, Accuracy=0.5), kemungkinan akibat *dead ReLU* atau mode collapse — seluruh prediksi jatuh ke satu kelas.

### 2. Multiclass Classification — Variasi `n_neighbors` KNN

| `n_neighbors` | Accuracy | Precision | Recall | F1 Score |
|:---:|:---:|:---:|:---:|:---:|
| 2 | 0.92 | 0.9227 | 0.9201 | 0.9205 |
| 3 | 0.96 | 0.9632 | 0.9596 | 0.9594 |
| **4** | **0.97** | **0.9717** | **0.9697** | **0.9696** 🏆 |
| 5 | 0.96 | 0.9632 | 0.9596 | 0.9594 |
| 6 | 0.95 | 0.9518 | 0.9495 | 0.9494 |
| 7 | 0.95 | 0.9518 | 0.9495 | 0.9494 |
| 8 | 0.95 | 0.9518 | 0.9495 | 0.9494 |

> **🏆 KNN terbaik:** `n_neighbors = 4` dengan F1 Score = **0.9696**.


### 3. Perbandingan KNN vs ANN (Multiclass)

| Metrik | KNN (n=4) | ANN_relu_32_16_8_4 |
|--------|:---------:|:------------------:|
| Accuracy | **0.97** | 0.95 |
| Precision | **0.9717** | 0.9091 |
| Recall | 0.9697 | **1.0000** |
| **F1 Score** | **0.9696** | 0.9524 |

KNN (n=4) mengungguli ANN dalam F1 Score pada dataset ini, namun ANN memiliki Recall sempurna (1.0) dan keunggulan jangka panjang dalam skalabilitas.

## 📦 Requirements

```
numpy
pandas
matplotlib
scikit-learn
openpyxl       # untuk ekspor hasil ke Excel
jupyter
```

> **Python yang direkomendasikan:** 3.9 atau lebih baru

## 📤 Output

| File | Deskripsi |
|------|-----------|
| `hasil_eksperimen_ann2.xlsx` | Tabel rekap performa semua model ANN (train & test metrics) yang diekspor otomatis oleh notebook |

Plot decision boundary untuk setiap model ditampilkan inline di dalam notebook menggunakan `DecisionBoundaryDisplay` dari scikit-learn.


## 🔑 Poin Pembelajaran Utama

1. **Model linear** (LOGREG, SGD) memiliki decision boundary berupa hyperplane lurus — gagal menangkap pola non-linear kompleks (F1 ≈ 0.78).
2. **Kedalaman ANN** sangat berpengaruh: dari 1 layer (F1=0.80) ke 4 layer (F1=0.95) terjadi lompatan signifikan.
3. **Aktivasi ReLU** secara konsisten mengungguli tanh dan logistic pada arsitektur dalam karena menghindari *vanishing gradient*.
4. **KNN native multiclass** — tidak perlu modifikasi apapun, voting mayoritas langsung berlaku untuk N kelas.
5. **KNN vs ANN:** KNN unggul pada data kecil yang terpisah baik; ANN unggul dalam skalabilitas, data berdimensi tinggi, dan kecepatan inferensi.

---

*Praktikum: Non-Linearity & ANN | Topik: Klasifikasi Binary & Multiclass dengan ANN dan KNN*