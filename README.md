# 💎 Mineral Image Classifier

Aplikasi computer vision berbasis deep learning (Xception) untuk mengidentifikasi jenis mineral dari gambar. Dibangun dengan **Streamlit**, terdiri dari dua halaman: **EDA** (eksplorasi dataset) dan **Prediction** (prediksi mineral dari gambar upload/URL).

## 🪨 Kelas Mineral

Model ini dilatih untuk mengenali 7 jenis mineral berikut:

| Image | Class | Deskripsi |
|---|---|---|
| ![biotite](images/biotite.jpg) | **Biotite** | Mineral mika berwarna hitam hingga cokelat gelap, kaya akan zat besi dan magnesium. Umum ditemukan pada batuan beku (granit) dan batuan metamorf, dengan struktur lembaran yang mudah terkelupas. |
| ![bornite](images/bornite.jpg) | **Bornite** | Mineral sulfida tembaga-besi yang dikenal sebagai *"peacock ore"* karena permukaannya menampilkan warna-warni ungu, biru, dan hijau saat teroksidasi. Merupakan salah satu bijih tembaga penting. |
| ![chrysocolla](images/chrysocolla.jpg) | **Chrysocolla** | Mineral silikat tembaga terhidrasi dengan warna biru kehijauan khas. Terbentuk di zona oksidasi endapan bijih tembaga, sering menyerupai tampilan turquoise. |
| ![malachite](images/malachite.jpg) | **Malachite** | Mineral karbonat tembaga berwarna hijau cerah dengan pola bergaris/berlapis yang khas. Terbentuk di zona oksidasi endapan tembaga dan sering digunakan sebagai batu hias. |
| ![muscovite](images/muscovite.jpg) | **Muscovite** | Mineral mika berwarna putih keperakan hingga transparan, memiliki struktur lembaran tipis yang fleksibel. Umum ditemukan pada granit, sekis, dan batuan metamorf lainnya. |
| ![pyrite](images/pyrite.jpg) | **Pyrite** | Mineral sulfida besi berwarna kuning keemasan dengan kilau logam kuat, dikenal sebagai *"fool's gold"* karena kemiripannya dengan emas asli. |
| ![quartz](images/quartz.jpg) | **Quartz** | Mineral silikon dioksida (SiO₂), salah satu mineral paling melimpah di kerak bumi. Hadir dalam berbagai warna dan bentuk kristal heksagonal yang khas. |

> 📌 **Catatan:** Ganti path pada kolom *Image* di atas (`images/biotite.jpg`, dst.) dengan gambar mineral milik Anda sendiri. Buat folder `images/` di root project lalu simpan file gambar dengan nama sesuai kelasnya.

## 📁 Struktur Project

```
Mineral_Image_Classifier/
├── README.md
├── images/                  
└── src/
    ├── streamlit_app.py      # Streamlit UI
    ├── eda.py                # Halaman Exploratory Data Analysis
    ├── prediction.py         # Halaman prediksi mineral
    ├── mineral_dataset.csv   # Metadata dataset (filepath & label)
    └── requirements.txt      # Daftar dependency
```

## 🚀 Cara Menjalankan (dengan venv)

### 1. Clone repository

```bash
git clone https://github.com/Derida21/Mineral-Image-Classifier.git
cd Mineral_Image_Classifier
```

### 2. Buat virtual environment

```bash
python -m venv .venv
```

### 3. Aktifkan virtual environment

**Windows (cmd/PowerShell):**
```bash
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### 4. Install dependency

```bash
pip install -r src/requirements.txt
```

### 5. Jalankan aplikasi Streamlit

```bash
streamlit run src/streamlit_app.py
```

Aplikasi akan terbuka otomatis di browser pada `http://localhost:8501`.

> ⚠️ Saat pertama kali menjalankan halaman **Prediction**, aplikasi akan otomatis mengunduh model (`model_xception.h5`) dari Google Drive menggunakan `gdown`. Pastikan koneksi internet tersedia.

### 6. Nonaktifkan venv (jika sudah selesai)

```bash
deactivate
```

## 🛠️ Tech Stack

- **Streamlit** — antarmuka web aplikasi
- **TensorFlow / tf-keras** — model deep learning (Xception)
- **Pandas & Matplotlib** — eksplorasi dan visualisasi data
- **Pillow, gdown, requests** — pemrosesan gambar & pengunduhan model

## 📚 Sumber Dataset

Dataset: [Minerals Identification Dataset](https://www.kaggle.com/datasets/asiedubrempong/minerals-identification-dataset) (Kaggle)