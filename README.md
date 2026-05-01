# IndiHome Sentiment Analysis (Twitter)

## Tentang Proyek

Proyek ini menganalisis opini pelanggan terhadap layanan **IndiHome** berdasarkan data Twitter untuk memahami **kepuasan dan keluhan pengguna secara real-time**.

Dengan memanfaatkan machine learning dan deep learning, proyek ini membantu menjawab:

> *Apa yang sebenarnya dirasakan pelanggan terhadap layanan IndiHome?*

---

## 🎯 Tujuan Utama

* Mengidentifikasi sentimen pelanggan (**positif vs negatif**)
* Menemukan faktor utama kepuasan dan ketidakpuasan
* Membandingkan performa beberapa model machine learning
* Memberikan insight berbasis data untuk peningkatan layanan

---

## Pendekatan yang Digunakan

Saya menggunakan kombinasi model:

* **Machine Learning**

  * Naïve Bayes
  * Support Vector Machine (SVM)

* **Deep Learning**

  * IndoBERT (model transformer khusus Bahasa Indonesia)

* **Improvement Techniques**

  * SMOTE (untuk data imbalance)
  * Class weighting

---

## 📊 Hasil Utama

| Model               | Akurasi |
| ------------------- | ------- |
| Naïve Bayes         | 89%     |
| Naïve Bayes + SMOTE | 92%     |
| SVM                 | 94%     |
| SVM Balanced        | 95%     |
| IndoBERT            | 96%     |

🏆 **Best Model: IndoBERT (96% accuracy)**

Insight penting:

* Model berbasis transformer jauh lebih memahami konteks bahasa Indonesia
* Teknik balancing sangat membantu model sederhana seperti Naïve Bayes
* SVM menjadi middle ground yang cukup kuat dan stabil

---

## 💡 Insight Bisnis

### Apa yang disukai pelanggan?

* Internet **cepat** dan **lancar**
* Respons layanan yang baik
* Promo dan paket menarik

Contoh opini:

> “Suka deh IndiHome cepat gini”
> “Terima kasih IndiHome, responsnya cepat”

---

### Apa yang dikeluhkan?

* Internet **lambat**
* Koneksi sering **putus / error**
* Masalah **tagihan**

Contoh opini:

> “IndiHome lambat banget”
> “WiFi tiba-tiba mati, bikin kesal”

---

## Dampak & Value

Proyek ini menunjukkan bagaimana data Twitter bisa digunakan untuk:

* Mengidentifikasi pain points pelanggan
* Meningkatkan kualitas layanan berbasis feedback nyata
* Mengembangkan pipeline analisis sentimen yang dapat digunakan untuk monitoring opini pelanggan

---

## ⚙️ Cara Menjalankan Project

```bash
pip install -r requirements_base.txt
pip install -r requirements_torch.txt
python main.py
```

---

## 🗂️ Struktur Project (Singkat)

* `data/` → dataset
* `src/` → pipeline & modeling
* `outputs/` → hasil model & visualisasi
* `main.py` → entry point

---

## Kesimpulan

Penelitian  ini  membandingkan  performa  tiga  model  dalam  analisis  sentimen  Twitter  terkait  layanan IndiHome,  yaitu Naïve  Bayes,  Support  Vector  Machine  (SVM),  dan  IndoBERT.  Hasil  menunjukkan bahwa  IndoBERT  memberikan  performa  terbaik  dengan  akurasi  0,96  dan  F1-score  makro  0,95, menegaskan keunggulan model berbasis transformer dalam memahami konteks bahasa Indonesia.

SVM menunjukkan  kinerja  lebih  baik  daripada  Naïve  Bayes,  terutama  dengan  penerapan pembobotan  kelas yang meningkatkan akurasi hingga 0,95. Sementara itu, Naïve Bayes memperoleh peningkatan signifikan setelah penerapan SMOTE, dari akurasi 0,89 menjadi 0,92 dan F1-score makro dari 0,84 menjadi 0,90.

Temuan ini menunjukkan bahwa strategi penanganan data tidak seimbang lebih berdampak pada model tradisional,  sedangkan  IndoBERT  relatif  stabil  bahkan  tanpa  penanganan  tambahan.

Kontribusi utama penelitian ini adalah memberikan  bukti  empiris  bahwa  IndoBERT  lebih  unggul  dalam  klasifikasi  sentimen  berbahasa Indonesia dibandingkan model tradisional, sekaligus menunjukkan relevansi teknik penyeimbangan data untuk meningkatkan kinerja algoritma sederhana seperti Naïve Bayes.

Namun, penelitian ini memiliki keterbatasan, antara lain data hanya bersumber dari Twitter dan fokus pada dua kelas sentimen (positif dan negatif). Penelitian selanjutnya dapat memperluas analisis ke platform lain, menambahkan sentimen netral, serta mengeksplorasi model transformer lain seperti IndoRoBERTa atau IndoGPT.

---

## Next Improvement

* Tambah kelas **netral**
* Gunakan data multi-platform
* Eksplor model NLP terbaru
* Deploy ke dashboard / API