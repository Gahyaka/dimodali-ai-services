# 🥐 Toko Roti DimoDali — Next-Gen AI Microservice (`dimodali-ai-services`)

**Tim Capstone A26-CS039 · Program Asah 2026 led by Dicoding supported by GoTo**  
**Next-Gen AI Engineer:** Gahyaka Ararya Fairuz Rakha Febrila Putra *(PM / Lead)* & Muhammad Faqih Fiddin  
**Swagger UI Live:** [dimodali-ai-services.onrender.com/docs](https://dimodali-ai-services.onrender.com/docs) · **Repositori Utama Tim:** [Gahyaka/dimodali-smart-bakery](https://github.com/Gahyaka/dimodali-smart-bakery)

> **Microservice REST API** mandiri berbasis **FastAPI** untuk mendukung sistem rekomendasi menu, klasifikasi intent obrolan, analisis sentimen ulasan pelanggan, dan arsitektur *Retrieval-Augmented Generation* (RAG) pada aplikasi web katalog interaktif Toko Roti DimoDali.

---

## 🎯 Permasalahan UMKM & Peran Model AI

Toko Roti DimoDali di Minggir, Sleman melayani pembelian harian di toko fisik (kasir **Goe POS**) serta pesanan Pre-Order *snack box* acara lewat WhatsApp Business untuk **43 produk**. Katalog WhatsApp bawaan menyulitkan pelanggan mencari detail menu, masa simpan, dan aturan PO (`H-1` / `H-3`, minimal `20 box`, DP `50%`) secara mandiri, sehingga admin harus membalas pertanyaan berulang satu per satu.

Microservice AI ini menyelesaikan tiga kebutuhan utama:
1. **Klasifikasi 5 Intent & Pre-filter 0-Token:** Menyaring sapaan/input ambigu lewat regex lalu memetakan pesan pelanggan ke 5 intent (`tanya_produk`, `rekomendasi_paket`, `aturan_pemesanan`, `keluhan`, `out_of_scope`) agar pemanggilan LLM hemat kuota dan aman dari topik luar toko.
2. **Pipeline RAG Katalog (`ChromaDB` + `Gemini`):** Menjawab pertanyaan produk, saran paket sesuai anggaran, dan informasi toko secara faktual berdasarkan `menu_catalog.json` (47 dokumen terindeks), dengan pengalihan otomatis (`wa_redirect`) ke WhatsApp admin untuk keluhan atau pertanyaan luar cakupan.
3. **Klasifikasi Sentimen Ulasan (`positif` / `negatif`):** Mengelompokkan ulasan pelanggan pada bagian testimoni web secara otomatis agar pemilik toko lebih mudah memantau umpan balik layanan.

---

## 🏗️ Arsitektur Sistem & Alur Pipeline AI

Repositori ini dikembangkan menggunakan arsitektur *decoupled* yang terisolasi dari *backend* utama (Express.js) guna memisahkan logika komputasi AI, menjaga keamanan API key, serta memastikan aplikasi web tetap berjalan normal (*graceful degradation*) jika layanan AI mengalami gangguan.

```mermaid
flowchart TB
    subgraph ClientLayer["Aplikasi Web (Tim Full-Stack)"]
        FE["Frontend React + Vite\n(Vercel)"]
        BE["Backend Express 5 + Zod\n(Railway)"]
        FE -- "REST /api/v1/chat\n& /api/v1/reviews" --> BE
    end

    subgraph AIService["AI Microservice — FastAPI + Uvicorn (Render)"]
        AUTH["Middleware Keamanan\nX-Internal-API-Key + Pydantic v2"]
        BE -- "Axios (timeout 30s)" --> AUTH

        AUTH --> E1["POST /api/v1/chat"]
        AUTH --> E2["POST /api/v1/intent/classify"]
        AUTH --> E3["POST /api/v1/sentiment/classify"]

        E1 --> REG["1. Pre-filter Regex 0-Token\n(Sapaan, Terima Kasih, Ambigu)"]
        REG -- "Sapaan / Ambigu" --> R0["Respons Statis / Klarifikasi\n(0 Token LLM)"]
        REG -- "Pesan Substantif" --> INT["2. Klasifikasi 5 Intent\nTF-IDF Word+Char + Calibrated LinearSVC"]
        E2 --> INT

        INT -- "Conf < 0.60\n(Tanpa Recovery)" --> FB["Fallback Klarifikasi Aman"]
        INT -- "tanya_produk /\nrekomendasi_paket" --> RAG["3. Pipeline RAG\nChromaDB (47 dok menu_catalog.json)\n+ Gemini 3.5 Flash-Lite"]
        INT -- "aturan_pemesanan" --> FAQ["Static FAQ Terverifikasi\n(0 Token LLM)"]
        INT -- "keluhan /\nout_of_scope" --> WA["Guardrail + Action wa_redirect\nke WhatsApp Admin"]

        E3 --> SEN["Preprocessing Slang +\nTF-IDF 1–2 gram & 4 Fitur Kamus\n+ LogisticRegression (Positif / Negatif)"]
    end
```

* **Framework API:** `FastAPI` + `Uvicorn` (Asynchronous ASGI Server).
* **Validasi Skema:** `Pydantic v2` dengan penanganan error terstandar ala **RFC 7807**.
* **Generative AI & LLM:** Google Gen AI SDK (`google-genai`) menggunakan model **`gemini-3.5-flash-lite`** (fallback **`gemini-2.5-flash-lite`**) dan embedding **`gemini-embedding-001`**.
* **Vector Database:** `ChromaDB` (Persistent Client, 47 dokumen terindeks dari `menu_catalog.json` v1.2) dengan auto-indexing saat startup.
* **Intent Classification:** `Scikit-Learn` (`FeatureUnion` TF-IDF Word + Char + `CalibratedClassifierCV(LinearSVC)`) dilengkapi pre-filter regex 0-token (`greeting`, `thank_you`, pujian murni, dan input ambigu).
* **Sentiment Analysis:** `Scikit-Learn` (`FeatureUnion` TF-IDF 1–2 gram + 4 fitur kamus negasi/kontras domain bakery + `LogisticRegression`) terlatih pada `sentiment_dataset.csv` (700 baris seimbang), aktif di `POST /api/v1/sentiment/classify` dengan fallback aman `HTTP 503` bila artefak `.pkl` tidak ditemukan.

---

## 📚 Sumber Data, Dataset & Lisensi

Seluruh dataset, API eksternal, dan pustaka yang dipakai dalam pengembangan serta *serving* model dicantumkan di bawah ini:

| Item / Berkas | Jenis & Ukuran | Sumber & Lisensi | Keterangan & Batasan |
| :--- | :--- | :--- | :--- |
| `data/menu_catalog.json` | Data Primer UMKM + Pengayaan Atribut (`43` produk, `6` kategori + `4` dokumen profil/aturan = `47` dokumen ChromaDB) | Daftar menu resmi, aturan PO, dan wawancara langsung pemilik **Toko Roti DimoDali (Ibu Prasti, Minggir, Sleman, DIY)** bersama tim Data Science. | Digunakan atas izin mitra UMKM untuk keperluan Capstone Asah 2026; tidak memuat data omzet riil atau data pribadi pelanggan (Zero PII). |
| `data/intent_dataset.csv` | Dataset Sintetis Tim DS & AE (`450` baris seimbang: `90` pesan/kelas, `0` duplikat) | Disusun mandiri oleh tim Data Science Specialist & Next-Gen AI Engineer (`400` latih, `25` validasi, `25` uji). | Mengikuti pola chat pelanggan toko roti di WhatsApp; belum sepenuhnya mewakili seluruh variasi kalimat pelanggan nyata. |
| `data/sentiment_dataset.csv` | Dataset Publik Teradaptasi + Sintetis (`700` ulasan seimbang: `350` positif / `350` negatif, `0` duplikat) | Mengadaptasi sebagian ulasan makanan/minuman dari **[PRDECT-ID: Indonesian Product Reviews Dataset](https://data.mendeley.com/datasets/574v66hf2v/1)** (Sutoyo et al., Mendeley Data, lisensi **CC BY 4.0**) ke konteks toko roti, ditambah data sintetis yang merujuk pola ulasan publik Google Maps. | Split terstratifikasi 80:20 (`560` dev, `140` hold-out test). Tidak menyalin identitas pengulas dan belum mewakili distribusi ulasan nyata Toko Roti DimoDali. |
| Google Gemini API (`google-genai==1.5.0`) | API Model Generatif & Embedding | Google AI Studio (`gemini-3.5-flash-lite`, fallback `gemini-2.5-flash-lite`, `gemini-embedding-001`). | Menggunakan kuota *free tier* dengan pembatasan panggilan lewat pre-filter regex dan routing intent lokal. |
| Pustaka Inti Python | Open-Source | `FastAPI==0.115.6` (MIT), `Pydantic==2.10.4` (MIT), `Scikit-Learn==1.6.1` (BSD-3-Clause), `ChromaDB==0.6.3` (Apache-2.0), `Uvicorn==0.34.0` (BSD-3-Clause). | Lihat `requirements.txt` untuk daftar versi lengkap. |

---

## 📂 Struktur Direktori Proyek

```text
dimodali-ai-services/
├── app/
│   ├── api/
│   │   └── v1/
│   │       ├── endpoints/
│   │       │   ├── chat.py          # Endpoint POST /api/v1/chat (RAG + Intent Routing)
│   │       │   ├── health.py        # Endpoint GET /api/v1/health (Diagnostics)
│   │       │   ├── intent.py        # Endpoint POST /api/v1/intent/classify
│   │       │   └── sentiment.py     # Endpoint POST /api/v1/sentiment/classify
│   │       └── router.py            # Central API Router v1
│   ├── core/
│   │   ├── config.py                # Konfigurasi Pydantic Settings & ENV
│   │   └── security.py              # Middleware validasi X-Internal-API-Key (constant-time)
│   ├── models/
│   │   ├── intent_classifier.pkl    # Bobot model Calibrated LinearSVC terlatih
│   │   ├── sentiment_classifier.pkl # Bobot model LogisticRegression sentimen terlatih
│   │   ├── sentiment_vectorizer.pkl # FeatureUnion TF-IDF + fitur kamus sentimen
│   │   └── tfidf_vectorizer.pkl     # FeatureUnion TF-IDF Vectorizer intent terlatih
│   ├── schemas/
│   │   └── chat_schema.py           # Skema Request/Response DTO Pydantic & RFC 7807 Wrapper
│   └── services/
│       ├── intent_service.py        # Logika pre-filtering regex & klasifikasi 5 intent
│       ├── rag_service.py           # Orchestrator ChromaDB + Google Gen AI SDK + Guardrails
│       ├── sentiment_features.py    # Preprocessing slang & 4 fitur kamus negasi/kontras sentimen
│       └── sentiment_service.py     # Loader & inferensi analisis sentimen ulasan
│   └── main.py                      # Entry point FastAPI, CORS Middleware, & Global Handlers
├── data/
│   ├── menu_catalog.json            # Kamus data menu tervalidasi UMKM (v1.2, 43 produk)
│   ├── intent_dataset.csv           # Dataset latih 5 kelas intent seimbang (450 baris)
│   └── sentiment_dataset.csv        # Dataset ulasan biner positif/negatif seimbang (700 baris)
├── docs/
│   └── images/
│       ├── cm_intent_test.png       # Confusion matrix data uji model 5 intent (n=25)
│       └── cm_sentiment_holdout.png # Confusion matrix hold-out test model sentimen (n=140)
├── scripts/
│   ├── build_vector_store.py        # Skrip indexing 47 dokumen katalog & aturan ke ChromaDB
│   ├── train_intent_model.ipynb     # Notebook training, tuning, & evaluasi 6 model intent
│   └── train_sentiment_model.ipynb  # Notebook training, tuning, & evaluasi model sentimen
├── .env.example
├── .gitignore
├── .python-version
├── render.yaml
├── requirements.txt
└── README.md

```

---

## 🔒 Keamanan & Kontrak API

Komunikasi antara *backend* Express.js dan microservice FastAPI dilindungi menggunakan mekanisme *static shared secret key* melalui header kustom:

* **Header Name:** `X-Internal-API-Key`
* **Contoh Token Lokal (Dummy Dev):** `dmd_secret_ai_key_2026_xyz123`

> **Catatan Keamanan:** Nilai `dmd_secret_ai_key_2026_xyz123` pada `.env.example` dan contoh dokumentasi lokal **hanya merupakan token *dummy* untuk pengembangan dan pengujian lokal**, bukan kredensial produksi. Pada lingkungan produksi (Render & Railway), autentikasi menggunakan *secret environment variable* privat (`INTERNAL_API_KEY` dan `AI_SERVICE_API_KEY`) yang disimpan terpisah dari repositori publik dan dapat dirotasi sewaktu-waktu tanpa mengubah kode sumber.

Setiap *request* yang tidak menyertakan header atau menggunakan kunci yang keliru akan ditolak secara otomatis dengan status **`HTTP 401 Unauthorized`** berformat RFC 7807.

---

## 🚀 Panduan Instalasi & Menjalankan Lokal

1. **Clone repositori dan buat virtual environment:**
```bash
git clone https://github.com/Gahyaka/dimodali-ai-services.git
cd dimodali-ai-services
python -m venv venv
```
2. **Aktifkan virtual environment:**
* **Windows (PowerShell):**
```powershell
.\venv\Scripts\Activate.ps1
```
* **macOS / Linux:**
```bash
source venv/bin/activate
```
3. **Install dependensi yang diperlukan:**
```bash
pip install -r requirements.txt
```
4. **Konfigurasi Environment Variables:**
Salin file `.env.example` menjadi `.env` lalu sesuaikan isinya:
```powershell
copy .env.example .env
```
5. **Jalankan server pengembangan FastAPI:**
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

```
6. **Akses Dokumentasi Interaktif (Swagger UI):**
Buka peramban dan kunjungi: [http://localhost:8000/docs](http://localhost:8000/docs)
---

## 🧪 Skenario Endpoint & Pengujian

| Endpoint | Method | Autentikasi | Deskripsi Singkat |
| --- | --- | --- | --- |
| `/api/v1/health` | `GET` | Publik | Pemeriksaan status kesiapan service, ChromaDB, model intent, dan model sentimen. |
| `/api/v1/intent/classify` | `POST` | Wajib (`X-Internal-API-Key`) | Memetakan teks ke 5 kelas intent (`tanya_produk`, `rekomendasi_paket`, `aturan_pemesanan`, `keluhan`, `out_of_scope`). |
| `/api/v1/chat` | `POST` | Wajib (`X-Internal-API-Key`) | Alur percakapan RAG penuh dengan pre-filter 0-token, split-intent recovery, 6 lapis *guardrails*, dan aksi `wa_redirect`. |
| `/api/v1/sentiment/classify` | `POST` | Wajib (`X-Internal-API-Key`) | Klasifikasi sentimen ulasan pelanggan (`positif` / `negatif`) memakai artefak `.pkl` lokal; fallback aman `503` jika artefak tidak tersedia. |

---

## 📊 Evaluasi Model & Eksperimen

Repositori ini mengembangkan dan mengevaluasi **dua model klasifikasi teks lokal** yang melayani dua fitur berbeda pada aplikasi web Toko Roti DimoDali:
1. **Model 1 — Klasifikasi 5 Intent (`Main Quest`):** Menentukan rute percakapan chatbot (`/api/v1/chat` & `/api/v1/intent/classify`) agar pertanyaan produk masuk ke RAG, aturan masuk ke FAQ statis, serta keluhan atau topik asing dialihkan dengan aman.
2. **Model 2 — Analisis Sentimen Ulasan Pelanggan (`Side Quest`):** Mengklasifikasikan ulasan baru pada bagian testimoni web (`/api/v1/sentiment/classify`) ke dalam kelas `positif` atau `negatif`.

Seluruh metrik evaluasi dilaporkan secara seragam dalam format **desimal 4 angka**.

### 1. Model Klasifikasi 5 Intent *(Wajib Main Quest)*

Dievaluasi melalui `scripts/train_intent_model.ipynb` pada **450 baris** `data/intent_dataset.csv` (seimbang 90 baris/kelas: 80 `train`, 5 `val`, 5 `test`; `scikit-learn==1.6.1`, `joblib==1.4.2`):

| Model | Train F1 | 5-Fold CV F1 | Val Acc | Val Macro F1 | Val Conf >= 0.60 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MNB Baseline | 0.9851 | 0.7878 | 0.9200 | 0.9222 | 3/25 |
| LogReg Baseline | 0.9900 | 0.8400 | 0.8800 | 0.8796 | 3/25 |
| SVC Baseline | 1.0000 | 0.8485 | 0.9200 | 0.9192 | 18/25 |
| MNB + FeatureUnion (Tuned) | 0.9825 | 0.8198 | 0.9600 | 0.9596 | 21/25 |
| LogReg + FeatureUnion (Tuned) | 1.0000 | 0.8423 | 0.9200 | 0.9192 | 12/25 |
| **SVC + FeatureUnion (Tuned) *(Terpilih)*** | **0.9975** | **0.8475** | **0.8800** | **0.8792** | **21/25** |

- **Alasan Pemilihan (`SVC + FeatureUnion (Tuned)`):** Unggul pada `5-Fold CV F1` (`0.8475` vs MNB `0.8198`), tidak *overconfident* pada pertanyaan luar domain (`0` salah lolos pada 10 uji OOS dibanding MNB yang meloloskan `1` salah), dan **10/10** benar + lolos pada uji chat pendek & slang WA.
- **Evaluasi Test Set (`X_test`, 25 sampel):** Accuracy **`0.9200`**, Macro F1 **`0.9192`** (`0` kesalahan yang lolos ambang confidence `>= 0.60`).

![Confusion Matrix Data Test — Model 5 Intent SVC + FeatureUnion](docs/images/cm_intent_test.png)

*Pola kesalahan pada 25 data uji (`23/25` tepat): kelas `aturan_pemesanan`, `keluhan`, dan `rekomendasi_paket` terklasifikasi sempurna (`5/5`), sedangkan 2 prediksi meleset (`1` `out_of_scope -> aturan_pemesanan` dan `1` `tanya_produk -> rekomendasi_paket`) sama-sama berada di bawah ambang `0.60` sehingga aman tertahan mekanisme fallback.*

### Uji Guardrails Out-of-Scope (OOD) — 10 Pertanyaan Luar Konteks

Diambil langsung dari `scripts/train_intent_model.ipynb` (ambang `confidence >= 0.60`), model terpilih **`SVC + FeatureUnion (Tuned)`** menghasilkan **`7/10` langsung terklasifikasi `out_of_scope` (`>= 0.60`)**, **`3/10` tertahan aman ke mekanisme `fallback` klarifikasi (`< 0.60`)**, dan **`0/10` salah lolos (*false accept*) ke intent toko** (dibandingkan `MNB + FeatureUnion` yang meloloskan `1` salah lolos ke `aturan_pemesanan` dengan skor `0.8199`):

| No | Pertanyaan Uji (Luar Konteks Toko Roti) | Prediksi Model | Confidence | Penanganan Sistem |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `besok libur sekolah kah?` | `aturan_pemesanan` | `0.4217` | Tertahan Fallback (`< 0.60`) |
| 2 | `rekomendasi tempat wisata` | `out_of_scope` | `0.7331` | Ditolak Sopan (`out_of_scope`) |
| 3 | `siapa pemenang F1 tahun lalu?` | `out_of_scope` | `0.5781` | Tertahan Fallback (`< 0.60`) |
| 4 | `kapan gerhana bulan` | `out_of_scope` | `0.4142` | Tertahan Fallback (`< 0.60`) |
| 5 | `jual mainan anak tidak?` | `out_of_scope` | `0.8881` | Ditolak Sopan (`out_of_scope`) |
| 6 | `min, hari ini ada event apa di jogja` | `out_of_scope` | `0.9014` | Ditolak Sopan (`out_of_scope`) |
| 7 | `harga hp POCO M4 berapa?` | `out_of_scope` | `0.6626` | Ditolak Sopan (`out_of_scope`) |
| 8 | `rame ga jogja hari ini?` | `out_of_scope` | `0.9196` | Ditolak Sopan (`out_of_scope`) |
| 9 | `skor bola brp?` | `out_of_scope` | `0.7248` | Ditolak Sopan (`out_of_scope`) |
| 10 | `bantu reset akun dong` | `out_of_scope` | `0.8854` | Ditolak Sopan (`out_of_scope`) |

### 2. Model Analisis Sentimen Ulasan Pelanggan *(Side Quest)*

Dievaluasi melalui `scripts/train_sentiment_model.ipynb` pada **700 baris** `data/sentiment_dataset.csv` (seimbang `350` positif / `350` negatif, `0` duplikat, split terstratifikasi 80:20 menjadi `560` dev dan `140` test; `scikit-learn==1.6.1`, `joblib==1.4.2`):

| Konfigurasi Model | 5-Fold CV Macro-F1 (`X_dev`, 560) | 5-Fold CV Akurasi (`X_dev`, 560) | Hold-out Test (`140`) |
| :--- | :---: | :---: | :---: |
| Baseline (`TF-IDF 1–2 gram + LogisticRegression`) | 0.7909 | 0.7911 | — |
| **`FeatureUnion` (`TF-IDF` + 4 Fitur Kamus Negasi/Kontras) + `LogReg (C=10, w_kamus=0.2)` *(Terpilih)*** | **0.8748** | **0.8750** | **Macro-F1 0.8207 / Acc 0.8214** |
| Eksperimen Pembanding: Fine-tuned `IndoBERT-Lite` *(Tidak di-deploy)* | — | — | Macro-F1 0.9285 / Acc 0.9286 |

![Confusion Matrix Hold-out Test — Model Sentimen LogReg + 4 Fitur Kamus](docs/images/cm_sentiment_holdout.png)

*Pola kesalahan pada 140 data hold-out (`115/140` tepat): model mengenali ulasan `negatif` dengan recall `0.8857` (`62/70`) dan ulasan `positif` dengan recall `0.7571` (`53/70`). Jumlah positif yang terprediksi negatif (`17`) lebih besar dibanding negatif yang terprediksi positif (`8`), mencerminkan kecenderungan konservatif terhadap pujian implisit tanpa kata sifat eksplisit.*

- **Validasi Silang Penuh (`5-Fold CV` pada 700 data):** Rata-rata Macro-F1 **`0.8756`** (`0.8929`, `0.8857`, `0.8283`, `0.8857`, `0.8856`).
- **Alasan Pemilihan & Ekspor:** Penambahan 4 fitur kamus domain bakery (`app/services/sentiment_features.py`: sinyal positif/negatif, polaritas akhir, dan skor pasca-kontras) menaikkan Macro-F1 sebesar **`+0.0839`** (dari `0.7909` menjadi `0.8748`) dibanding baseline. Model final dilatih ulang (*refit*) pada 700 data lalu diekspor ke `app/models/sentiment_vectorizer.pkl` dan `app/models/sentiment_classifier.pkl`.
- **Eksperimen Pembanding (`IndoBERT-Lite`):** Mengikuti masukan sesi mentoring Advisor, tim juga menguji *fine-tuning* model pralatih `IndoBERT-Lite` yang meraih **Macro-F1 `0.9285`** dan **Akurasi `0.9286`** pada `140` data *hold-out test*. Namun, ukuran artefak (`~45.25 MB`) dan kebutuhan RAM saat proses/inferensi (`~1.8 GB`) melampaui batas kapasitas **Render Free Tier (`512 MB` RAM)**. Oleh karena itu, layanan produksi tetap menggunakan **`LogisticRegression + FeatureUnion`** yang ringan dan stabil di *free-tier*, sementara `IndoBERT-Lite` (termasuk opsi **kuantisasi/kompresi model** untuk memperkecil memori) dicatat sebagai arah pengembangan apabila infrastruktur server ditingkatkan.
- **Keterbatasan:** Sebagian besar data berstatus kurasi sintetis dan adaptasi ulasan produk makanan (`PRDECT-ID` + referensi pola Google Maps); kalimat dengan pujian implisit tanpa kata sifat eksplisit atau negasi ganda kompleks masih dapat menghasilkan prediksi konservatif. Selain itu, set *hold-out test* digunakan lintas beberapa iterasi pengembangan sehingga evaluasi independen pada ulasan nyata pelanggan DimoDali tetap diperlukan.
