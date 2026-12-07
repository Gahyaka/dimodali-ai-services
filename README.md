# 🥐 Toko Roti DimoDali — Next-Gen AI Microservice (`dimodali-ai-services`)

> **Microservice REST API** mandiri berbasis **FastAPI** untuk mendukung sistem rekomendasi menu, klasifikasi intent obrolan, analisis sentimen ulasan pelanggan, dan arsitektur *Retrieval-Augmented Generation* (RAG) pada aplikasi web katalog interaktif Toko Roti DimoDali.

---

## 🏗️ Arsitektur & Teknologi Utama
Repositori ini dikembangkan menggunakan arsitektur *decoupled* yang terisolasi dari *backend* utama (Express.js) guna memisahkan logika komputasi AI secara efisien:
* **Framework API:** `FastAPI` + `Uvicorn` (Asynchronous ASGI Server).
* **Validasi Skema:** `Pydantic v2` dengan penanganan error terstandar ala **RFC 7807**.
* **Generative AI & LLM:** Google Gen AI SDK (`google-genai`) menggunakan model **`gemini-3.5-flash-lite`** (fallback **`gemini-2.5-flash-lite`**) dan embedding **`gemini-embedding-001`**.
* **Vector Database:** `ChromaDB` (Persistent Client, 47 dokumen terindeks dari `menu_catalog.json` v1.2) dengan auto-indexing saat startup.
* **Intent Classification:** `Scikit-Learn` (`FeatureUnion` TF-IDF Word + Char + `CalibratedClassifierCV(LinearSVC)`) dilengkapi pre-filter regex 0-token (`greeting`, `thank_you`, pujian murni, dan input ambigu).
* **Sentiment Analysis:** `Scikit-Learn` (`FeatureUnion` TF-IDF 1–2 gram + 4 fitur kamus negasi/kontras domain bakery + `LogisticRegression`) terlatih pada `sentiment_dataset.csv` (700 baris seimbang), aktif di `POST /api/v1/sentiment/classify` dengan fallback aman `HTTP 503` bila artefak `.pkl` tidak ditemukan.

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
├── scripts/
│   ├── build_vector_store.py        # Skrip indexing 47 dokumen katalog & aturan ke ChromaDB
│   ├── train_intent_model.ipynb     # Notebook training, tuning, & evaluasi 6 model intent
│   └── train_sentiment_model.ipynb  # Notebook training, tuning, & evaluasi model sentimen
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md

```

---

## 🔒 Keamanan & Kontrak API

Komunikasi antara *backend* Express.js dan microservice FastAPI dilindungi menggunakan mekanisme *static shared secret key* melalui header kustom:

* **Header Name:** `X-Internal-API-Key`
* **Nilai Default (Dev):** `dmd_secret_ai_key_2026_xyz123`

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

## 📊 Evaluasi Model & Eksperimen *(Wajib Main Quest)*

Dievaluasi melalui `scripts/train_intent_model.ipynb` pada **450 baris** `data/intent_dataset.csv` (seimbang 90 baris/kelas: 80 `train`, 5 `val`, 5 `test`; `scikit-learn==1.6.1`, `joblib==1.4.2`):

| Model | Train F1 | 5-Fold CV F1 | Val Acc | Val Macro F1 | Val Conf >= 0.60 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MNB Baseline | 0.9851 | 0.7878 | 92.00% | 0.9222 | 3/25 |
| LogReg Baseline | 0.9900 | 0.8400 | 88.00% | 0.8796 | 3/25 |
| SVC Baseline | 1.0000 | 0.8485 | 92.00% | 0.9192 | 18/25 |
| MNB + FeatureUnion (Tuned) | 0.9825 | 0.8198 | 96.00% | 0.9596 | 21/25 |
| LogReg + FeatureUnion (Tuned) | 1.0000 | 0.8423 | 92.00% | 0.9192 | 12/25 |
| **SVC + FeatureUnion (Tuned) *(Terpilih)*** | **0.9975** | **0.8475** | **88.00%** | **0.8792** | **21/25** |

- **Alasan Pemilihan (`SVC + FeatureUnion (Tuned)`):** Unggul pada `5-Fold CV F1` (`0.8475` vs MNB `0.8198`), tidak *overconfident* pada pertanyaan luar domain (`0` salah lolos pada 10 uji OOS dibanding MNB yang meloloskan `1` salah), dan **10/10** benar + lolos pada uji chat pendek & slang WA.
- **Evaluasi Test Set (`X_test`, 25 sampel):** Accuracy **`92.00%`**, Macro F1 **`0.9192`** (`0` kesalahan yang lolos ambang confidence `>= 0.60`).

### Model Tambahan: Analisis Sentimen Ulasan Pelanggan *(Side Quest)*

Dievaluasi melalui `scripts/train_sentiment_model.ipynb` pada **700 baris** `data/sentiment_dataset.csv` (seimbang `350` positif / `350` negatif, `0` duplikat, split terstratifikasi 80:20 menjadi `560` dev dan `140` test; `scikit-learn==1.6.1`, `joblib==1.4.2`):

| Konfigurasi Model | 5-Fold CV Macro-F1 (`X_dev`, 560) | 5-Fold CV Akurasi (`X_dev`, 560) | Hold-out Test (`140`) |
| :--- | :---: | :---: | :---: |
| Baseline (`TF-IDF 1–2 gram + LogisticRegression`) | 79.09% | 79.11% | — |
| **`FeatureUnion` (`TF-IDF` + 4 Fitur Kamus Negasi/Kontras) + `LogReg (C=10, w_kamus=0.2)` *(Terpilih)*** | **87.48%** | **87.50%** | **Macro-F1 82.07% / Acc 82.14%** |

- **Validasi Silang Penuh (`5-Fold CV` pada 700 data):** Rata-rata Macro-F1 **`87.56%`** (`89.29%`, `88.57%`, `82.83%`, `88.57%`, `88.56%`).
- **Alasan Pemilihan & Ekspor:** Penambahan 4 fitur kamus domain bakery (`app/services/sentiment_features.py`: sinyal positif/negatif, polaritas akhir, dan skor pasca-kontras) menaikkan Macro-F1 sebesar **`+8.39` poin** dibanding baseline. Model final dilatih ulang (*refit*) pada 700 data lalu diekspor ke `app/models/sentiment_vectorizer.pkl` dan `app/models/sentiment_classifier.pkl`.
- **Keterbatasan:** Sebagian besar data berstatus kurasi sintetis + adaptasi ulasan produk makanan & Google Maps DimoDali; kalimat dengan pujian implisit tanpa kata sifat eksplisit atau negasi ganda kompleks masih dapat menghasilkan prediksi konservatif.
