# HalalScan — Sistem Identifikasi Halal/Haram Produk Makanan

Sistem berbasis web untuk mengidentifikasi status halal/haram/mushbooh
produk makanan dari label kemasan menggunakan OCR, NER, dan KNN.

## Struktur Proyek

```
halal-checker/
├── app.py                  # Flask app utama
├── requirements.txt        # Dependensi Python
├── models/
│   └── ingredient_db.py    # Database bahan + KNN classifier
├── utils/
│   └── preprocessor.py     # Pipeline preprocessing teks OCR
└── templates/
    └── index.html          # Frontend UI
```

## Cara Menjalankan

### 1. Install dependensi
```bash
pip install -r requirements.txt
```

### 2. Jalankan server Flask
```bash
python app.py
```

### 3. Buka browser
```
http://localhost:5000
```

## Fitur
- Upload foto label kemasan → OCR otomatis dengan EasyOCR
- Input teks manual (tempel teks komposisi langsung)
- Contoh produk demo (snack, mie, coklat, permen)
- Preprocessing teks: cleaning, normalisasi, tokenisasi
- Klasifikasi KNN per bahan: halal / mushbooh / haram
- Resolusi kode E-number otomatis
- Status produk keseluruhan + statistik bahan
- Confidence score tiap klasifikasi

## API Endpoints

### POST /api/analyze
```json
// Request
{ "image": "<base64>", "manual_text": "..." }

// Response
{
  "success": true,
  "results": [{ "bahan": "gelatin", "status": "mushbooh", ... }],
  "product_status": { "status": "mushbooh", "alasan": "..." },
  "stats": { "total": 8, "halal": 6, "mushbooh": 1, "haram": 1 }
}
```

### GET /api/demo?nama=snack
Untuk testing tanpa gambar. Parameter: `snack`, `mie`, `coklat`, `permen`

## Teknologi
- **Backend**: Flask (Python)
- **OCR**: EasyOCR (support Bahasa Indonesia + Inggris)
- **NER**: Rule-based dengan kamus bahan makanan Indonesia
- **Klasifikasi**: K-Nearest Neighbors (scikit-learn) + TF-IDF char n-gram
- **Database**: 100+ bahan makanan berlabel halal/haram/mushbooh
- **Frontend**: Vanilla HTML/CSS/JS
