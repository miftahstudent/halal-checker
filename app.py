"""
Sistem Identifikasi Halal/Haram Produk Makanan
Flask + EasyOCR + NER (rule-based) + KNN
"""

from flask import Flask, request, jsonify, render_template
import base64, io, os, re, traceback
import numpy as np

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# ─── Lazy-load OCR (berat, load sekali saja) ─────────────────────
_ocr_reader = None

def get_ocr_reader():
    global _ocr_reader
    if _ocr_reader is None:
        try:
            import easyocr
            _ocr_reader = easyocr.Reader(['id', 'en'], gpu=False, verbose=False)
        except ImportError:
            _ocr_reader = "unavailable"
    return _ocr_reader

# ─── Load classifier ─────────────────────────────────────────────
from models.ingredient_db import IngredientClassifier, determine_product_status
from utils.preprocessor import preprocess_ocr_text

classifier = IngredientClassifier(k=5)

# ─── Routes ──────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/analyze', methods=['POST'])
def analyze():
    """Endpoint utama: terima gambar → OCR → preprocessing → KNN → hasil"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Tidak ada data dikirim"}), 400

        image_data = data.get('image')
        manual_text = data.get('manual_text', '').strip()

        raw_text = ""

        # Mode 1: dari gambar (base64)
        if image_data:
            raw_text = _run_ocr(image_data)
            if not raw_text:
                return jsonify({"error": "OCR gagal membaca teks dari gambar. Coba foto lebih jelas."}), 422

        # Mode 2: input teks manual
        elif manual_text:
            raw_text = manual_text

        else:
            return jsonify({"error": "Kirim gambar atau teks komposisi"}), 400

        # Preprocessing
        tokens, steps = preprocess_ocr_text(raw_text)

        if not tokens:
            return jsonify({
                "error": "Tidak ditemukan daftar bahan. Pastikan teks mengandung kata 'Komposisi' atau 'Bahan'.",
                "raw_text": raw_text
            }), 422

        # Klasifikasi tiap bahan dengan KNN
        results = [classifier.predict(token) for token in tokens]

        # Status produk keseluruhan
        product_status = determine_product_status(results)

        # Hitung statistik
        stats = {
            "total": len(results),
            "halal": sum(1 for r in results if r["status"] == "halal"),
            "mushbooh": sum(1 for r in results if r["status"] == "mushbooh"),
            "haram": sum(1 for r in results if r["status"] == "haram"),
        }

        return jsonify({
            "success": True,
            "raw_text": raw_text,
            "preprocessing_steps": {
                "tokens_found": len(tokens),
                "tokens": tokens
            },
            "results": results,
            "product_status": product_status,
            "stats": stats
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Terjadi kesalahan: {str(e)}"}), 500


def _run_ocr(image_b64: str) -> str:
    """Jalankan OCR pada gambar base64"""
    try:
        # Hapus prefix data URL jika ada
        if ',' in image_b64:
            image_b64 = image_b64.split(',')[1]

        image_bytes = base64.b64decode(image_b64)

        reader = get_ocr_reader()
        if reader == "unavailable":
            # Fallback: simulasi teks untuk demo
            return _demo_ocr_fallback()

        results = reader.readtext(image_bytes, detail=0, paragraph=True)
        return ' '.join(results)

    except Exception as e:
        print(f"OCR error: {e}")
        return ""


def _demo_ocr_fallback() -> str:
    """Fallback teks demo jika EasyOCR tidak terinstall"""
    return """
    SNACK RENYAH ORIGINAL
    Komposisi: Tepung terigu, minyak sawit, gula pasir, 
    garam, penyedap rasa (monosodium glutamat), 
    penguat rasa (E631, E627), lesitin kedelai, 
    baking powder, perisa alami, gelatin, 
    natrium benzoat, tartrazin.
    Berat bersih: 150g. Kadaluarsa: lihat kemasan.
    """


@app.route('/api/demo', methods=['GET'])
def demo():
    """Endpoint demo dengan teks sampel"""
    sample_texts = {
        "snack": "Komposisi: Tepung terigu, minyak sawit, gula, garam, lesitin kedelai, gelatin, natrium benzoat, tartrazin, perisa alami.",
        "mie": "Bahan-bahan: Tepung terigu, pati tapioka, minyak nabati, garam, penguat rasa E621, E631, E627, karmin.",
        "coklat": "Ingredients: Gula, kakao bubuk, lemak kakao, susu skim bubuk, vanili, lesitin kedelai, mentega.",
        "permen": "Komposisi: Gula pasir, sirup glukosa, gelatin babi, perisa stroberi, asam sitrat, tartrazin.",
    }

    nama = request.args.get('nama', 'snack')
    raw_text = sample_texts.get(nama, sample_texts['snack'])

    tokens, steps = preprocess_ocr_text(raw_text)
    results = [classifier.predict(t) for t in tokens]
    product_status = determine_product_status(results)
    stats = {
        "total": len(results),
        "halal": sum(1 for r in results if r["status"] == "halal"),
        "mushbooh": sum(1 for r in results if r["status"] == "mushbooh"),
        "haram": sum(1 for r in results if r["status"] == "haram"),
    }

    return jsonify({
        "success": True,
        "raw_text": raw_text,
        "preprocessing_steps": {"tokens_found": len(tokens), "tokens": tokens},
        "results": results,
        "product_status": product_status,
        "stats": stats,
    })


if __name__ == '__main__':
    app.run(debug=True, port=5000)
