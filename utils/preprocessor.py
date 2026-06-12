"""
Modul preprocessing teks hasil OCR
"""
import re


ABBREVIATIONS = {
    "tep.": "tepung", "tpg": "tepung", "gula ps": "gula pasir",
    "psr": "perisa", "pst": "pemanis", "pgn": "penguat rasa",
    "gwl": "gula", "myk": "minyak", "air mnrl": "air mineral",
    "vit.": "vitamin", "vit ": "vitamin ", "min.": "mineral",
    "kal.": "kalori", "na": "natrium", "ca": "kalsium",
    "mgso4": "magnesium sulfat", "nabicl": "natrium bikarbonat",
    "kec.": "kecap", "sp.": "susu",
}

STOPWORDS = {
    "mengandung", "dan", "atau", "dengan", "serta", "dari",
    "terbuat", "antara", "lain", "yaitu", "seperti", "termasuk",
    "sebagai", "bahan", "bahan-bahan", "dapat", "juga",
    "kurang", "lebih", "sekitar", "kira-kira",
}

SECTION_KEYWORDS = [
    r'komposisi\s*:', r'bahan\s*:', r'bahan-bahan\s*:',
    r'ingredients?\s*:', r'terbuat\s+dari\s*:',
    r'dibuat\s+dari\s*:', r'kandungan\s*:',
]


def resolve_e_numbers(text: str) -> str:
    """Normalkan kode E-number"""
    from models.ingredient_db import E_NUMBER_MAP
    def replace_e(match):
        code = match.group(0).lower().replace(' ', '')
        return E_NUMBER_MAP.get(code, match.group(0))
    return re.sub(r'\bE\s*\d{3}[a-z]?\b', replace_e, text, flags=re.IGNORECASE)


def clean_noise(text: str) -> str:
    """Bersihkan karakter noise dari OCR"""
    # Perbaiki karakter yang sering salah baca OCR
    replacements = {
        '0': 'o', '|': 'i', '!': 'i', '@': 'a',
        '$': 's', '3': 'e', '1': 'l',
    }
    # Hanya ganti jika dikelilingi huruf (bukan angka mandiri)
    for wrong, right in replacements.items():
        text = re.sub(r'(?<=[a-zA-Z])' + re.escape(wrong) + r'(?=[a-zA-Z])', right, text)

    # Hapus karakter non-relevan tapi simpan: huruf, angka, koma, titik, kurung, strip, spasi, %
    text = re.sub(r'[^\w\s,;.()\-/%]', ' ', text)
    # Normalisasi spasi berlebih
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def extract_ingredients_section(text: str) -> str:
    """Ekstrak bagian komposisi/bahan dari teks lengkap label"""
    text_lower = text.lower()
    best_pos = -1

    for pattern in SECTION_KEYWORDS:
        match = re.search(pattern, text_lower)
        if match and (best_pos == -1 or match.start() < best_pos):
            best_pos = match.end()

    if best_pos > 0:
        extracted = text[best_pos:]
        # Potong di section berikutnya (misal: "BERAT BERSIH", "KADALUARSA", dll)
        stop_patterns = [
            r'\bkadaluarsa\b', r'\bbest before\b', r'\bnetwork weight\b',
            r'\bberat bersih\b', r'\bno\.?\s*reg\b', r'\bbpom\b',
            r'\bdisimpan\b', r'\bpenyimpanan\b', r'\bvitamin\b(?!\s*[a-z])',
            r'\binformasi nilai gizi\b', r'\btakaran saji\b',
        ]
        for sp in stop_patterns:
            stop_match = re.search(sp, extracted, re.IGNORECASE)
            if stop_match:
                extracted = extracted[:stop_match.start()]
        return extracted.strip()

    return text


def expand_abbreviations(text: str) -> str:
    """Ekspansi singkatan umum pada kemasan makanan"""
    for abbr, full in ABBREVIATIONS.items():
        text = re.sub(re.escape(abbr), full, text, flags=re.IGNORECASE)
    return text


def tokenize_ingredients(text: str) -> list:
    """Pecah teks menjadi list bahan individual"""
    # Pisah berdasarkan koma, titik koma, atau baris baru
    tokens = re.split(r'[,;\n]+', text)

    cleaned = []
    for token in tokens:
        # Hapus tanda kurung dengan isi (misal: "(mengandung gluten)")
        token = re.sub(r'\([^)]*\)', '', token)
        # Hapus persentase dan angka kadar
        token = re.sub(r'\d+[,.]?\d*\s*%', '', token)
        # Hapus angka mandiri
        token = re.sub(r'\b\d+\b', '', token)
        token = token.strip(' .-_/')
        if len(token) >= 3:
            cleaned.append(token)

    return cleaned


def remove_stopwords(tokens: list) -> list:
    """Hapus stopword dari tiap token"""
    result = []
    for token in tokens:
        words = token.lower().split()
        filtered = [w for w in words if w not in STOPWORDS and len(w) > 1]
        cleaned = ' '.join(filtered).strip()
        if len(cleaned) >= 3:
            result.append(cleaned)
    return result


def preprocess_ocr_text(raw_text: str) -> list:
    """
    Pipeline lengkap preprocessing teks OCR
    Returns: list of ingredient strings siap masuk NER/KNN
    """
    steps = {}

    # 1. Resolve E-numbers
    text = resolve_e_numbers(raw_text)
    steps['resolve_e'] = text

    # 2. Bersihkan noise
    text = clean_noise(text)
    steps['clean_noise'] = text

    # 3. Ekstrak bagian komposisi
    text = extract_ingredients_section(text)
    steps['extract_section'] = text

    # 4. Lowercase
    text = text.lower()
    steps['lowercase'] = text

    # 5. Ekspansi singkatan
    text = expand_abbreviations(text)
    steps['expand_abbr'] = text

    # 6. Tokenisasi
    tokens = tokenize_ingredients(text)
    steps['tokenize'] = tokens

    # 7. Hapus stopword
    tokens = remove_stopwords(tokens)
    steps['remove_stopwords'] = tokens

    return tokens, steps
