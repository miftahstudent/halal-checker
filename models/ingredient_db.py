"""
Database bahan makanan dengan status halal/haram/mushbooh
dan model KNN untuk klasifikasi
"""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle, os

# ─── Database bahan ───────────────────────────────────────────────
INGREDIENT_DATABASE = {
    # HALAL
    "tepung terigu": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "tepung beras": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "tepung tapioka": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "tepung maizena": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "gula pasir": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "gula": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "garam": {"status": "halal", "keterangan": "Mineral alami, aman"},
    "air": {"status": "halal", "keterangan": "Bahan alami, aman"},
    "minyak sawit": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "minyak kelapa": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "minyak kedelai": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "minyak zaitun": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "susu sapi": {"status": "halal", "keterangan": "Produk hewan halal"},
    "susu skim": {"status": "halal", "keterangan": "Produk hewan halal"},
    "susu bubuk": {"status": "halal", "keterangan": "Produk hewan halal"},
    "keju": {"status": "halal", "keterangan": "Produk susu halal"},
    "mentega": {"status": "halal", "keterangan": "Produk susu halal"},
    "telur": {"status": "halal", "keterangan": "Produk hewan halal"},
    "kuning telur": {"status": "halal", "keterangan": "Produk hewan halal"},
    "putih telur": {"status": "halal", "keterangan": "Produk hewan halal"},
    "coklat": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "kakao": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "vanilla": {"status": "halal", "keterangan": "Perisa alami halal"},
    "vanili": {"status": "halal", "keterangan": "Perisa alami halal"},
    "kedelai": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "jagung": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "wortel": {"status": "halal", "keterangan": "Sayuran, aman"},
    "bawang merah": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "bawang putih": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "cabai": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "lada": {"status": "halal", "keterangan": "Rempah, aman"},
    "ketumbar": {"status": "halal", "keterangan": "Rempah, aman"},
    "kunyit": {"status": "halal", "keterangan": "Rempah, aman"},
    "jahe": {"status": "halal", "keterangan": "Rempah, aman"},
    "kayu manis": {"status": "halal", "keterangan": "Rempah, aman"},
    "cengkeh": {"status": "halal", "keterangan": "Rempah, aman"},
    "pati": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "lesitin kedelai": {"status": "halal", "keterangan": "Emulsifier nabati"},
    "asam sitrat": {"status": "halal", "keterangan": "Pengatur keasaman halal"},
    "natrium klorida": {"status": "halal", "keterangan": "Garam, aman"},
    "vitamin c": {"status": "halal", "keterangan": "Asam askorbat, aman"},
    "baking soda": {"status": "halal", "keterangan": "Pengembang, aman"},
    "baking powder": {"status": "halal", "keterangan": "Pengembang, aman"},
    "ragi": {"status": "halal", "keterangan": "Mikroorganisme halal"},
    "cuka": {"status": "halal", "keterangan": "Dari fermentasi, aman"},
    "madu": {"status": "halal", "keterangan": "Produk lebah, halal"},
    "kacang tanah": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "kacang kedelai": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "kacang hijau": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "santan": {"status": "halal", "keterangan": "Produk nabati, aman"},
    "kelapa": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "pisang": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "stroberi": {"status": "halal", "keterangan": "Bahan nabati, aman"},
    "perisa stroberi": {"status": "halal", "keterangan": "Perisa nabati, aman"},
    "perisa coklat": {"status": "halal", "keterangan": "Perisa nabati, aman"},
    "tartrazin": {"status": "halal", "keterangan": "Pewarna sintetis halal"},
    "karoten": {"status": "halal", "keterangan": "Pewarna alami halal"},
    "riboflavin": {"status": "halal", "keterangan": "Vitamin B2, halal"},
    "niasin": {"status": "halal", "keterangan": "Vitamin B3, halal"},
    "kalsium karbonat": {"status": "halal", "keterangan": "Mineral, aman"},
    "natrium benzoat": {"status": "halal", "keterangan": "Pengawet, aman"},
    "kalium sorbat": {"status": "halal", "keterangan": "Pengawet, aman"},
    "pektin": {"status": "halal", "keterangan": "Pengental nabati"},
    "karageenan": {"status": "halal", "keterangan": "Pengental dari rumput laut"},
    "agar agar": {"status": "halal", "keterangan": "Pengental nabati dari alga"},
    "xanthan gum": {"status": "halal", "keterangan": "Pengental nabati, aman"},
    "guar gum": {"status": "halal", "keterangan": "Pengental nabati, aman"},
    "sorbitol": {"status": "halal", "keterangan": "Pemanis dari buah, aman"},
    "maltitol": {"status": "halal", "keterangan": "Pemanis nabati, aman"},
    "stevia": {"status": "halal", "keterangan": "Pemanis alami, aman"},
    "aspartam": {"status": "halal", "keterangan": "Pemanis sintetis, aman"},
    "sukralosa": {"status": "halal", "keterangan": "Pemanis sintetis, aman"},

    # HARAM
    "babi": {"status": "haram", "keterangan": "Daging babi, diharamkan"},
    "daging babi": {"status": "haram", "keterangan": "Daging babi, diharamkan"},
    "lemak babi": {"status": "haram", "keterangan": "Lemak hewani dari babi"},
    "lard": {"status": "haram", "keterangan": "Lemak babi, diharamkan"},
    "gelatin babi": {"status": "haram", "keterangan": "Gelatin dari kulit/tulang babi"},
    "enzim babi": {"status": "haram", "keterangan": "Enzim dari babi, haram"},
    "kolagen babi": {"status": "haram", "keterangan": "Protein dari babi, haram"},
    "alkohol": {"status": "haram", "keterangan": "Minuman keras, diharamkan"},
    "etanol": {"status": "haram", "keterangan": "Alkohol, haram jika dari fermentasi untuk minum"},
    "wine": {"status": "haram", "keterangan": "Minuman beralkohol"},
    "rum": {"status": "haram", "keterangan": "Minuman beralkohol"},
    "bir": {"status": "haram", "keterangan": "Minuman beralkohol"},
    "arak": {"status": "haram", "keterangan": "Minuman beralkohol"},
    "karmin": {"status": "haram", "keterangan": "Pewarna dari serangga cochineal"},
    "cochineal": {"status": "haram", "keterangan": "Pewarna dari serangga, haram"},
    "e120": {"status": "haram", "keterangan": "Karmin dari serangga cochineal"},
    "darah": {"status": "haram", "keterangan": "Darah hewan, diharamkan"},
    "blood": {"status": "haram", "keterangan": "Darah hewan, diharamkan"},

    # MUSHBOOH (meragukan)
    "gelatin": {"status": "mushbooh", "keterangan": "Bisa dari sapi/babi, perlu sertifikasi halal"},
    "emulsifier": {"status": "mushbooh", "keterangan": "Sumber tidak jelas, bisa hewani/nabati"},
    "mono dan digliserida": {"status": "mushbooh", "keterangan": "Bisa dari lemak hewani atau nabati"},
    "e471": {"status": "mushbooh", "keterangan": "Mono/digliserida, sumber perlu dicek"},
    "e472": {"status": "mushbooh", "keterangan": "Ester asam lemak, sumber perlu dicek"},
    "rennet": {"status": "mushbooh", "keterangan": "Enzim dari lambung hewan, perlu sertifikasi"},
    "lipase": {"status": "mushbooh", "keterangan": "Enzim, bisa dari hewan/mikrobial"},
    "pepsin": {"status": "mushbooh", "keterangan": "Enzim lambung, bisa dari babi"},
    "kasein": {"status": "mushbooh", "keterangan": "Protein susu, perlu sertifikasi halal"},
    "whey": {"status": "mushbooh", "keterangan": "Produk susu, perlu sertifikasi halal"},
    "lesitin": {"status": "mushbooh", "keterangan": "Bisa dari kedelai (halal) atau telur/hewan"},
    "kolagen": {"status": "mushbooh", "keterangan": "Protein hewani, sumber perlu dicek"},
    "shortening": {"status": "mushbooh", "keterangan": "Lemak padat, bisa dari babi/nabati"},
    "magnesium stearat": {"status": "mushbooh", "keterangan": "Bisa dari hewani atau nabati"},
    "gliserin": {"status": "mushbooh", "keterangan": "Bisa dari lemak hewani atau nabati"},
    "gliserol": {"status": "mushbooh", "keterangan": "Bisa dari lemak hewani atau nabati"},
    "asam lemak": {"status": "mushbooh", "keterangan": "Sumber hewani atau nabati tidak jelas"},
    "perisa alami": {"status": "mushbooh", "keterangan": "Sumber perisa alami tidak spesifik"},
    "natural flavor": {"status": "mushbooh", "keterangan": "Perisa alami, sumber tidak jelas"},
    "flavor": {"status": "mushbooh", "keterangan": "Perisa, perlu konfirmasi sumber"},
    "e441": {"status": "mushbooh", "keterangan": "Gelatin, sumber perlu dikonfirmasi"},
    "e422": {"status": "mushbooh", "keterangan": "Gliserol, sumber perlu dicek"},
    "e570": {"status": "mushbooh", "keterangan": "Asam stearat, bisa hewani/nabati"},
}

# ─── E-number resolver ─────────────────────────────────────────────
E_NUMBER_MAP = {
    "e100": "kurkumin", "e101": "riboflavin", "e102": "tartrazin",
    "e110": "sunset yellow", "e120": "karmin", "e122": "carmoisine",
    "e124": "ponceau 4r", "e127": "eritrosin", "e132": "indigotin",
    "e133": "brilliant blue", "e160a": "karoten", "e200": "asam sorbat",
    "e202": "kalium sorbat", "e210": "asam benzoat", "e211": "natrium benzoat",
    "e220": "sulfur dioksida", "e300": "asam askorbat", "e301": "natrium askorbat",
    "e322": "lesitin", "e330": "asam sitrat", "e331": "natrium sitrat",
    "e401": "natrium alginat", "e410": "locust bean gum", "e412": "guar gum",
    "e415": "xanthan gum", "e420": "sorbitol", "e421": "mannitol",
    "e422": "gliserol", "e440": "pektin", "e441": "gelatin",
    "e450": "difosfat", "e471": "mono dan digliserida", "e472": "ester asam lemak",
    "e500": "natrium karbonat", "e503": "amonium karbonat",
    "e621": "monosodium glutamat", "e627": "dinatrium guanilat",
    "e631": "dinatrium inosinat", "e951": "aspartam", "e952": "asam siklamat",
    "e954": "sakarin", "e955": "sukralosa", "e965": "maltitol",
}


class IngredientClassifier:
    """KNN Classifier untuk status halal/haram/mushbooh"""

    STATUS_LABELS = {"halal": 0, "mushbooh": 1, "haram": 2}
    LABEL_STATUS = {0: "halal", 1: "mushbooh", 2: "haram"}
    STATUS_COLOR = {"halal": "#22c55e", "mushbooh": "#f59e0b", "haram": "#ef4444"}

    def __init__(self, k=5):
        self.k = k
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), analyzer='char_wb', min_df=1
        )
        self.knn = KNeighborsClassifier(n_neighbors=k, metric='cosine')
        self._train()

    def _train(self):
        texts, labels = [], []
        for ingredient, info in INGREDIENT_DATABASE.items():
            texts.append(ingredient)
            labels.append(self.STATUS_LABELS[info["status"]])
        X = self.vectorizer.fit_transform(texts)
        self.knn.fit(X, labels)
        self.train_texts = texts
        self.train_labels = labels

    def predict(self, ingredient: str):
        ingredient_clean = ingredient.strip().lower()

        # Direct lookup dulu
        if ingredient_clean in INGREDIENT_DATABASE:
            info = INGREDIENT_DATABASE[ingredient_clean]
            return {
                "bahan": ingredient,
                "bahan_clean": ingredient_clean,
                "status": info["status"],
                "keterangan": info["keterangan"],
                "confidence": 1.0,
                "metode": "lookup"
            }

        # E-number resolution
        if ingredient_clean.startswith('e') and ingredient_clean[1:].isdigit():
            resolved = E_NUMBER_MAP.get(ingredient_clean)
            if resolved:
                ingredient_clean = resolved
                if resolved in INGREDIENT_DATABASE:
                    info = INGREDIENT_DATABASE[resolved]
                    return {
                        "bahan": ingredient,
                        "bahan_clean": f"{ingredient} ({resolved})",
                        "status": info["status"],
                        "keterangan": info["keterangan"],
                        "confidence": 0.95,
                        "metode": "e-number"
                    }

        # KNN fallback
        X = self.vectorizer.transform([ingredient_clean])
        pred_label = self.knn.predict(X)[0]
        distances, indices = self.knn.kneighbors(X, n_neighbors=min(self.k, len(self.train_texts)))
        confidence = float(1 - distances[0][0]) if distances[0][0] < 1 else 0.3

        # Nearest neighbor info
        nearest = self.train_texts[indices[0][0]] if len(indices[0]) > 0 else "-"

        return {
            "bahan": ingredient,
            "bahan_clean": ingredient_clean,
            "status": self.LABEL_STATUS[pred_label],
            "keterangan": f"Klasifikasi KNN (mirip dengan '{nearest}')",
            "confidence": round(min(confidence, 0.85), 2),
            "metode": "knn"
        }


def determine_product_status(results: list) -> dict:
    """Tentukan status produk dari hasil klasifikasi semua bahan"""
    statuses = [r["status"] for r in results]
    haram_items = [r for r in results if r["status"] == "haram"]
    mushbooh_items = [r for r in results if r["status"] == "mushbooh"]

    if haram_items:
        return {
            "status": "haram",
            "alasan": f"Mengandung {len(haram_items)} bahan haram: " +
                      ", ".join(r["bahan_clean"] for r in haram_items)
        }
    elif mushbooh_items:
        return {
            "status": "mushbooh",
            "alasan": f"Mengandung {len(mushbooh_items)} bahan meragukan: " +
                      ", ".join(r["bahan_clean"] for r in mushbooh_items)
        }
    else:
        return {
            "status": "halal",
            "alasan": f"Semua {len(results)} bahan teridentifikasi halal"
        }
