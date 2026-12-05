import logging
import re
from typing import Dict, Optional, Tuple
import joblib
from app.core.config import settings


INTENT_CLASSES = [
    "tanya_produk",
    "rekomendasi_paket",
    "aturan_pemesanan",
    "keluhan",
    "out_of_scope",
]

GREETING_PATTERN = re.compile(
    r"^(halo+|hallo+|hai+|hi+|p+|permisi|assalamualaikum|assalamu'alaikum|"
    r"selamat\s+(pagi|siang|sore|malam)|pagi|siang|sore|malam)"
    r"(?:\s+(?:kak|ka|min|admin|dimodali|bu|ibu|mbak|mba|mas))?[\s!.,?]*$",
    re.IGNORECASE,
)

THANK_YOU_PATTERN = re.compile(
    r"^(?:terima\s*kasih|terimakasih|makasih|makasi|tengkyu|thank\s*you|thanks|tq)"
    r"(?:\s+(?:banyak|banget|bgt|ya|yah|sebelumnya|infonya|kak|ka|min|admin|dimodali|bu|ibu|mbak|mba|mas))*[\s!.,?]*$",
    re.IGNORECASE,
)

# Guard vocabularies for pure praise detection and explicit recommendation recovery
_FOOD_PRAISE_WORDS = {
    "enak", "lezat", "nikmat", "sedap", "nagih", "ketagihan",
    "lembut", "empuk", "wuenak", "uenak", "endul", "yummy", "delicious",
}
_GENERAL_PRAISE_WORDS = {
    "mantap", "mantul", "puas", "suka", "memuaskan", "recommended",
    "rekomen", "rekomended", "juara", "terbaik", "bagus", "keren",
    "fresh", "renyah", "lumer", "gurih", "wangi", "top",
}
_BAKERY_CONTEXT_WORDS = {
    "roti", "rotinya", "kue", "kuenya", "bolen", "bolennya",
    "karipap", "karipapnya", "donat", "donatnya", "pizza", "pizzanya",
    "brownies", "cake", "soes", "pastel", "lemper", "risoles",
    "snack", "snackbox", "dimodali", "pelayanan", "pelayanannya",
    "admin", "adminnya", "toko", "tokonya", "rasa", "rasanya",
    "tekstur", "teksturnya", "isian", "isiannya", "topping", "kemasan",
    "pesanan", "pesanannya", "mille", "crepes", "marmer", "ketan",
    "garlic", "piscok", "kletikan", "jajanan", "produk", "produknya",
    "menu", "menunya", "paket", "paketnya", "box", "dus",
}
_REQUEST_OR_QUESTION_WORDS = {
    "apa", "berapa", "gimana", "bagaimana", "dimana", "kapan", "mana",
    "siapa", "kenapa", "mengapa", "rekomendasi", "rekomendasikan",
    "saran", "sarankan", "pilihkan", "pilih", "pilihan", "budget",
    "harga", "pesan", "beli", "po", "ready", "stok", "jual", "tahan",
    "cara", "daftar", "katalog", "bisa", "ada", "mau", "cari", "butuh",
    "tolong", "minta", "kasih", "info", "tanya", "syarat", "aturan",
    "jadwal", "alamat", "lokasi", "buka", "tutup", "bayar", "uang",
    "transfer", "qris", "ongkir", "gosend", "ambil", "kirim",
    "resep", "kalori", "gizi", "enaknya", "bagusnya", "mending",
}
_NEGATION_OR_COMPLAINT_WORDS = {
    "tidak", "tak", "bukan", "jangan", "belum", "kurang", "tapi",
    "tetapi", "namun", "cuma", "cuman", "sayang", "sayangnya", "agak",
    "kecewa", "komplain", "keluhan", "kendala", "masalah", "rusak",
    "penyok", "gosong", "keras", "alot", "basi", "asam", "pahit",
    "hambar", "asin", "bantat", "bau", "telat", "terlambat", "lama",
    "salah", "kosong", "hilang", "tertukar", "nempel", "sobek",
    "rambut", "plastik", "beku", "mentah", "lengket", "kering",
    "mahal", "jelek", "parah", "buruk", "payah", "aneh", "bocor",
    "hancur", "remuk", "gepeng", "kotor", "tumpah", "pecah",
}
_RECOMMENDATION_TRIGGER_WORDS = {
    "rekomendasi", "rekomendasikan", "saran", "sarankan",
    "pilihkan", "enaknya", "bagusnya", "mending",
}

SLANGWORDS = {
    "brp": "berapa", "hrg": "harga", "yg": "yang", "dgn": "dengan",
    "utk": "untuk", "bs": "bisa", "gk": "tidak", "ga": "tidak",
    "gak": "tidak", "nggak": "tidak", "blm": "belum", "udh": "sudah",
    "sdh": "sudah", "masi": "masih", "abis": "habis", "bgt": "banget",
    "maks": "maksimal", "tgl": "tanggal", "trf": "transfer", "jd": "jadi",
    "hrs": "harus", "org": "orang", "gmn": "gimana", "dmn": "dimana",
    "klo": "kalau", "kl": "kalau", "pesen": "pesan", "tp": "tapi",
    "sm": "sama", "sy": "saya", "bkn": "bukan", "pke": "pakai",
    "pake": "pakai", "pesenan": "pesanan", "dp": "uang muka",
}

AMBIGUOUS_INPUTS = {
    "pesan", "roti", "mau",
    "beli", "ada", "bisa",
    "produk", "tanya", "info",
    "kue", "menu", "harga",
    "snack", "paket", "po",
    "iya", "ya", "ok", "oke", "siap", "baik", "tidak",
    "kak", "ka", "min", "admin", "dimodali",
}

logger = logging.getLogger(__name__)


class IntentService:
    def __init__(self) -> None:
        self.vectorizer = None
        self.classifier = None
        self.is_ready = False
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        model_dir = settings.resolved_model_dir
        vec_path = model_dir / "tfidf_vectorizer.pkl"
        clf_path = model_dir / "intent_classifier.pkl"

        try:
            if vec_path.exists() and clf_path.exists():
                self.vectorizer = joblib.load(vec_path)
                self.classifier = joblib.load(clf_path)
                if set(self.classifier.classes_) != set(INTENT_CLASSES):
                    raise ValueError("Kelas model tidak sesuai")

                self.is_ready = True
                logger.info("Model berhasil dimuat")
            else:
                raise FileNotFoundError("File model tidak ditemukan!")

        except Exception:
            self.classifier = None
            self.vectorizer = None
            self.is_ready = False
            logger.exception("Gagal memuat model dan vectorizer")

    def is_greeting(self, text: str) -> bool:
        return bool(GREETING_PATTERN.match(text.strip()))

    def is_thank_you(self, text: str) -> bool:
        """Detect pure thank-you closing messages without calling LLM."""
        return bool(THANK_YOU_PATTERN.match(text.strip()))

    def is_praise(self, text: str) -> bool:
        """Detect pure positive customer praise/testimonials (0 token) so they are not misrouted to 'keluhan'."""
        raw = text.strip()
        if not raw or "?" in raw:
            return False

        clean = self._preprocess(raw)
        words = clean.split()
        if not words or len(words) > 20:
            return False

        word_set = set(words)
        if word_set & _NEGATION_OR_COMPLAINT_WORDS:
            return False
        if word_set & _REQUEST_OR_QUESTION_WORDS:
            return False

        has_food_praise = bool(word_set & _FOOD_PRAISE_WORDS)
        has_general_praise = bool(word_set & _GENERAL_PRAISE_WORDS)
        has_bakery_ctx = bool(word_set & _BAKERY_CONTEXT_WORDS)

        if has_food_praise and (has_bakery_ctx or len(words) <= 5):
            return True
        if has_general_praise and has_bakery_ctx:
            return True
        return False

    def is_explicit_recommendation_request(self, text: str) -> bool:
        """Detect explicit positive recommendation requests about DimoDali bakery items."""
        clean = self._preprocess(text)
        words = set(clean.split())
        if not words:
            return False
        if words & _NEGATION_OR_COMPLAINT_WORDS:
            return False
        return bool(words & _RECOMMENDATION_TRIGGER_WORDS) and bool(words & _BAKERY_CONTEXT_WORDS)

    def get_ambiguous_topic(self, text: str) -> Optional[str]:
        """Return normalized ambiguous word (or '' if blank after cleaning), else None."""
        clean = self._preprocess(text)
        if not clean or clean in AMBIGUOUS_INPUTS:
            return clean
        return None

    def is_ambiguous(self, text: str) -> bool:
        return self.get_ambiguous_topic(text) is not None

    def _preprocess(self, text: str) -> str:
        text = str(text).lower().strip()
        text = re.sub(r"\bh-(\d+)\b", r"h\1", text)
        text = re.sub(r"\b(\d+)\s*(rb|k)\b", r"\1 ribu", text)
        text = re.sub(r"\b(\d+)\s*jt\b", r"\1 juta", text)
        text = re.sub(r"[^a-z0-9\s]", " ", text)

        return " ".join(SLANGWORDS.get(word, word) for word in text.split())

    def predict(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        if not self.is_ready:
            raise RuntimeError("Model Intent belum siap")

        clean_text = self._preprocess(text)

        vec = self.vectorizer.transform([clean_text])
        probs = self.classifier.predict_proba(vec)[0]
        classes = list(self.classifier.classes_)
        prob_map = {cls: float(p) for cls, p in zip(classes, probs)}
        best_intent = max(prob_map, key=prob_map.get)
        confidence = round(prob_map[best_intent], 4)
        rounded_prob_map = {cls: round(p, 4) for cls, p in prob_map.items()}

        return best_intent, confidence, rounded_prob_map


intent_service = IntentService()
