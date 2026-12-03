import logging
from pathlib import Path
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
    r"(?:\s+(?:kak|ka|min|admin|dimodali))?[\s!.,?]*$",
    re.IGNORECASE,
)

THANK_YOU_PATTERN = re.compile(
    r"^(?:terima\s*kasih|terimakasih|makasih|makasi|tengkyu|thank\s*you|thanks|tq)"
    r"(?:\s+(?:banyak|banget|bgt|ya|yah|sebelumnya|infonya|kak|ka|min|admin|dimodali))*[\s!.,?]*$",
    re.IGNORECASE,
)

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
        base_dir = Path(__file__).resolve().parent.parent.parent

        model_dir = (base_dir / settings.MODEL_DIR).resolve()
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
