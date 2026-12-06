import re
import numpy as np

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_PATTERN = re.compile(r"\s+")

_SLANGWORDS = {
    "abis": "habis", "bgt": "banget", "bkn": "bukan", "blm": "belum",
    "brp": "berapa", "bs": "bisa", "dgn": "dengan", "dmn": "di mana",
    "dp": "uang muka", "enggak": "tidak", "ga": "tidak", "gak": "tidak",
    "gk": "tidak", "gmn": "gimana", "hrg": "harga", "hrs": "harus",
    "jd": "jadi", "jg": "juga", "kl": "kalau", "klo": "kalau",
    "maks": "maksimal", "masi": "masih", "ngga": "tidak", "nggak": "tidak",
    "nyampe": "sampai", "org": "orang", "pake": "pakai", "pesen": "pesan",
    "pesenan": "pesanan", "pke": "pakai", "sampe": "sampai", "sdh": "sudah",
    "sm": "sama", "sy": "saya", "tdk": "tidak", "tgl": "tanggal",
    "tp": "tapi", "trf": "transfer", "udah": "sudah", "udh": "sudah",
    "utk": "untuk", "yg": "yang",
}


def preprocess_sentiment_text(text: str) -> str:
    normalized = _URL_PATTERN.sub(" ", text.lower().strip())
    normalized = _NON_ALNUM_PATTERN.sub(" ", normalized)
    normalized = _WHITESPACE_PATTERN.sub(" ", normalized).strip()
    return " ".join(_SLANGWORDS.get(word, word) for word in normalized.split())


POSITIF = {
    "enak", "lezat", "sedap", "nikmat", "gurih", "legit", "pas", "seimbang",
    "harum", "wangi", "segar", "fresh", "lembut", "empuk", "renyah", "garing",
    "lumer", "pulen", "fluffy", "moist", "crunchy", "creamy", "lembap",
    "mengembang", "matang", "nagih", "ketagihan", "suka", "favorit",
    "kesukaan", "mantap", "mantul", "juara", "istimewa", "spesial", "bagus",
    "baik", "oke", "ok", "puas", "memuaskan", "senang", "menyenangkan",
    "bahagia", "nyaman", "adem", "bersih", "rapi", "rapih", "ramah", "sopan",
    "sabar", "sigap", "responsif", "komunikatif", "membantu", "informatif",
    "jelas", "mudah", "praktis", "lancar", "cepat", "gercep", "gesit", "tepat",
    "sesuai", "lengkap", "akurat", "aman", "utuh", "kokoh", "mulus",
    "terjangkau", "murah", "hemat", "sepadan", "worth", "rekomendasi",
    "recommended", "rekomen", "langganan", "andalan", "maknyus", "maknyuss",
    "melimpah", "royal", "berlimpah", "merata", "cerah", "cantik", "menarik",
    "elegan", "konsisten", "profesional", "jempol", "berhasil", "terbantu",
    "awet", "terjaga", "telaten", "terbaik",
}

NEGATIF = {
    "basi", "bantat", "keras", "alot", "seret", "kering", "hambar", "tawar",
    "tengik", "apek", "kecut", "masam", "asam", "lembek", "benyek", "becek",
    "mentah", "gosong", "hangus", "pahit", "enek", "amis", "anyir", "langu",
    "berjamur", "jamuran", "berlendir", "kedaluwarsa", "kadaluarsa", "busuk",
    "bau", "apak", "remuk", "hancur", "penyek", "penyok", "rusak", "pecah",
    "bocor", "tumpah", "berantakan", "kempis", "tipis", "pelit", "kecewa",
    "mengecewakan", "kapok", "nyesel", "menyesal", "rugi", "buruk", "jelek",
    "parah", "zonk", "mahal", "kemahalan", "tekor", "ribet", "repot", "susah",
    "sulit", "membingungkan", "bingung", "keliru", "salah", "lama", "lambat",
    "lelet", "telat", "terlambat", "molor", "ngaret", "antri", "antre",
    "jutek", "ketus", "galak", "kasar", "cuek", "judes", "dimarahi", "kotor",
    "jorok", "pengap", "sempit", "gerah", "sumpek", "berdebu", "hilang",
    "kurang", "kekurangan", "kelewat", "kebanyakan", "kemanisan", "keasinan",
    "kematangan", "tertukar", "ketukar", "kelamaan", "dingin", "mengganggu",
    "kececer", "sisa", "mengecil", "menurun", "menempel", "lengket", "buyar",
    "berceceran", "ancur", "hampa", "berpasir", "mual",
}

FRASA_POSITIF = [
    "bakal balik", "pengen balik", "pasti balik", "beli lagi", "pesan lagi",
    "repeat order", "beli ulang", "pesan ulang", "lain kali pesan",
    "tepat waktu", "terima kasih", "terima kasih banyak", "terima kasih kak",
    "sesuai harapan", "sesuai permintaan", "sesuai catatan",
    "di luar dugaan enak", "bisa diandalkan", "masuk akal", "gampang dipesan",
    "ramah di kantong", "bikin nagih", "suka sekali", "tidak seret",
    "tidak bikin enek", "tidak terlalu manis", "tidak kemanisan",
    "tidak berlebihan", "bukan main enaknya", "bukan kaleng kaleng",
    "tidak ada masalah", "luar biasa", "cocok di lidah",
]

FRASA_NEGATIF = [
    "terlalu manis", "terlalu asin", "terlalu matang", "terlalu berminyak",
    "terlalu sedikit", "terlalu tebal", "terlalu banyak", "masih mentah",
    "belum matang", "salah kirim", "salah pesan", "salah hitung", "beda jauh",
    "tidak ada rasa", "kurang rasa", "kurang isian", "kurang isi",
    "kurang isiannya", "kurang matang", "belum siap", "tidak jelas",
    "sulit dihubungi", "tidak dibalas", "belum dibalas", "tidak ada kabar",
    "tidak ada harga", "tidak ada label", "tidak kebagian", "buang uang",
    "buang waktu", "ogah balik", "ogah beli", "sayang sekali", "cuma sedikit",
    "minyak berlebih",
]

FRASA = {}
for frasa in FRASA_POSITIF:
    FRASA[tuple(frasa.split())] = 1
for frasa in FRASA_NEGATIF:
    FRASA[tuple(frasa.split())] = -1

MAKS_PANJANG_FRASA = max(len(k) for k in FRASA)

NEGASI = {"tidak", "tak", "kurang", "belum", "bukan", "tanpa", "ogah", "jangan"}
PENGUAT = {"terlalu", "begitu", "cukup", "sangat", "seberapa", "agak", "pernah",
           "sama", "sekali", "bikin", "membuat", "ada", "yang"}
KONTRAS = {"tapi", "tetapi", "namun", "malah", "justru", "ternyata", "sayangnya", "cuman", "cuma"}


def sederhanakan_kata(kata: str) -> str:
    kata = re.sub(r"(.)\1{2,}", r"\1", kata)
    if len(kata) > 5 and kata.endswith("nya"):
        kata = kata[:-3]
    return kata


def hitung_satu_ulasan(teks_bersih: str) -> tuple:
    tokens = teks_bersih.split()
    semua_sinyal = []
    sinyal_setelah_kontras = []
    sudah_kontras = False
    balik_makna = False
    i = 0

    while i < len(tokens):
        kata = tokens[i]
        skor = 0
        langkah = 1

        batas = min(MAKS_PANJANG_FRASA, len(tokens) - i)
        for panjang in range(batas, 1, -1):
            calon_frasa = tuple(tokens[i : i + panjang])
            if calon_frasa in FRASA:
                skor = FRASA[calon_frasa]
                langkah = panjang
                break

        if skor == 0:
            if kata in KONTRAS:
                sudah_kontras = True
                sinyal_setelah_kontras.clear()
                balik_makna = False
            elif kata in NEGASI:
                if kata == "kurang" and (i + 1 == len(tokens) or tokens[i + 1] in {"banget", "sekali"}):
                    skor = -1
                else:
                    balik_makna = not balik_makna
            elif kata in PENGUAT:
                pass
            else:
                kata_dasar = sederhanakan_kata(kata)
                if kata_dasar in POSITIF:
                    skor = 1
                elif kata_dasar in NEGATIF:
                    skor = -1
                else:
                    balik_makna = False

        if skor != 0:
            if balik_makna:
                skor = -skor
            semua_sinyal.append(skor)
            if sudah_kontras:
                sinyal_setelah_kontras.append(skor)
            balik_makna = False

        i += langkah

    fitur_pos = np.log1p(semua_sinyal.count(1))
    fitur_neg = np.log1p(semua_sinyal.count(-1))
    polaritas_akhir = semua_sinyal[-1] if semua_sinyal else 0
    skor_kontras = sum(sinyal_setelah_kontras)

    return (fitur_pos, fitur_neg, polaritas_akhir, skor_kontras)


def hitung_fitur_kamus(daftar_ulasan):
    # Dipakai oleh FunctionTransformer di scikit-learn Pipeline.
    return np.asarray([hitung_satu_ulasan(teks) for teks in daftar_ulasan], dtype=float)
