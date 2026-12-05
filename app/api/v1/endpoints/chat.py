from urllib.parse import quote
from fastapi import APIRouter, Depends, HTTPException, status
from app.api.v1.endpoints.intent import ensure_intent_model_ready
from app.core.config import settings
from app.core.security import verify_internal_api_key
from app.schemas.chat_schema import ChatAction, ChatData, ChatRequest, StandardResponse
from app.services.intent_service import intent_service
from app.services.rag_service import rag_service

router = APIRouter()

STATIC_FAQ_ATURAN_PO = (
    "Berikut ketentuan pemesanan di Toko Roti DimoDali Kak:\n"
    "• Lokasi Toko: Sidomulyo, Sendangrejo, Kec. Minggir, Kab. Sleman, DIY (saat ini hanya 1 lokasi, belum ada cabang).\n"
    "• Jam Operasional: Setiap hari (Senin – Minggu) pukul 07.00 – 19.00 WIB.\n"
    "• Aturan Pre-Order (PO):\n"
    "  - Snack Box: Minimal pemesanan 20 box, PO minimal H-3 sebelum jadwal pengambilan (Paket Standar mulai Rp10.000/box atau Custom + Dus Rp1.000/box).\n"
    "  - Roti Besar / Box Hantaran: Tanpa minimal order (mulai 1 item/box), PO minimal H-1 sebelum jadwal pengambilan.\n"
    "• Ketentuan DP: Wajib uang muka (DP) 50% khusus total transaksi >= Rp1.000.000.\n"
    "• Pembayaran & Pengambilan: Tunai di toko, QRIS, atau transfer bank. Pengambilan lewat Self Pick-Up di toko atau kurir instan (GoSend/GrabExpress) dipesan mandiri.\n"
    "Silakan pilih menu di katalog atau racik paket di Custom Snack Box Builder, lalu klik Pesan via WhatsApp untuk konfirmasi dengan Admin ya Kak!"
)


def _build_wa_redirect(prefill_text: str) -> ChatAction:
    encoded = quote(prefill_text)
    return ChatAction(
        type="wa_redirect",
        url=f"https://wa.me/{settings.WHATSAPP_ADMIN_NUMBER}?text={encoded}",
    )


CLARIFICATION_REPLY = (
    "Maaf Kak, pesan tersebut masih kurang jelas atau belum lengkap. "
    "Mohon diulangi dengan pertanyaan yang lebih spesifik ya, misalnya:\n"
    "• Menu & harga produk: \"Harga bolen pisang coklat keju berapa?\" atau \"Varian roti manis apa saja?\"\n"
    "• Paket snack box: \"Rekomendasi paket snack box budget 10rb untuk pengajian\"\n"
    "• Aturan pesan & PO: \"Jam buka toko dan minimal PO H-berapa?\""
)

_AMBIGUOUS_TOPIC_HINTS = {
    "harga": (
        "menanyakan harga satuan/box produk tertentu atau paket snack box "
        "(contoh: \"Harga bolen pisang coklat keju berapa?\" atau \"Paket snack box mulai harga berapa?\")"
    ),
    "menu": (
        "melihat daftar varian menu roti/kue atau menanyakan harga produk tertentu "
        "(contoh: \"Varian bolen atau roti manis apa saja yang tersedia?\")"
    ),
    "produk": (
        "menanyakan detail varian, harga, atau daya tahan produk DimoDali "
        "(contoh: \"Varian donat apa saja dan tahan berapa hari?\")"
    ),
    "roti": (
        "menanyakan pilihan rasa, harga, atau ketersediaan roti di DimoDali "
        "(contoh: \"Roti manis ada rasa apa saja dan harganya berapa?\")"
    ),
    "kue": (
        "menanyakan pilihan kue, karipap, bolen, atau jajanan basah DimoDali "
        "(contoh: \"Pilihan jajanan basah dan kue di DimoDali apa saja?\")"
    ),
    "paket": (
        "mencari rekomendasi paket snack box sesuai budget/acara "
        "(contoh: \"Rekomendasi paket snack box budget 12 ribu untuk 30 orang\")"
    ),
    "snack": (
        "mencari saran isian snack box atau ketentuan minimal pesanannya "
        "(contoh: \"Minimal pesan snack box berapa box dan budget 10rb dapat apa?\")"
    ),
    "po": (
        "menanyakan ketentuan Pre-Order (PO), DP, atau waktu pengambilan "
        "(contoh: \"Minimal PO H-berapa dan ketentuan DP berapa persen?\")"
    ),
    "pesan": (
        "menanyakan cara pemesanan produk/snack box atau ketentuan Pre-Order "
        "(contoh: \"Cara pesan lewat WhatsApp dan minimal PO H-berapa?\")"
    ),
    "beli": (
        "menanyakan cara pembelian langsung di toko maupun pemesanan lewat WhatsApp "
        "(contoh: \"Bisa beli langsung di toko atau harus PO dulu?\")"
    ),
}


def _build_ambiguous_reply(topic_key: str) -> str:
    """Build a self-contained rephrase request for single-word or symbol-only inputs."""
    hint = _AMBIGUOUS_TOPIC_HINTS.get(topic_key)
    if hint:
        return (
            f"Maaf Kak, pesan tersebut masih kurang lengkap. Mohon diulangi dengan kalimat yang lebih jelas, "
            f"misalnya apakah Kakak ingin {hint}?"
        )
    return CLARIFICATION_REPLY


def _build_clarification_response(
    detected_intent: str,
    confidence: float,
    reply: str = CLARIFICATION_REPLY,
) -> StandardResponse[ChatData]:
    """Build polite self-contained clarification payload without redirecting to WhatsApp."""
    return StandardResponse(
        status_code=200,
        message="Chat response generated successfully",
        data=ChatData(
            reply=reply,
            detected_intent=detected_intent,
            confidence=confidence,
            sources=[],
            action=None,
        ),
    )


@router.post(
    "/chat",
    response_model=StandardResponse[ChatData],
    dependencies=[Depends(verify_internal_api_key)],
    tags=["Chatbot RAG Assistant"],
)
async def chat_assistant(payload: ChatRequest):
    user_msg = payload.message.strip()

    # 1. Pre-processing Sapaan via Regex (0 Token)
    if intent_service.is_greeting(user_msg):
        return StandardResponse(
            status_code=200,
            message="Chat response generated successfully",
            data=ChatData(
                reply=(
                    "Halo! Selamat datang di Toko Roti DimoDali. "
                    "Ada yang bisa kami bantu seputar varian roti manis, bolen pisang, "
                    "karipap, pizza, atau paket snack box hari ini?"
                ),
                detected_intent="greeting",
                confidence=1.0,
                sources=[],
                action=None,
            ),
        )

    # 2. Deteksi ucapan terima kasih atau pujian/testimoni positif murni (0 Token)
    if intent_service.is_thank_you(user_msg):
        return StandardResponse(
            status_code=200,
            message="Chat response generated successfully",
            data=ChatData(
                reply=(
                    "Sama-sama Kak! Senang bisa membantu. "
                    "Jika nanti ingin menanyakan menu roti, paket snack box, atau pemesanan di Toko Roti DimoDali lagi, "
                    "silakan chat kapan saja ya!"
                ),
                detected_intent="thank_you",
                confidence=1.0,
                sources=[],
                action=None,
            ),
        )

    if intent_service.is_praise(user_msg):
        return StandardResponse(
            status_code=200,
            message="Chat response generated successfully",
            data=ChatData(
                reply=(
                    "Terima kasih banyak atas pujiannya Kak! Senang sekali mendengar produk DimoDali cocok di lidah Kakak. "
                    "Kalau berkenan, Kakak juga bisa membagikan ulasannya di halaman Testimoni website kami. "
                    "Ada menu roti atau paket snack box lain yang ingin ditanyakan hari ini?"
                ),
                detected_intent="thank_you",
                confidence=1.0,
                sources=[],
                action=None,
            ),
        )

    # 3. Deteksi input tunggal ambigu / simbol saja (0 token, hindari false positive .pkl)
    ambiguous_topic = intent_service.get_ambiguous_topic(user_msg)
    if ambiguous_topic is not None:
        return _build_clarification_response(
            detected_intent="ambiguous_clarification",
            confidence=0.0,
            reply=_build_ambiguous_reply(ambiguous_topic),
        )

    # 4. Klasifikasi 5 Intent
    ensure_intent_model_ready()
    intent, confidence, probabilities = intent_service.predict(user_msg)

    # 5. Confidence Threshold < 0.60 dengan recovery terbatas untuk split intent RAG
    if confidence < 0.60:
        oos_prob = probabilities.get("out_of_scope", 0.0)
        rag_prob_sum = probabilities.get("tanya_produk", 0.0) + probabilities.get("rekomendasi_paket", 0.0)
        product_order_sum = probabilities.get("tanya_produk", 0.0) + probabilities.get("aturan_pemesanan", 0.0)

        recovered_intent = None
        if intent in {"tanya_produk", "rekomendasi_paket"} and rag_prob_sum >= 0.70 and oos_prob < 0.20:
            recovered_intent = intent
        elif intent == "tanya_produk" and product_order_sum >= 0.80 and oos_prob < 0.15:
            recovered_intent = "tanya_produk"
        elif (
            intent in {"tanya_produk", "rekomendasi_paket"}
            and confidence >= 0.50
            and oos_prob < 0.15
            and intent_service.is_explicit_recommendation_request(user_msg)
        ):
            recovered_intent = "rekomendasi_paket"

        if recovered_intent is None:
            return _build_clarification_response(
                detected_intent="low_confidence_fallback",
                confidence=confidence,
            )
        intent = recovered_intent

    # 6. Downstream Intent Routing
    if intent == "aturan_pemesanan":
        return StandardResponse(
            status_code=200,
            message="Chat response generated successfully",
            data=ChatData(
                reply=STATIC_FAQ_ATURAN_PO,
                detected_intent=intent,
                confidence=confidence,
                sources=[],
                action=None,
            ),
        )

    if intent == "keluhan":
        return StandardResponse(
            status_code=200,
            message="Chat response generated successfully",
            data=ChatData(
                reply=(
                    "Mohon maaf atas ketidaknyamanan yang Kakak alami. "
                    "Agar kendala pesanan dapat segera ditangani langsung oleh pemilik toko, "
                    "silakan klik tombol di bawah untuk terhubung ke WhatsApp Admin DimoDali."
                ),
                detected_intent=intent,
                confidence=confidence,
                sources=[],
                action=_build_wa_redirect("Halo Admin DimoDali, saya ingin menyampaikan kendala terkait pesanan saya."),
            ),
        )

    if intent == "out_of_scope":
        return StandardResponse(
            status_code=200,
            message="Chat response generated successfully",
            data=ChatData(
                reply=(
                    "Maaf Kak, saya tidak dapat menjawab pertanyaan tersebut karena asisten virtual ini "
                    "hanya melayani informasi seputar produk roti, kue, paket snack box, dan pemesanan di Toko Roti DimoDali. "
                    "Namun jika ada pertanyaan lebih lanjut seputar produk, pesanan khusus, atau UMKM Toko Roti DimoDali, "
                    "silakan hubungi Admin kami lewat WhatsApp di bawah ya Kak."
                ),
                detected_intent=intent,
                confidence=confidence,
                sources=[],
                action=_build_wa_redirect("Halo Admin DimoDali, saya ingin bertanya."),
            ),
        )

    # 7. RAG Pipeline untuk intent 'tanya_produk' dan 'rekomendasi_paket'
    try:
        history_dicts = [h.model_dump() for h in payload.history]
        reply_text, sources = rag_service.generate_rag_reply(
            message=user_msg,
            intent=intent,
            history=history_dicts,
        )
        return StandardResponse(
            status_code=200,
            message="Chat response generated successfully",
            data=ChatData(
                reply=reply_text,
                detected_intent=intent,
                confidence=confidence,
                sources=sources,
                action=None,
            ),
        )
    except Exception as exc:
        error_msg = str(exc)
        if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "code": "GEMINI_RATE_LIMIT",
                    "message": "Kuota API LLM sedang padat, silakan coba sesaat lagi.",
                    "details": None,
                },
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "LLM_SERVICE_UNAVAILABLE",
                "message": "Layanan AI generatif sedang tidak dapat dihubungi.",
                "details": None,
            },
        ) from exc