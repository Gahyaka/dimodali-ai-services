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
    "• Lokasi Toko: Sidomulyo, Sendangrejo, Kec. Minggir, Kab. Sleman, DIY.\n"
    "• Jam Operasional: Setiap hari pukul 07.00 – 19.00 WIB.\n"
    "• Aturan Pre-Order (PO): Minimal pemesanan H-1 sebelum jadwal pengambilan, "
    "dengan uang muka (DP) 50% untuk konfirmasi produksi.\n"
    "• Pembayaran: Tunai di toko, QRIS, atau transfer bank.\n"
    "Silakan pilih menu di katalog atau racik paket di Custom Snack Box Builder ya Kak!"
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
                    "pizza mini, atau paket snack box hari ini?"
                ),
                detected_intent="greeting",
                confidence=1.0,
                sources=[],
                action=None,
            ),
        )

    # 2. Deteksi ucapan terima kasih (0 Token)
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
    intent, confidence, _ = intent_service.predict(user_msg)

    # 5. Confidence Threshold < 0.60 (Fallback Klarifikasi)
    if confidence < 0.60:
        return _build_clarification_response(
            detected_intent="low_confidence_fallback",
            confidence=confidence,
        )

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