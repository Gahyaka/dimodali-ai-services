"""Build or rebuild the local ChromaDB vector store from menu_catalog.json (v1.2).

Usage:
    python scripts/build_vector_store.py
    python scripts/build_vector_store.py --no-reset
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.config import Settings as ChromaSettings
from chromadb.utils import embedding_functions
from google import genai
from google.genai import types

# Ensure repository root is importable when executed directly as a script.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)
logger = logging.getLogger(__name__)


def _format_idr(amount: int) -> str:
    return f"Rp{amount:,}".replace(",", ".")


class GeminiEmbeddingFunction(EmbeddingFunction[Documents]):
    """Lightweight ChromaDB embedding function backed by Google Gemini API.

    Saves ~200 MB RAM on Render free-tier (no local ONNX runtime/model download)
    and provides strong multilingual Indonesian semantic retrieval.
    """

    def __init__(self, api_key: str, model_name: str = "gemini-embedding-001") -> None:
        self._client = genai.Client(api_key=api_key)
        self._model_name = model_name

    def __call__(self, input: Documents) -> Embeddings:
        texts = [str(t) for t in input]
        if not texts:
            return []
        response = self._client.models.embed_content(
            model=self._model_name,
            contents=texts,
            config=types.EmbedContentConfig(output_dimensionality=768),
        )
        return [list(emb.values) for emb in response.embeddings]


def get_embedding_function() -> EmbeddingFunction[Documents]:
    """Return GeminiEmbeddingFunction when GEMINI_API_KEY is configured, else local default."""
    if settings.GEMINI_API_KEY and "your_" not in settings.GEMINI_API_KEY:
        return GeminiEmbeddingFunction(
            api_key=settings.GEMINI_API_KEY,
            model_name=settings.GEMINI_EMBEDDING_MODEL,
        )
    logger.warning(
        "GEMINI_API_KEY belum diset; menggunakan DefaultEmbeddingFunction lokal ChromaDB."
    )
    return embedding_functions.DefaultEmbeddingFunction()


def _build_product_document(item: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    item_id = str(item["item_id"])
    name = str(item["name"])
    category = str(item.get("category", "Lainnya"))
    variants = item.get("variants") or []
    unit_label = str(item.get("unit_label", "pcs"))
    price_unit = int(item.get("price_per_unit", 0))
    price_box = item.get("price_per_box")
    box_qty = int(item.get("box_quantity", 1))
    shelf_life = str(item.get("shelf_life", "-"))
    min_order_po = int(item.get("min_order_po", 1))
    po_days = int(item.get("po_days", 1))
    is_available = bool(item.get("is_available", True))
    is_snackbox_eligible = bool(item.get("is_snackbox_eligible", False))
    is_best_seller = bool(item.get("is_best_seller", False))
    is_standard_package = item_id.startswith("SBX-") or category.lower() == "paket snack box"
    tags = item.get("tags") or []
    description = str(item.get("description", ""))
    package_items = item.get("package_items") or []

    lines: List[str] = [
        f"Produk: {name} (ID: {item_id})",
        f"Kategori: {category}",
        f"Harga satuan: {_format_idr(price_unit)} per {unit_label}",
    ]

    if price_box is not None:
        lines.append(f"Harga per box: {_format_idr(int(price_box))} (isi {box_qty} {unit_label})")
    elif box_qty > 1:
        lines.append(f"Isi kemasan: {box_qty} pcs per {unit_label}")

    if variants:
        lines.append(f"Varian rasa/pilihan: {', '.join(str(v) for v in variants)}")

    if package_items:
        rincian = "; ".join(
            f"{pi['qty']}x {pi['name']} ({_format_idr(int(pi['price']))})"
            for pi in package_items
        )
        lines.append(f"Rincian isi paket: {rincian}")

    lines.extend(
        [
            f"Daya tahan simpan: {shelf_life}",
            f"Minimal order PO: {min_order_po} {unit_label} (PO minimal H-{po_days})",
            f"Cocok untuk isian Custom Snack Box: {'Ya' if is_snackbox_eligible else 'Tidak'}",
            f"Status best seller / produk unggulan: {'Ya' if is_best_seller else 'Tidak'}",
            f"Ketersediaan: {'Tersedia' if is_available else 'Tidak tersedia sementara'}",
            f"Deskripsi: {description}",
        ]
    )
    if tags:
        lines.append(f"Kata kunci: {', '.join(str(t) for t in tags)}")

    metadata: Dict[str, Any] = {
        "doc_type": "product",
        "item_id": item_id,
        "name": name,
        "category": category,
        "unit_label": unit_label,
        "price_per_unit": price_unit,
        "price_per_box": int(price_box) if price_box is not None else -1,
        "box_quantity": box_qty,
        "min_order_po": min_order_po,
        "po_days": po_days,
        "is_available": is_available,
        "is_snackbox_eligible": is_snackbox_eligible,
        "is_best_seller": is_best_seller,
        "is_standard_package": is_standard_package,
    }
    return item_id, "\n".join(lines), metadata


def _build_store_info_document(store_name: str, store_info: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    peak_hours = "; ".join(store_info.get("peak_hours", []))
    payments = ", ".join(store_info.get("payment_methods", []))
    fulfillment = "; ".join(store_info.get("fulfillment_methods", []))
    heroes = ", ".join(store_info.get("hero_products", []))

    doc_text = "\n".join(
        [
            f"Informasi Toko: {store_name}",
            f"Alamat lengkap: {store_info.get('address', '-')}",
            f"Google Maps: {store_info.get('google_maps_url', '-')}",
            f"Instagram resmi: {store_info.get('instagram_url', '-')}",
            f"Jam operasional: {store_info.get('operating_hours', '-')}",
            f"Hari ramai: {store_info.get('peak_days', '-')}",
            f"Jam ramai (peak hours): {peak_hours}",
            f"Metode pembayaran: {payments}",
            f"Pengambilan / pengiriman: {fulfillment}",
            f"Produk unggulan (Hero Products / Best Seller): {heroes}",
        ]
    )
    metadata = {
        "doc_type": "store_info",
        "item_id": "INFO-STORE",
        "name": f"Profil & Operasional {store_name}",
        "category": "Informasi Toko",
        "is_snackbox_eligible": False,
        "is_standard_package": False,
        "is_best_seller": False,
    }
    return "INFO-STORE", doc_text, metadata


def _build_order_rule_documents(order_rules: Dict[str, Any]) -> List[Tuple[str, str, Dict[str, Any]]]:
    docs: List[Tuple[str, str, Dict[str, Any]]] = []

    general = order_rules.get("general_po_rules", {})
    if general:
        text = "\n".join(
            [
                "Aturan Umum Pemesanan & Pre-Order (PO) Toko Roti DimoDali:",
                f"- Batas waktu PO: {general.get('standard_po_lead_time', '-')}",
                f"- Ketentuan DP: {general.get('dp_requirement', '-')}",
                f"- Alur pemesanan: {general.get('order_channel', '-')}",
            ]
        )
        docs.append(
            (
                "RULE-GENERAL",
                text,
                {
                    "doc_type": "order_rules",
                    "item_id": "RULE-GENERAL",
                    "name": "Aturan Umum Pre-Order & DP",
                    "category": "Aturan Pemesanan",
                    "is_snackbox_eligible": False,
                    "is_standard_package": False,
                    "is_best_seller": False,
                },
            )
        )

    sb = order_rules.get("snack_box", {})
    if sb:
        pricing = sb.get("pricing_schemes", {})
        packages = sb.get("packages_10k", {})
        pkg_lines = [
            f"  * {pkg_name.replace('_', ' ')}: {', '.join(items)}"
            for pkg_name, items in packages.items()
        ]
        text = "\n".join(
            [
                f"Aturan Pemesanan {sb.get('category_title', 'Snack Box')}:",
                f"- Peruntukan: {sb.get('peruntukan', '-')}",
                f"- Isi & kemasan: {sb.get('isi_dan_kemasan', '-')}",
                f"- Biaya dus snack: {_format_idr(int(sb.get('box_packaging_fee', 1000)))} per box",
                f"- Minimal pemesanan: {sb.get('min_order', 20)} box",
                f"- Batas waktu PO: {sb.get('po_deadline', 'Minimal H-3')}",
                f"- Paket standar: {pricing.get('standard_package', '-')}",
                f"- Paket custom: {pricing.get('custom_package', '-')}",
                "- Pilihan Paket Standar Rp10.000/box:",
                *pkg_lines,
            ]
        )
        docs.append(
            (
                "RULE-SNACKBOX",
                text,
                {
                    "doc_type": "order_rules",
                    "item_id": "RULE-SNACKBOX",
                    "name": "Aturan & Paket Snack Box DimoDali",
                    "category": "Aturan Pemesanan",
                    "is_snackbox_eligible": False,
                    "is_standard_package": True,
                    "is_best_seller": False,
                },
            )
        )

    roti_besar = order_rules.get("roti_besar_dan_box", {})
    if roti_besar:
        text = "\n".join(
            [
                f"Aturan Pemesanan {roti_besar.get('category_title', 'Roti Besar / Box Hantaran')}:",
                f"- Peruntukan: {roti_besar.get('peruntukan', '-')}",
                f"- Isi & kemasan: {roti_besar.get('isi_dan_kemasan', '-')}",
                f"- Minimal order: {roti_besar.get('min_order_notes', 'Minimal 1 item/box')}",
                f"- Batas waktu PO: {roti_besar.get('po_deadline', 'Minimal H-1')}",
                f"- Skema harga: {roti_besar.get('pricing_scheme', '-')}",
            ]
        )
        docs.append(
            (
                "RULE-ROTIBESAR",
                text,
                {
                    "doc_type": "order_rules",
                    "item_id": "RULE-ROTIBESAR",
                    "name": "Aturan Roti Besar & Box Hantaran",
                    "category": "Aturan Pemesanan",
                    "is_snackbox_eligible": False,
                    "is_standard_package": False,
                    "is_best_seller": False,
                },
            )
        )

    return docs


def build_vector_store(
    catalog_path: str | Path | None = None,
    chroma_path: str | Path | None = None,
    collection_name: str | None = None,
    reset: bool = True,
) -> int:
    """Index menu_catalog.json into local persistent ChromaDB.

    Returns the total number of documents stored in the collection.
    """
    resolved_catalog = Path(catalog_path or settings.CATALOG_PATH)
    if not resolved_catalog.is_absolute():
        resolved_catalog = (REPO_ROOT / resolved_catalog).resolve()

    resolved_chroma = Path(chroma_path or settings.CHROMA_DB_PATH)
    if not resolved_chroma.is_absolute():
        resolved_chroma = (REPO_ROOT / resolved_chroma).resolve()

    target_collection = collection_name or settings.CHROMA_COLLECTION_NAME

    if not resolved_catalog.exists():
        raise FileNotFoundError(f"File katalog tidak ditemukan: {resolved_catalog}")

    with resolved_catalog.open("r", encoding="utf-8") as f:
        data = json.load(f)

    store_name = str(data.get("store_name", "Toko Roti DimoDali"))
    catalog_items = data.get("catalog", [])
    store_info = data.get("store_info", {})
    order_rules = data.get("order_rules", {})

    ids: List[str] = []
    documents: List[str] = []
    metadatas: List[Dict[str, Any]] = []

    for item in catalog_items:
        doc_id, doc_text, meta = _build_product_document(item)
        ids.append(doc_id)
        documents.append(doc_text)
        metadatas.append(meta)

    if store_info:
        doc_id, doc_text, meta = _build_store_info_document(store_name, store_info)
        ids.append(doc_id)
        documents.append(doc_text)
        metadatas.append(meta)

    for doc_id, doc_text, meta in _build_order_rule_documents(order_rules):
        ids.append(doc_id)
        documents.append(doc_text)
        metadatas.append(meta)

    os.makedirs(resolved_chroma, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(resolved_chroma),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    ef = get_embedding_function()

    if reset:
        existing_names = [
            c if isinstance(c, str) else getattr(c, "name", str(c))
            for c in client.list_collections()
        ]
        if target_collection in existing_names:
            client.delete_collection(name=target_collection)
            logger.info("Koleksi lama '%s' dihapus untuk indexing ulang.", target_collection)

    collection = client.get_or_create_collection(
        name=target_collection,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    total_count = collection.count()
    logger.info(
        "Indexing ChromaDB selesai: %d dokumen tersimpan (%d produk, %d info toko, %d aturan PO) di %s",
        total_count,
        len(catalog_items),
        1 if store_info else 0,
        len(_build_order_rule_documents(order_rules)),
        resolved_chroma,
    )
    return total_count


def _run_sanity_check(chroma_path: Path, collection_name: str) -> None:
    client = chromadb.PersistentClient(
        path=str(chroma_path),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    ef = get_embedding_function()
    collection = client.get_collection(name=collection_name, embedding_function=ef)

    sample_queries = [
        "harga bolen pisang coklat keju berapa?",
        "rekomendasi paket snack box 10 ribu untuk arisan",
    ]
    for query in sample_queries:
        res = collection.query(query_texts=[query], n_results=3)
        top_items = [
            f"{m.get('item_id')} ({m.get('name')})"
            for m in res.get("metadatas", [[]])[0]
        ]
        logger.info("Sanity check '%s' -> %s", query, top_items)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ChromaDB vector store for DimoDali RAG.")
    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="Upsert without deleting existing collection first.",
    )
    parser.add_argument(
        "--skip-check",
        action="store_true",
        help="Skip sample retrieval sanity check after indexing.",
    )
    args = parser.parse_args()

    build_vector_store(reset=not args.no_reset)

    if not args.skip_check:
        resolved_chroma = Path(settings.CHROMA_DB_PATH)
        if not resolved_chroma.is_absolute():
            resolved_chroma = (REPO_ROOT / resolved_chroma).resolve()
        _run_sanity_check(resolved_chroma, settings.CHROMA_COLLECTION_NAME)


if __name__ == "__main__":
    main()
