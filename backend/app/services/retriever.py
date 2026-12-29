import re
from itertools import islice
import chromadb

from app.config import (
    VECTOR_DB_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
)
from app.services.embeddings import embed_texts, embed_query
from app.services.ingestion_state import update_ingestion_state

_client = None
_collection = None

DOCUMENT_FILTERS = {
    "credit_card": {
        "document_code": "FB-POL-CC-2026-V5",
        "keywords": ["credit card", "credit cards", "cardholder"]
    },
    "fixed_deposit": {
        "document_code": "FB-POL-FDW-2026-V3",
        "keywords": ["fixed deposit", "fixed deposits"]
    },
    "payments": {
        "document_code": "FB-SOP-PAY-2026-V4",
        "keywords": ["upi", "refund", "payment", "transaction"]
    },
    "savings": {
        "document_code": "FB-POL-SAV-2026-V3",
        "keywords": ["savings account", "savings accounts", "minimum balance"]
    },
    "personal_loan": {
        "document_code": "FB-POL-PL-2026-V4",
        "keywords": ["personal loan", "personal loans", "loan prepayment"]
    },
    "kyc": {
        "document_code": "FB-POL-KYC-SEC-2026-V5",
        "keywords": ["kyc", "know your customer", "identity verification"]
    }
}

QUERY_EXPANSIONS = {
    "fixed deposit": (
        "premature withdrawal liquidation penalty contracted interest rate "
        "actual period zero interest within 7 days"
    ),
    "upi": "failed UPI debit automatic reversal refund settlement T+2 business days",
    "minimum balance": "zero balance Minimum Average Balance MAB penalty savings account",
    "prepayment": "part prepayment part payment foreclosure six consecutive monthly EMI cycles",
    "credit card": (
        "credit card application eligibility initial credit limit "
        "bureau score verifiable income existing credit lines applicant"
    ),
    "kyc": "officially valid documents identity address verification Aadhaar PAN",
    "video kyc": (
        "Section 3 Video KYC Process Timings Prerequisites "
        "original physical PAN blank white sheet black blue pen "
        "high-speed internet camera microphone GPS India"
    )
}


def expected_collection_metadata():
    return {
        "hnsw:space": "cosine",
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimension": EMBEDDING_DIMENSION,
    }


def get_client():
    global _client

    if _client is None:
        VECTOR_DB_PATH.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(VECTOR_DB_PATH))

    return _client


def get_collection():
    global _collection

    if _collection is None:
        _collection = get_client().get_or_create_collection(
            name=COLLECTION_NAME,
            metadata=expected_collection_metadata()
        )

    return _collection


def reset_collection():
    global _collection

    client = get_client()

    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception as error:
        if "does not exist" not in str(error).lower():
            raise

    _collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata=expected_collection_metadata()
    )

    return _collection


def collection_needs_rebuild(collection):
    metadata = collection.metadata or {}

    return (
        metadata.get("embedding_model") != EMBEDDING_MODEL
        or metadata.get("embedding_dimension") != EMBEDDING_DIMENSION
    )


def store_chunks(chunks):
    collection = get_collection()
    batch_size = 32
    processed_count = 0

    iterator = iter(chunks)

    while True:
        batch = list(islice(iterator, batch_size))

        if not batch:
            break

        texts = [item["text"] for item in batch]
        metadatas = [item["metadata"] for item in batch]

        ids = [
            f"finbase-chunk-{processed_count + index}"
            for index in range(len(batch))
        ]

        # Resume safely: do not re-embed chunks already stored.
        existing = collection.get(ids=ids)
        existing_ids = set(existing.get("ids", []))

        missing_items = [
            index
            for index, chunk_id in enumerate(ids)
            if chunk_id not in existing_ids
        ]

        if missing_items:
            print(f"[FinBase] Embedding batch starting at chunk {processed_count + 1}.", flush=True)
            missing_texts = [texts[index] for index in missing_items]
            missing_metadatas = [
                metadatas[index] for index in missing_items
            ]
            missing_ids = [ids[index] for index in missing_items]

            embeddings = embed_texts(missing_texts)

            print("[FinBase] Storing embedded batch in ChromaDB.", flush=True)
            collection.upsert(
                ids=missing_ids,
                documents=missing_texts,
                metadatas=missing_metadatas,
                embeddings=embeddings
            )

            del embeddings
            del missing_texts
            del missing_metadatas
            del missing_ids

        processed_count += len(batch)
        current_count = collection.count()
        update_ingestion_state(indexed_chunks=current_count)
        print(f"[FinBase] Health progress updated: {current_count} chunks.", flush=True)

        print(
            f"[FinBase] Processed {processed_count} chunks. "
            f"Stored: {collection.count()}."
        )

        del texts
        del metadatas
        del ids
        del batch

    # Mark complete only after the entire PDF has been processed.
    metadata = dict(collection.metadata or {})
    metadata.pop("hnsw:space", None)
    metadata["ingestion_status"] = "complete"
    collection.modify(metadata=metadata)

    print(
        f"[FinBase] Ingestion completed. "
        f"Total stored: {collection.count()} chunks."
    )

    return collection.count()

def identify_document(query):
    lowered = query.lower()

    for details in DOCUMENT_FILTERS.values():
        for keyword in details["keywords"]:
            pattern = r"(?<!\w)" + re.escape(keyword) + r"(?!\w)"

            if re.search(pattern, lowered):
                return details["document_code"]

    return None


def expand_query(query):
    lowered = query.lower()
    additions = []

    for keyword, expansion in QUERY_EXPANSIONS.items():
        pattern = r"(?<!\w)" + re.escape(keyword) + r"(?!\w)"

        if re.search(pattern, lowered):
            additions.append(expansion)

    return query + (" " + " ".join(additions) if additions else "")


def search_chunks(query, top_k=5):
    collection = get_collection()
    count = collection.count()

    if count == 0:
        return []

    expanded_query = expand_query(query)
    document_code = identify_document(query)

    candidate_count = min(
        max(top_k * 8, 40) if document_code else max(top_k * 4, 20),
        count
    )

    query_args = {
        "query_embeddings": [embed_query(expanded_query)],
        "n_results": candidate_count,
        "include": ["documents", "metadatas", "distances"]
    }

    if document_code:
        query_args["where"] = {"document_code": document_code}

    result = collection.query(**query_args)

    matches = []
    seen = set()

    def add_results(search_result):
        for i, text in enumerate(search_result["documents"][0]):
            metadata = search_result["metadatas"][0][i]
            distance = float(search_result["distances"][0][i])

            key = (
                metadata.get("document_code"),
                metadata.get("page"),
                text
            )

            if key in seen:
                continue

            seen.add(key)

            matches.append({
                "text": text,
                "metadata": metadata,
                "distance": distance
            })

    add_results(result)

    lowered_query = query.lower()

    is_failed_upi_query = (
        document_code == "FB-SOP-PAY-2026-V4"
        and any(term in lowered_query for term in (
            "failed", "debit", "deducted", "reversal",
            "refund", "auto-reversal"
        ))
    )

    if is_failed_upi_query:
        policy_query = (
            "Section 2 failed transactions auto reversal SLA "
            "failed UPI transaction amount debited account "
            "automatic reversal T+2 business days"
        )

        policy_result = collection.query(
            query_embeddings=[embed_query(policy_query)],
            n_results=min(max(top_k * 12, 60), count),
            where={"document_code": document_code},
            include=["documents", "metadatas", "distances"]
        )

        add_results(policy_result)

    for item in matches:
        text = item["text"].lower()
        section = str(item["metadata"].get("section", "")).lower()
        page = int(item["metadata"].get("page", 0))
        code = item["metadata"].get("document_code", "")

        ranking_adjustment = 0.0

        if len(text.strip()) < 120:
            ranking_adjustment += 0.10

        if "table of contents" in text:
            ranking_adjustment += 0.15

        if re.search(r"q\d{3}:", text):
            ranking_adjustment += 0.015

        if (
            code == "FB-POL-FDW-2026-V3"
            and "premature" in lowered_query
            and "section 2: premature liquidation and penalties" in section
        ):
            ranking_adjustment -= 0.08

        if is_failed_upi_query:
            if (
                section.startswith("section 2:")
                and any(term in text for term in (
                    "failed transaction", "failed upi",
                    "auto-reversal", "automatic reversal", "t+2"
                ))
            ):
                ranking_adjustment -= 0.25

            if "section 23:" in section:
                ranking_adjustment += 0.08

        if (
            code == "FB-SOP-PAY-2026-V4"
            and "upi" in lowered_query
            and "section 21: master auto-reversal sla" in section
            and page == 47
        ):
            ranking_adjustment -= 0.04

        if code == "FB-POL-CC-2026-V5" and (
            "eligibility" in lowered_query
            or "eligible" in lowered_query
            or "requirements" in lowered_query
        ):
            if (
                "credit limit assignment and enhancement" in section
                or re.search(
                    r"initial credit limits|bureau score|verifiable income",
                    text
                )
            ):
                ranking_adjustment -= 0.30

            if "credit limit enhancement" in text:
                ranking_adjustment += 0.08

            if "section 23:" in section:
                ranking_adjustment += 0.04

        if (
            code == "FB-POL-PL-2026-V4"
            and "prepayment" in lowered_query
            and "section 6: prepayment" in section
        ):
            ranking_adjustment -= 0.08

        if (
            code == "FB-POL-KYC-SEC-2026-V5"
            and "document" in lowered_query
            and "section 2: officially valid documents" in section
        ):
            ranking_adjustment -= 0.08

        if (
            code == "FB-POL-KYC-SEC-2026-V5"
            and "video kyc" in lowered_query
        ):
            if "section 3: video kyc process" in section:
                ranking_adjustment -= 0.35

            if "section 23:" in section:
                ranking_adjustment += 0.05

        item["ranking_distance"] = item["distance"] + ranking_adjustment

    matches.sort(key=lambda item: item["ranking_distance"])

    return matches[:top_k]





