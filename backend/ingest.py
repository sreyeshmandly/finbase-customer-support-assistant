from app.services.document_loader import load_pdf
from app.services.chunking import create_chunks
from app.services.retriever import reset_collection, store_chunks
from app.config import PDF_PATH

def main():
    print("=" * 65)
    print("FINBASE KNOWLEDGE BASE INGESTION")
    print("=" * 65)

    print(f"PDF: {PDF_PATH}")

    pages = load_pdf()

    print(f"\nExtracted pages: {len(pages)}")

    documents = {}
    for item in pages:
        meta = item["metadata"]
        key = meta["document_code"]
        documents.setdefault(key, {
            "title": meta["document_title"],
            "first_page": meta["page"],
            "last_page": meta["page"],
            "pages": 0
        })
        documents[key]["last_page"] = meta["page"]
        documents[key]["pages"] += 1

    print("\nDetected documents:")
    for code, info in documents.items():
        print(
            f"- {info['title']}\n"
            f"  Code: {code} | PDF pages: "
            f"{info['first_page']}-{info['last_page']} | "
            f"Pages detected: {info['pages']}"
        )

    chunks = create_chunks(pages)
    print(f"\nGenerated chunks: {len(chunks)}")

    reset_collection()
    count = store_chunks(chunks)

    print(f"Stored chunks: {count}")
    print("\nIngestion completed.")

if __name__ == "__main__":
    main()
