from app.services.retriever import search_chunks

queries = [
    "What is the penalty for premature withdrawal of a fixed deposit?",
    "How long does a UPI refund take to settle?",
    "What are the eligibility requirements for a credit card?",
    "What are the minimum balance requirements for a savings account?",
    "What is the personal loan prepayment policy?",
    "What documents are required for KYC verification?"
]

for query in queries:
    print("\n" + "=" * 90)
    print("QUERY:", query)
    print("=" * 90)

    for index, match in enumerate(search_chunks(query, top_k=5), start=1):
        metadata = match["metadata"]
        print(
            f"\n{index}. Distance: {match['distance']:.4f}"
            f"\n   Document: {metadata.get('document_title')}"
            f"\n   Code: {metadata.get('document_code')}"
            f"\n   Section: {metadata.get('section')}"
            f"\n   Page: {metadata.get('page')}"
            f"\n   Text: {match['text'][:350].replace(chr(10), ' ')}"
        )
