import json
import re
import urllib.error
import urllib.request
from pathlib import Path

from app.services.retriever import search_chunks

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "evaluation" / "evaluation_dataset.json"
API_URL = "http://127.0.0.1:8000/api/chat"


def normalize(value):
    return re.sub(r"\s+", " ", str(value or "")).strip().lower()


def ask_api(question, conversation_id):
    payload = json.dumps({
        "question": question,
        "conversation_id": conversation_id
    }).encode("utf-8")

    request = urllib.request.Request(
        API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urllib.request.urlopen(request, timeout=180) as response:
        return json.loads(response.read().decode("utf-8"))


def get_metadata(chunk):
    return chunk.get("metadata", {})


def evaluate_retrieval(case):
    if not case["supported"]:
        return None

    results = search_chunks(case["question"], top_k=5)

    expected_code = case["document_code"]
    expected_section = case["expected_section"]

    relevant_ranks = []

    for rank, chunk in enumerate(results, start=1):
        metadata = get_metadata(chunk)
        code_match = metadata.get("document_code") == expected_code
        section_match = expected_section.lower() in normalize(
            metadata.get("section")
        )

        if code_match:
            relevant_ranks.append(rank)

    top_metadata = get_metadata(results[0]) if results else {}

    top1_correct = (
        top_metadata.get("document_code") == expected_code
        and expected_section.lower() in normalize(
            top_metadata.get("section")
        )
    ) if results else False

    recall_at_5 = bool(relevant_ranks)
    reciprocal_rank = 1 / relevant_ranks[0] if relevant_ranks else 0

    return {
        "top1_correct": top1_correct,
        "recall_at_5": recall_at_5,
        "reciprocal_rank": reciprocal_rank,
        "top_page": top_metadata.get("page"),
        "top_section": top_metadata.get("section")
    }


def evaluate_answer(case, response):
    answer = normalize(response.get("answer"))
    sources = response.get("sources") or []

    keyword_matches = [
        keyword for keyword in case["keywords"]
        if normalize(keyword) in answer
    ]

    keyword_score = (
        len(keyword_matches) / len(case["keywords"])
        if case["keywords"] else None
    )

    if case["supported"]:
        citation_correct = any(
            source.get("document_code") == case["document_code"]
            and source.get("page") == case["expected_page"]
            and case["expected_section"].lower()
            in normalize(source.get("section"))
            for source in sources
        )
        grounded = bool(response.get("grounded"))
    else:
        citation_correct = not bool(sources)
        grounded = not bool(response.get("grounded"))

    return {
        "keyword_score": keyword_score,
        "keyword_matches": keyword_matches,
        "grounded_correct": grounded,
        "citation_correct": citation_correct,
        "sources": sources
    }


def main():
    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8-sig"))

    retrieval_results = []
    answer_results = []

    print("\nFINBASE CUSTOMER SUPPORT - EVALUATION")
    print("=" * 65)

    for case in cases:
        print(f"\n[{case['id']}] {case['question']}")

        retrieval = evaluate_retrieval(case)

        if retrieval is not None:
            retrieval_results.append(retrieval)

        try:
            response = ask_api(
                case["question"],
                f"evaluation-{case['id']}"
            )
            answer = evaluate_answer(case, response)
            answer_results.append(answer)

            print("Answer:", response.get("answer", "")[:350])
            print("Grounded:", response.get("grounded"))
            print("Citation correct:", answer["citation_correct"])

            if retrieval:
                print("Retrieval top-1:", retrieval["top1_correct"])
                print("Retrieval Recall@5:", retrieval["recall_at_5"])

            if answer["keyword_score"] is not None:
                print(
                    "Keyword coverage:",
                    f"{answer['keyword_score']:.2%}"
                )

            print("Sources:", len(answer["sources"]))

        except (urllib.error.URLError, TimeoutError) as error:
            print("API ERROR:", error)
            raise

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)

    if retrieval_results:
        count = len(retrieval_results)
        print(
            "Retrieval Top-1 Accuracy:",
            f"{sum(r['top1_correct'] for r in retrieval_results) / count:.2%}"
        )
        print(
            "Retrieval Recall@5:",
            f"{sum(r['recall_at_5'] for r in retrieval_results) / count:.2%}"
        )
        print(
            "Mean Reciprocal Rank:",
            f"{sum(r['reciprocal_rank'] for r in retrieval_results) / count:.3f}"
        )

    if answer_results:
        count = len(answer_results)
        supported_scores = [
            result["keyword_score"]
            for result, case in zip(answer_results, cases)
            if case["supported"] and result["keyword_score"] is not None
        ]

        print(
            "Groundedness Classification Accuracy:",
            f"{sum(r['grounded_correct'] for r in answer_results) / count:.2%}"
        )
        print(
            "Citation Accuracy:",
            f"{sum(r['citation_correct'] for r in answer_results) / count:.2%}"
        )

        if supported_scores:
            print(
                "Average Keyword Coverage:",
                f"{sum(supported_scores) / len(supported_scores):.2%}"
            )

    print("\nNote: Keyword coverage is a simple automated proxy,")
    print("not a substitute for human evaluation of answer correctness.")
    print("Results must be interpreted against the actual policy evidence.")


if __name__ == "__main__":
    main()
