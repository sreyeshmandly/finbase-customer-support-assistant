import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from app.config import MAX_DISTANCE, TOP_K
from app.routes.chat import ABSTENTION, select_sources
from app.services.retriever import search_chunks
from app.services.llm_service import generate_answer


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "evaluation_dataset.json"
RESULTS_DIR = BASE_DIR / "results"


def normalize(value):
    return re.sub(r"\s+", " ", str(value or "").lower()).strip()


def evaluate_case(case, retrieval_only=False):
    question = case["question"]
    follow_up = case.get("follow_up", False)

    retrieval_query = question

    if follow_up and case.get("context_question"):
        retrieval_query = case["context_question"] + " " + question

    matches = search_chunks(retrieval_query, TOP_K)

    relevant = [
        item for item in matches
        if item["distance"] <= MAX_DISTANCE
    ]

    expected_code = case.get("document_code")
    expected_section = case.get("expected_section")
    expected_page = case.get("expected_page")

    document_hit = any(
        item["metadata"].get("document_code") == expected_code
        for item in matches
    ) if expected_code else False

    section_hit = any(
        item["metadata"].get("document_code") == expected_code
        and expected_section
        and expected_section.lower() in normalize(
            item["metadata"].get("section")
        )
        for item in matches
    ) if expected_code else False

    page_hit = any(
        item["metadata"].get("document_code") == expected_code
        and item["metadata"].get("page") == expected_page
        for item in matches
    ) if expected_code else False

    retrieval_hit = (
        document_hit and section_hit and page_hit
    ) if case["supported"] else not relevant

    result = {
        "id": case["id"],
        "question": question,
        "supported": case["supported"],
        "follow_up": follow_up,
        "retrieved_count": len(matches),
        "relevant_count": len(relevant),
        "document_hit": document_hit,
        "section_hit": section_hit,
        "page_hit": page_hit,
        "retrieval_hit": retrieval_hit,
        "retrieved_sources": [
            {
                "document_code": item["metadata"].get("document_code"),
                "section": item["metadata"].get("section"),
                "page": item["metadata"].get("page"),
                "distance": round(item["distance"], 4)
            }
            for item in matches
        ]
    }

    if not relevant:
        answer = ABSTENTION
        sources = []
        grounded = False
    elif retrieval_only:
        answer = None
        sources = select_sources(relevant)
        grounded = bool(sources)
    else:
        history = []

        if follow_up and case.get("context_question"):
            history = [
                {"role": "user", "content": case["context_question"]},
                {
                    "role": "assistant",
                    "content": "Please clarify your follow-up using the previous question."
                }
            ]

        answer = generate_answer(
            question,
            relevant,
            history
        )

        sources = select_sources(relevant)
        grounded = bool(sources)

    result["answer"] = answer
    result["grounded"] = grounded

    result["citations"] = [
        {
            "document_code": source.document_code,
            "section": source.section,
            "page": source.page
        }
        for source in sources
    ]

    if case["supported"]:
        if answer is not None:
            answer_text = normalize(answer)

            keywords = case.get("keywords", [])
            matched_keywords = [
                keyword for keyword in keywords
                if normalize(keyword) in answer_text
            ]

            result["matched_keywords"] = matched_keywords
            result["keyword_coverage"] = (
                len(matched_keywords) / len(keywords)
                if keywords else 0.0
            )

            result["citation_accuracy"] = bool(
                expected_code
                and any(
                    source.document_code == expected_code
                    and expected_section
                    and expected_section.lower() in normalize(source.section)
                    and source.page == expected_page
                    for source in sources
                )
            )
        else:
            result["matched_keywords"] = []
            result["keyword_coverage"] = None
            result["citation_accuracy"] = bool(
                expected_code
                and any(
                    item["metadata"].get("document_code") == expected_code
                    and item["metadata"].get("page") == expected_page
                    for item in relevant
                )
            )
    else:
        result["abstained"] = (
            answer is not None
            and normalize(answer) == normalize(ABSTENTION)
        )

    return result


def safe_rate(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else 0.0


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate FinBase RAG retrieval and answer quality."
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Evaluate retrieval without calling Gemini."
    )
    args = parser.parse_args()

    with DATASET_PATH.open("r", encoding="utf-8-sig") as file:
        dataset = json.load(file)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    print("\n========== FINBASE EVALUATION ==========\n")

    for index, case in enumerate(dataset, start=1):
        print(
            f"[{index}/{len(dataset)}] "
            f"{case['id']}: {case['question']}"
        )

        result = evaluate_case(
            case,
            retrieval_only=args.retrieval_only
        )

        results.append(result)

        print(
            f"  Retrieval hit: {result['retrieval_hit']} | "
            f"Relevant chunks: {result['relevant_count']}"
        )

        if result.get("keyword_coverage") is not None:
            print(
                f"  Keyword coverage: "
                f"{result['keyword_coverage']:.0%}"
            )

        if "abstained" in result:
            print(f"  Abstained: {result['abstained']}")

    supported = [
        item for item in results if item["supported"]
    ]
    unsupported = [
        item for item in results if not item["supported"]
    ]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "retrieval_only" if args.retrieval_only else "full",
        "total_cases": len(results),
        "supported_cases": len(supported),
        "unsupported_cases": len(unsupported),
        "metrics": {
            "retrieval_hit_rate": safe_rate(
                sum(item["retrieval_hit"] for item in supported),
                len(supported)
            ),
            "document_hit_rate": safe_rate(
                sum(item["document_hit"] for item in supported),
                len(supported)
            ),
            "section_hit_rate": safe_rate(
                sum(item["section_hit"] for item in supported),
                len(supported)
            ),
            "page_hit_rate": safe_rate(
                sum(item["page_hit"] for item in supported),
                len(supported)
            ),
            "grounded_answer_rate": safe_rate(
                sum(item["grounded"] for item in supported),
                len(supported)
            ),
            "unsupported_abstention_rate": safe_rate(
                sum(item.get("abstained", False) for item in unsupported),
                len(unsupported)
            )
        },
        "results": results
    }

    if not args.retrieval_only:
        report["metrics"]["average_keyword_coverage"] = safe_rate(
            sum(item.get("keyword_coverage", 0.0) for item in supported),
            len(supported)
        )
        report["metrics"]["citation_accuracy"] = safe_rate(
            sum(item.get("citation_accuracy", False) for item in supported),
            len(supported)
        )

    output_path = RESULTS_DIR / "evaluation_report.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    print("\n========== EVALUATION SUMMARY ==========")

    for metric, value in report["metrics"].items():
        print(f"{metric}: {value:.2%}")

    print(f"\nReport saved to: {output_path}")
    print(f"Evaluation mode: {report['mode']}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nEvaluation failed: {error}", file=sys.stderr)
        raise


