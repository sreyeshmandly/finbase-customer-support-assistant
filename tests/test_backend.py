from app.services.preprocessing import clean_text, extract_section
from app.services.chunking import create_chunks

def test_clean_text_preserves_financial_figures():
    result = clean_text("Interest rate is 7.5% and fee is I1,000.")
    assert "7.5%" in result
    assert "₹1,000" in result

def test_extract_section():
    text = "Section 4: Loan Charges\nProcessing fee is 1.5%."
    assert extract_section(text).startswith("Section 4")

def test_chunk_metadata_preserves_pdf_page():
    pages = [{
        "text": "Section 2: Account Policy\n" + ("FinBase account information. " * 100),
        "metadata": {
            "source": "sample_1_merged.pdf",
            "page": 78,
            "document_title": "Savings Account Manual",
            "document_code": "FB-POL-SAV-2026-V3",
            "effective_date": "October 1, 2026"
        }
    }]

    chunks = create_chunks(pages)
    assert chunks
    assert all(item["metadata"]["page"] == 78 for item in chunks)
    assert all(item["metadata"]["source"] == "sample_1_merged.pdf" for item in chunks)
