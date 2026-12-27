import re
import fitz

from app.config import PDF_PATH
from app.services.preprocessing import clean_text

DOCUMENTS = {
    "FB-POL-FDW-2026-V3": "FinBase Fixed Deposits & Wealth Products Master Guidelines",
    "FB-SOP-PAY-2026-V4": "FinBase Payments, UPI & Refund Settlement SOP",
    "FB-POL-CC-2026-V5": "FinBase Credit Cards Comprehensive Handbook & Cardholder Agreement",
    "FB-POL-SAV-2026-V3": "FinBase Digital Savings Accounts & Banking Operations Manual",
    "FB-POL-PL-2026-V4": "FinBase Personal Loans Master Policy & Operational Manual",
    "FB-POL-KYC-SEC-2026-V5": "FinBase KYC Verification, Compliance & Security Master Document",
}


def iter_pdf_pages(pdf_path=PDF_PATH):
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"Knowledge base PDF not found: {pdf_path}"
        )

    current_code = None
    current_title = "Unknown document"

    with fitz.open(pdf_path) as pdf:
        total_pages = len(pdf)

        for page_index in range(total_pages):
            page = pdf.load_page(page_index)

            raw_text = page.get_text("text", sort=True)

            code_match = re.search(
                r"Document Code:\s*([A-Z0-9-]+)",
                raw_text,
                flags=re.IGNORECASE
            )

            if code_match:
                current_code = code_match.group(1).strip()
                current_title = DOCUMENTS.get(
                    current_code,
                    "Unmapped FinBase document"
                )

            text = clean_text(raw_text)

            table_text = []

            try:
                tables = page.find_tables().tables

                for table in tables:
                    for row in table.extract():
                        cells = [
                            str(cell).strip() if cell is not None else ""
                            for cell in row
                        ]

                        if any(cells):
                            table_text.append(" | ".join(cells))

            except Exception as error:
                print(
                    f"[FinBase] Table extraction warning "
                    f"on page {page_index + 1}: {error}"
                )

            if table_text:
                text += (
                    "\n\nExtracted table rows:\n"
                    + "\n".join(table_text)
                )

            if text.strip():
                yield {
                    "text": text,
                    "metadata": {
                        "source": pdf_path.name,
                        "page": page_index + 1,
                        "document_title": current_title,
                        "document_code": current_code or "Unknown",
                        "effective_date": "October 1, 2026"
                    }
                }

            del page
            del raw_text
            del text
            del table_text

            if (page_index + 1) % 10 == 0:
                print(
                    f"[FinBase] Extracted "
                    f"{page_index + 1}/{total_pages} PDF pages."
                )


def load_pdf(pdf_path=PDF_PATH):
    """
    Compatibility helper for tests and other callers.
    Production ingestion uses iter_pdf_pages().
    """
    return list(iter_pdf_pages(pdf_path))
