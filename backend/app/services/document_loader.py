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

def load_pdf(pdf_path=PDF_PATH):
    if not pdf_path.exists():
        raise FileNotFoundError(f"Knowledge base PDF not found: {pdf_path}")

    pdf = fitz.open(pdf_path)
    pages = []
    current_code = None
    current_title = "Unknown document"

    for page_index, page in enumerate(pdf):
        raw_text = page.get_text("text", sort=True)

        code_match = re.search(
            r"Document Code:\s*([A-Z0-9-]+)",
            raw_text,
            flags=re.IGNORECASE
        )

        if code_match:
            current_code = code_match.group(1).strip()
            current_title = DOCUMENTS.get(current_code, "Unmapped FinBase document")

        text = clean_text(raw_text)

        # Extract table content where PyMuPDF detects tables.
        # Retain the normal page text as the primary extraction.
        table_text = []
        try:
            for table in page.find_tables().tables:
                extracted = table.extract()
                for row in extracted:
                    cells = [str(cell).strip() if cell is not None else "" for cell in row]
                    if any(cells):
                        table_text.append(" | ".join(cells))
        except Exception:
            pass

        if table_text:
            text += "\n\nExtracted table rows:\n" + "\n".join(table_text)

        if text:
            pages.append({
                "text": text,
                "metadata": {
                    "source": pdf_path.name,
                    "page": page_index + 1,
                    "document_title": current_title,
                    "document_code": current_code or "Unknown",
                    "effective_date": "October 1, 2026"
                }
            })

    pdf.close()
    return pages
