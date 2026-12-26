import re

def clean_text(text: str) -> str:
    """Normalize PDF text while preserving financial information."""
    if not text:
        return ""

    text = text.replace("\x00", " ")
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Correct the rupee-symbol extraction artifact.
    text = re.sub(r"(?<![A-Za-z])I(?=\d)", "₹", text)

    return text.strip()


def extract_section(text: str) -> str:
    patterns = [
        r"(?im)^\s*(Section\s+[A-Z0-9.-]+[^\n]*)",
        r"(?im)^\s*(\d+(?:\.\d+)*\s+[A-Z][^\n]*)"
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()

    return "Not explicitly identified"
