import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import CHUNK_SIZE, CHUNK_OVERLAP
from app.services.preprocessing import extract_section


def iter_chunks(pages):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    active_section = "Not explicitly identified"
    active_document = None

    section_pattern = re.compile(
        r"(?im)^\s*(Section\s+[A-Z0-9.-]+[^\n]*)"
    )

    for page_data in pages:
        text = page_data["text"]
        metadata = page_data["metadata"]
        document_code = metadata.get("document_code")

        if document_code != active_document:
            active_document = document_code
            active_section = "Not explicitly identified"

        matches = list(section_pattern.finditer(text))
        segments = []

        if not matches:
            segments.append((text, active_section))
        else:
            if matches[0].start() > 0:
                preamble = text[:matches[0].start()].strip()

                if preamble:
                    segments.append((preamble, active_section))

            for index, match in enumerate(matches):
                start = match.start()

                end = (
                    matches[index + 1].start()
                    if index + 1 < len(matches)
                    else len(text)
                )

                section_text = text[start:end].strip()
                section_name = match.group(1).strip()

                if section_text:
                    segments.append((section_text, section_name))

        for segment_text, section_name in segments:
            if section_name != "Not explicitly identified":
                active_section = section_name

            for part in splitter.split_text(segment_text):
                chunk_section = extract_section(part)

                if chunk_section != "Not explicitly identified":
                    active_section = chunk_section

                yield {
                    "text": part,
                    "metadata": {
                        **metadata,
                        "section": active_section
                    }
                }

        del segments
        del matches


def create_chunks(pages):
    """
    Compatibility helper for tests.
    Production ingestion uses iter_chunks().
    """
    return list(iter_chunks(pages))
