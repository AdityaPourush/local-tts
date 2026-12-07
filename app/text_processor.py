
import re


def chunk_text(text: str) -> list[str]:
    """
    Split text into sentence-based chunks.

    Each sentence remains intact, regardless of its length.
    Supports English and Hindi punctuation.
    """
    text = text.strip()

    if not text:
        return []

    # Normalize whitespace while retaining paragraph boundaries.
    paragraphs = re.split(r"\n\s*\n", text)

    chunks = []

    for paragraph in paragraphs:
        paragraph = re.sub(r"\s+", " ", paragraph).strip()

        if not paragraph:
            continue

        sentences = re.split(
            r"(?<=[.!?।॥])\s+",
            paragraph
        )

        chunks.extend(
            sentence.strip()
            for sentence in sentences
            if sentence.strip()
        )

    return chunks
