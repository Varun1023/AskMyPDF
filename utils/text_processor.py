"""
text_processor.py
-----------------
Cleans the extracted text and splits it into small chunks.

Why chunks?
A PDF can be very long, but an AI model can only read a limited amount of
text at once, and search works better on small pieces. So we cut the text
into chunks of about 1000 characters. Every chunk remembers its page number.
"""

import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils.pdf_reader import PDFReadError

CHUNK_SIZE = 1000     # maximum characters in one chunk
CHUNK_OVERLAP = 200   # characters shared between neighbouring chunks, so a
                      # sentence cut at the end of one chunk is still complete in the next


def clean_text(text: str) -> str:
    """Tidy up text: fix hyphenated line breaks and remove extra spaces/blank lines."""
    text = text.replace("­", "")              # remove invisible soft hyphens
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)   # "infor-\nmation" -> "information"
    text = re.sub(r"[ \t]+", " ", text)            # many spaces -> one space
    text = re.sub(r"\n{3,}", "\n\n", text)         # many blank lines -> one blank line
    return text.strip()


def split_pages_into_chunks(
    pages: list[dict],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """
    Split the text of every page into chunks, keeping the page number.

    Args:
        pages: output of extract_pages(), e.g. [{"page": 1, "text": "..."}]

    Returns:
        A list of chunks: [{"text": "...", "page": 1}, {"text": "...", "page": 1}, ...]

    Note: we split each page separately (instead of joining the whole document),
    so a chunk never mixes text from two pages and its page number is always correct.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],  # try to split at paragraphs, then lines, then sentences
    )

    chunks = []
    for page in pages:
        cleaned = clean_text(page["text"])
        if not cleaned:
            continue
        for piece in splitter.split_text(cleaned):
            if piece.strip():
                chunks.append({"text": piece.strip(), "page": page["page"]})

    if not chunks:
        raise PDFReadError("No usable text was found in this PDF.")

    return chunks
