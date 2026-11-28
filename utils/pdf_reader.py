"""
pdf_reader.py
-------------
Reads a PDF file and extracts its text page by page using PyMuPDF.

Why page by page?
We want to show "Page 3" next to every answer, so we must remember
which page every piece of text came from.
"""

import pymupdf  # PyMuPDF (older tutorials import it as "fitz")


class PDFReadError(Exception):
    """Raised when the PDF cannot be read. The message is safe to show to the user."""


def extract_pages(file_bytes: bytes, max_pages: int | None = None) -> list[dict]:
    """
    Extract the text of every page in a PDF.

    Args:
        file_bytes: the raw bytes of the uploaded PDF file.
        max_pages: optional limit on the number of pages (protects free hosting memory).

    Returns:
        A list with one dictionary per page that contains text:
        [{"page": 1, "text": "..."}, {"page": 2, "text": "..."}, ...]
        Page numbers start at 1 (the same numbers you see in a PDF viewer).

    Raises:
        PDFReadError: if the file is not a valid PDF, is password protected,
        or contains no readable text (for example a scanned document).
    """
    if not file_bytes:
        raise PDFReadError("The uploaded file is empty.")

    # Step 1: open the PDF directly from memory (nothing is saved to disk)
    try:
        document = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception:
        raise PDFReadError(
            "This file could not be opened. Please upload a valid, uncorrupted PDF."
        )

    try:
        if document.needs_pass:
            raise PDFReadError(
                "This PDF is password protected. Please remove the password and upload it again."
            )

        if max_pages and document.page_count > max_pages:
            raise PDFReadError(
                f"This PDF has {document.page_count} pages. To keep the app fast on free hosting, "
                f"the limit is {max_pages} pages. Please upload a shorter document."
            )

        # Step 2: read the text of each page
        pages = []
        for page_index in range(document.page_count):
            text = document[page_index].get_text("text").strip()
            if text:  # skip empty pages (blank pages, or pages with only images)
                pages.append({"page": page_index + 1, "text": text})
    except PDFReadError:
        raise
    except Exception:
        raise PDFReadError("Something went wrong while reading the pages of this PDF.")
    finally:
        document.close()

    # Step 3: make sure we actually found some text
    if not pages:
        raise PDFReadError(
            "No readable text was found in this PDF. It may be a scanned document "
            "or contain only images. AskMyPDF works with text-based PDFs only."
        )

    return pages
