"""Extract text and headings from an uploaded PDF using pypdf.

Streamlit integration:
    from generator.pdf_processor import extract_pdf
    result = extract_pdf(uploaded_file.getvalue())   # bytes, path or file-like
    package = generate_package(source_text=result["text"],
                               source_name=uploaded_file.name)

Returns {"text": str, "headings": [str], "page_count": int}.
Raises ValueError with a user-friendly message for empty, corrupted or
scanned (image-only) PDFs. OCR is not available in LectureLab, and that is
stated in the error instead of silently returning nothing.
"""

import io
import re
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError


def _is_heading(line: str) -> bool:
    """Heuristic: short line, numbered / ALL CAPS / Title Case, no full stop."""
    line = line.strip()
    if not line or len(line) > 80 or line.endswith((".", ",", ";")):
        return False
    if re.match(r"^(\d+(\.\d+)*)[.)]?\s+[A-Z]", line):      # 1. Introduction
        return True
    if line.isupper() and len(line.split()) <= 8:            # INTRODUCTION
        return True
    words = line.split()
    if 1 < len(words) <= 8 and all(w[:1].isupper() for w in words if w.isalpha()):
        return True                                          # Title Case Heading
    return False


def detect_headings(text: str) -> list[str]:
    """Return likely heading lines, in order, without duplicates."""
    headings = []
    for line in text.splitlines():
        if _is_heading(line) and line.strip() not in headings:
            headings.append(line.strip())
    return headings


def extract_pdf(source) -> dict:
    """Extract text + headings from PDF bytes, a path, or a file-like object."""
    if source is None:
        raise ValueError("No PDF was provided.")
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise ValueError(f"PDF file not found: {path}")
        data = path.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    elif hasattr(source, "read"):          # Streamlit UploadedFile / BytesIO
        data = source.read()
        if isinstance(data, str):
            data = data.encode()
    else:
        raise ValueError("Unsupported PDF input: expected bytes, a path, or a file.")

    if not data:
        raise ValueError("The uploaded PDF is empty.")
    if not data.lstrip().startswith(b"%PDF"):
        raise ValueError("That file does not look like a PDF. "
                         "Please upload a valid .pdf file.")

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ValueError("This PDF is password-protected. "
                             "Please upload an unprotected copy.")
        page_texts = []
        for page in reader.pages:
            page_texts.append(page.extract_text() or "")
    except PdfReadError:
        raise ValueError("This PDF could not be read - it may be corrupted. "
                         "Please try a different file.")
    except ValueError:
        raise
    except Exception:
        raise ValueError("This PDF could not be read - it may be corrupted. "
                         "Please try a different file.")

    text = "\n".join(page_texts).strip()
    if len(text) < 20:
        raise ValueError(
            "No readable text was found in this PDF. It may be a scanned "
            "(image-only) document; OCR is not available in LectureLab, so "
            "please upload a text-based PDF or paste a topic instead.")
    return {"text": text, "headings": detect_headings(text),
            "page_count": len(reader.pages),
            "pages": [{"page": index + 1, "text": page_text}
                      for index, page_text in enumerate(page_texts)]}
