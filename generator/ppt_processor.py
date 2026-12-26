"""Extract text from an uploaded PowerPoint (.pptx) using python-pptx.

Streamlit integration:
    from generator.ppt_processor import extract_pptx
    result = extract_pptx(uploaded_file.getvalue())
    package = generate_package(source_text=result["text"],
                               source_name=uploaded_file.name)

Returns {"text": str, "slides": [{"title": str, "bullets": [str]}],
         "headings": [slide titles], "slide_count": int}.
The combined text puts each slide title on its own line so the package
generator can recover the original slide structure as sections.
Raises ValueError with a user-friendly message for empty/corrupt files.
"""

import io
from pathlib import Path

from pptx import Presentation


def extract_pptx(source) -> dict:
    """Extract per-slide text from PPTX bytes, a path, or a file-like object."""
    if source is None:
        raise ValueError("No PowerPoint file was provided.")
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise ValueError(f"PowerPoint file not found: {path}")
        data = path.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    elif hasattr(source, "read"):
        data = source.read()
        if isinstance(data, str):
            data = data.encode()
    else:
        raise ValueError("Unsupported input: expected bytes, a path, or a file.")

    if not data:
        raise ValueError("The uploaded PowerPoint file is empty.")

    try:
        presentation = Presentation(io.BytesIO(data))
    except Exception:  # PackageNotFoundError and friends
        raise ValueError("That file could not be read as a PowerPoint (.pptx). "
                         "It may be corrupted or an old .ppt file - please "
                         "save it as .pptx and try again.")

    slides = []
    for index, slide in enumerate(presentation.slides, start=1):
        title = ""
        if slide.shapes.title is not None and slide.shapes.title.text.strip():
            title = slide.shapes.title.text.strip()
        bullets = []
        for shape in slide.shapes:
            if not shape.has_text_frame:
                continue
            if slide.shapes.title is not None and shape is slide.shapes.title:
                continue
            for paragraph in shape.text_frame.paragraphs:
                text = "".join(run.text for run in paragraph.runs).strip()
                if text:
                    bullets.append(text)
        if title or bullets:
            slides.append({"title": title or f"Slide {index}", "bullets": bullets})

    if not slides:
        raise ValueError("No readable text was found in this presentation. "
                         "Please upload a .pptx that contains text.")

    # Title line, then bullet lines, blank line between slides.
    blocks = []
    for slide in slides:
        blocks.append("\n".join([slide["title"]] + slide["bullets"]))
    return {
        "text": "\n\n".join(blocks),
        "slides": slides,
        "headings": [slide["title"] for slide in slides],
        "slide_count": len(slides),
    }
