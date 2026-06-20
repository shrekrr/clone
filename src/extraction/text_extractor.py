"""
src/extraction/text_extractor.py

Step 2a: native text extraction.

For every page, try to pull text straight out of the PDF (fast, free, no
OCR needed). Only pages that fail this check should ever go to PaddleOCR.
Doing this check first is what keeps OCR cheap — it only runs on the
scanned subset of pages, not all 100-200.
"""

import fitz  # PyMuPDF

MIN_CHARS_FOR_REAL_TEXT = 20  # below this, treat the page as "no usable text"


def extract_native_text(pdf_path: str) -> list[dict]:
    """
    Returns one dict per page:
      {
        "page_index": int,        # 0-based
        "text": str,               # extracted text, "" if none
        "has_embedded_text": bool, # True -> skip OCR for this page
        "width": float,
        "height": float,
      }
    """
    doc = fitz.open(pdf_path)
    pages = []

    for i, page in enumerate(doc):
        text = page.get_text("text") or ""
        has_text = len(text.strip()) >= MIN_CHARS_FOR_REAL_TEXT

        pages.append({
            "page_index": i,
            "text": text,
            "has_embedded_text": has_text,
            "width": page.rect.width,
            "height": page.rect.height,
        })

    doc.close()
    return pages


def render_page_to_image(pdf_path: str, page_index: int, zoom: float = 2.0):
    """
    Renders one page to a PIL Image, for pages that need OCR.
    zoom=2.0 ≈ 144 DPI, a good balance of OCR accuracy vs speed.
    Using PyMuPDF's own renderer means we don't need poppler/pdf2image
    as a separate system dependency.
    """
    from PIL import Image

    doc = fitz.open(pdf_path)
    page = doc[page_index]
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    doc.close()
    return img


if __name__ == "__main__":
    import sys
    import json

    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "data/sample/package.pdf"
    pages = extract_native_text(pdf_path)

    needs_ocr = [p["page_index"] for p in pages if not p["has_embedded_text"]]
    print(f"Total pages: {len(pages)}")
    print(f"Pages with usable embedded text: {len(pages) - len(needs_ocr)}")
    print(f"Pages needing OCR: {len(needs_ocr)}")
    print(f"First 20 OCR-needed page indices: {needs_ocr[:20]}")
