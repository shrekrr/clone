"""
src/extraction/ocr_extractor.py

Step 2b: PaddleOCR fallback for pages that text_extractor.py flagged as
having no usable embedded text (scanned pages).

This only ever runs on the OCR-needed subset — for your sample file that's
148 of 200 pages, not all 200. The PaddleOCR object is created once and
reused across pages (re-initializing it per page would reload the models
every time and be very slow).
"""

import numpy as np
from paddleocr import PaddleOCR

# Loaded once, reused for every page. First call downloads model weights
# (~a few hundred MB) — needs internet the first time, works offline after.
_ocr_engine = None


def get_ocr_engine(use_gpu: bool = True) -> PaddleOCR:
    global _ocr_engine
    if _ocr_engine is None:
        _ocr_engine = PaddleOCR(
            use_angle_cls=True,   # auto-detects 90/180/270° rotated text lines
            lang="en",
            use_gpu=use_gpu,
            show_log=False,
        )
    return _ocr_engine


def ocr_page_image(pil_image, use_gpu: bool = True) -> dict:
    """
    Runs OCR on a single page image (PIL Image, from
    text_extractor.render_page_to_image).

    Returns:
      {
        "text": str,              # all detected lines joined, reading order
        "avg_confidence": float,  # 0-1, useful later for an abstention threshold
        "line_count": int,
      }
    """
    engine = get_ocr_engine(use_gpu=use_gpu)
    img_array = np.array(pil_image)

    result = engine.ocr(img_array, cls=True)

    lines = []
    confidences = []

    # result is a list with one element per image; each element is a list
    # of [box, (text, confidence)] entries, top-to-bottom as detected.
    if result and result[0]:
        for box, (text, conf) in result[0]:
            lines.append(text)
            confidences.append(conf)

    return {
        "text": "\n".join(lines),
        "avg_confidence": float(np.mean(confidences)) if confidences else 0.0,
        "line_count": len(lines),
    }


if __name__ == "__main__":
    import sys
    sys.path.append("..")
    from text_extractor import render_page_to_image

    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "data/sample/package.pdf"
    page_index = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    img = render_page_to_image(pdf_path, page_index)
    out = ocr_page_image(img)
    print(f"Page {page_index} — {out['line_count']} lines, "
          f"avg confidence {out['avg_confidence']:.2f}")
    print(out["text"][:500])
