# Mortgage Loan-File QA — Setup

## 1. Check your CUDA version
```bash
nvidia-smi
```
Look at the "CUDA Version" in the top-right of the output (e.g. 11.8, 12.6, 12.9).

## 2. Create a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

## 3. Install PaddlePaddle GPU build (pick the line matching your CUDA version)
```bash
# CUDA 11.8
python -m pip install paddlepaddle-gpu==3.0.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu118/

# CUDA 12.6
python -m pip install paddlepaddle-gpu==3.3.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/

# CUDA 12.9
python -m pip install paddlepaddle-gpu==3.3.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu129/
```
If none of these match exactly, search "paddlepaddle install" for the current matrix — the package version numbers shift, the CUDA suffix (`cuXXX`) is what matters.

## 4. Install everything else
```bash
pip install -r requirements.txt
```

## 5. Put a test PDF in place
Drop one sample loan package PDF at:
```
data/sample/package.pdf
```
(this folder is gitignored — your real data never gets committed)

## 6. Test native text extraction (no GPU needed, should run instantly)
```bash
python src/extraction/text_extractor.py data/sample/package.pdf
```
Expect output like: `Pages with usable embedded text: 52 / Pages needing OCR: 148`

## 7. Test OCR on one page (first run downloads PaddleOCR's models — needs internet once)
```bash
cd src/extraction
python ocr_extractor.py ../../data/sample/package.pdf 0
```
This OCRs page 0 and prints the detected text + confidence score.

---
**If step 7 errors out**, paste me the exact error — PaddleOCR install issues are almost always either a CUDA/paddlepaddle version mismatch or a missing system library, both fast to fix once I see the message.
