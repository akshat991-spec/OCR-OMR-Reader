import cv2
import numpy as np
import os

# ── Lazy-loaded OCR backend globals ──────────────────────────────────────────
_easyocr_reader = None
_paddle_ocr = None
_tesseract_available = False

# Path to Tesseract executable on Windows (standard install location)
_TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

_DIGIT_CORRECTIONS = {
    'O': '0', 'Q': '0', 'U': '0', 'D': '0',
    'I': '1', 'L': '1', 'H': '1',
    'Z': '2', 'T': '2',
    'S': '5',
    'G': '6',
    'B': '8', 'W': '8',
}

_DIGIT_ONLY_FIELDS = {
    "paper_code", "valuer_marks", "head_valuer_marks",
    "answer_book_sr_no", "semester", "year"
}


def _apply_field_rules(text: str, field_name) -> str:
    """For digit-only fields, correct confusable letter predictions."""
    if field_name and field_name.lower() in _DIGIT_ONLY_FIELDS:
        return "".join(_DIGIT_CORRECTIONS.get(c, c) for c in text)
    return text


def _preprocess_full_crop(crop_bgr, scale: int = 4):
    """
    Preprocesses the FULL field crop globally:
      1. Red-channel dropout (removes pink gridlines).
      2. Upscale by `scale` (default 4x) with INTER_CUBIC.
      3. Otsu binarization on the full crop — global threshold preserves
         thin digits like '1' that would be lost in per-cell binarization.
      4. Ensure white background / black text.
    Returns the full binarized upscaled image.
    """
    gray = crop_bgr[:, :, 2] if len(crop_bgr.shape) == 3 else crop_bgr
    h, w = gray.shape
    big = cv2.resize(gray, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Ensure white background (most pixels should be white = background)
    if np.mean(binary) < 128:
        binary = cv2.bitwise_not(binary)
    return binary


def _preprocess_single_cell(cell_gray, scale: int = 8):
    """
    Preprocesses a single character cell for Tesseract (psm 10):
      1. Upscale 8x with INTER_CUBIC.
      2. Otsu binarization → white bg, black text.
      3. Add generous padding for Tesseract context.
    """
    h, w = cell_gray.shape
    big = cv2.resize(cell_gray, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)

    # Otsu binarization
    _, binary = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Ensure white background (Tesseract psm 10 expects black text on white)
    if np.mean(binary) < 128:
        binary = cv2.bitwise_not(binary)

    # Generous padding — Tesseract needs context around isolated characters
    padded = cv2.copyMakeBorder(binary, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)
    return padded


def _read_field_char_by_char(aligned_image, bbox, num_chars: int):
    """
    Splits the field crop into individual character cells (one per column)
    and reads each cell independently, trying multiple Tesseract PSM modes.

    Key: binarizes the FULL crop globally first (global Otsu preserves thin
    digits like '1'), then splits cells from the binary image.
    This avoids grid separator lines being misread as extra digits.
    """
    import pytesseract  # type: ignore

    if num_chars <= 0:
        return ""

    x, y, w, h = bbox[:4]
    crop = aligned_image[y:y+h, x:x+w]
    if crop.size == 0:
        return ""

    # Step 1: Global binarization on the full crop (scale=4 for good resolution)
    binary_full = _preprocess_full_crop(crop, scale=4)
    bh, bw = binary_full.shape
    scaled_cell_w = bw // num_chars
    if scaled_cell_w <= 6:
        return "?" * num_chars

    digits = []
    psm_configs = [
        "--psm 10 --oem 3 -c tessedit_char_whitelist=0123456789",
        "--psm 8  --oem 3 -c tessedit_char_whitelist=0123456789",
        "--psm 13 --oem 3 -c tessedit_char_whitelist=0123456789",
        "--psm 6  --oem 3 -c tessedit_char_whitelist=0123456789",
    ]

    for i in range(num_chars):
        # Shave 3px each side at scaled resolution (removes grid line remnants)
        x1 = i * scaled_cell_w + 3
        x2 = (i + 1) * scaled_cell_w - 3
        cell_binary = binary_full[:, x1:x2]
        if cell_binary.size == 0:
            digits.append("?")
            continue

        # Further upscale the already-binary cell for Tesseract
        ch, cw = cell_binary.shape
        cell_big = cv2.resize(cell_binary, (cw * 2, ch * 2), interpolation=cv2.INTER_NEAREST)

        # Pad generously
        padded = cv2.copyMakeBorder(cell_big, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)

        digit = ""
        for cfg in psm_configs:
            raw = pytesseract.image_to_string(padded, config=cfg).strip()
            candidate = "".join(c for c in raw if c.isalnum())
            if candidate:
                digit = candidate[0]  # Take only first char (single-cell crop)
                break

        digits.append(digit if digit else "?")

    return "".join(digits)


def _read_field_word(aligned_image, bbox, is_digit_field: bool):
    """
    Reads the entire field crop as a single word (psm 7) — used for
    alphanumeric fields like enrollment number, branch code.
    Uses 4x upscale + Otsu binarization.
    """
    import pytesseract  # type: ignore

    x, y, w, h = bbox[:4]
    crop = aligned_image[y:y+h, x:x+w]
    if crop.size == 0:
        return ""
    gray = crop[:, :, 2] if len(crop.shape) == 3 else crop

    big = cv2.resize(gray, (w * 4, h * 4), interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(binary) < 128:
        binary = cv2.bitwise_not(binary)
    padded = cv2.copyMakeBorder(binary, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)

    if is_digit_field:
        cfg = "--psm 7 --oem 3 -c tessedit_char_whitelist=0123456789"
    else:
        cfg = "--psm 7 --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

    raw = pytesseract.image_to_string(padded, config=cfg).strip()
    return "".join(c for c in raw if c.isalnum()).upper()


def init_ocr():
    """
    Initializes the OCR backend in priority order:
      1. Tesseract (best for small digit-only crops, works offline)
      2. PaddleOCR
      3. EasyOCR
      4. Fallback (OMR-assisted)
    """
    global _easyocr_reader, _paddle_ocr, _tesseract_available

    # 1. Try Tesseract
    try:
        import pytesseract  # type: ignore

        # Point to the Windows install path
        if os.path.exists(_TESSERACT_CMD):
            pytesseract.pytesseract.tesseract_cmd = _TESSERACT_CMD

        # Quick smoke-test
        test_img = np.full((50, 100), 255, dtype=np.uint8)
        pytesseract.image_to_string(test_img, config="--psm 7 --oem 3 -c tessedit_char_whitelist=0123456789")
        _tesseract_available = True
        print("[htr] Initialized Tesseract OCR successfully. Running in Tesseract digit mode!")
        return "tesseract"
    except Exception as e:
        print(f"[htr] Tesseract not available: {e}")

    # 2. Try PaddleOCR
    try:
        from paddleocr import PaddleOCR  # type: ignore
        _paddle_ocr = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
        print("[htr] Initialized PaddleOCR successfully.")
        return "paddleocr"
    except ImportError:
        pass

    # 3. Try EasyOCR
    try:
        import easyocr  # type: ignore
        _easyocr_reader = easyocr.Reader(['en'], gpu=False)
        print("[htr] Initialized EasyOCR successfully.")
        return "easyocr"
    except ImportError:
        pass

    print("[htr] Warning: No ML engine available. Standard fallback mode enabled.")
    return "fallback"


def extract_handwritten_text(aligned_image, bbox, expected_val_from_omr=None, field_name=None):
    """
    Crops the Region of Interest and extracts handwritten characters.

    Backend priority:
      1. Tesseract — char-by-char (psm 10) for digit fields,
                     word mode (psm 7) for alphanumeric fields.
      2. PaddleOCR (2x upscale + red-channel dropout).
      3. EasyOCR (same preprocessing).
      4. OMR-assisted fallback (returns OMR value when no ML engine available).
    """
    global _easyocr_reader, _paddle_ocr, _tesseract_available

    is_digit_field = field_name and field_name.lower() in _DIGIT_ONLY_FIELDS
    explicit_num_chars = bbox[4] if len(bbox) >= 5 else None

    # ── 1. Tesseract (Primary) ───────────────────────────────────────────────
    if _tesseract_available:
        try:
            if is_digit_field and (explicit_num_chars or expected_val_from_omr):
                # Use char-by-char mode: priority to explicit_num_chars
                num_chars = explicit_num_chars or len((expected_val_from_omr or "").replace("?", "0"))
                result = _read_field_char_by_char(aligned_image, bbox, num_chars)
            elif is_digit_field:
                # Word mode if OMR value not available
                result = _read_field_word(aligned_image, bbox, is_digit_field=True)
            else:
                # Alphanumeric word mode (enrollment, branch code, paper code)
                result = _read_field_word(aligned_image, bbox, is_digit_field=False)

            clean = _apply_field_rules(result, field_name)

            # For digit fields: NEVER fall back to word mode — the separator lines
            # between cells always pollute the full-crop read (e.g. 018 → 0118).
            # Return char-by-char result directly, even if some cells gave '?'.
            if clean:
                return clean

        except Exception as e:
            print(f"[htr] Tesseract inference error: {e}")

    # ── 2. PaddleOCR fallback ────────────────────────────────────────────────
    if _paddle_ocr is not None:
        try:
            x, y, w, h = bbox[:4]
            crop = aligned_image[y:y+h, x:x+w]
            gray = crop[:, :, 2] if len(crop.shape) == 3 else crop
            gray_3ch = cv2.merge([gray, gray, gray])
            resized = cv2.resize(gray_3ch, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)

            result = _paddle_ocr.ocr(resized, cls=True)
            if result and result[0]:
                text = "".join([line[1][0] for line in result[0]]).strip()
                clean_text = "".join([c for c in text if c.isalnum()]).upper()
                if clean_text:
                    return _apply_field_rules(clean_text, field_name)
        except Exception as e:
            print(f"[htr] PaddleOCR inference error: {e}")

    # ── 3. EasyOCR fallback ──────────────────────────────────────────────────
    if _easyocr_reader is not None:
        try:
            x, y, w, h = bbox[:4]
            crop = aligned_image[y:y+h, x:x+w]
            gray = crop[:, :, 2] if len(crop.shape) == 3 else crop
            gray_3ch = cv2.merge([gray, gray, gray])
            resized = cv2.resize(gray_3ch, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)

            result = _easyocr_reader.readtext(resized)
            if result:
                text = "".join([res[1] for res in result]).strip()
                clean_text = "".join([c for c in text if c.isalnum()]).upper()
                if clean_text:
                    return _apply_field_rules(clean_text, field_name)
        except Exception as e:
            print(f"[htr] EasyOCR inference error: {e}")

    # ── 4. OMR-Assisted Fallback (No ML Engine) ──────────────────────────────
    if expected_val_from_omr is not None:
        simulated = expected_val_from_omr.replace("?", "").replace("X", "").replace("_", "")

        if field_name in ["valuer_marks", "head_valuer_marks"]:
            simulated = simulated.rjust(3, "_")

        return simulated

    return "OCR_FALLBACK"