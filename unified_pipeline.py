import cv2
import numpy as np
import os
import pandas as pd
from datetime import datetime

import config
import utils.barcode as bc
import utils.preprocessor as prep
import sheets.part1_config as p1_cfg
import sheets.part3_config as p3_cfg
import utils.omr_reader
import utils.htr as htr

# ==============================================================================
# COMPONENT 1: OMR Bubble Detector (OpenCV, no ML)
# ==============================================================================
class OMRBubbleDetector:
    """
    Evaluates OMR bubble grids column-by-column using pure OpenCV/mathematical
    intensity thresholding. Resolves double-shading by selecting the darkest bubble
    and handles completely unshaded columns gracefully.
    """
    def __init__(self, fill_threshold=config.FILL_THRESHOLD, bubble_radius=config.BUBBLE_RADIUS):
        self.fill_threshold = fill_threshold
        self.bubble_radius = bubble_radius

    def check_bubble_mean(self, image, cx, cy):
        """
        Calculates the average grayscale pixel intensity in a circular bubble region.
        Includes a local sub-pixel center search to tolerate scanning warp/shifts.
        """
        h, w = image.shape[:2]
        best_mean = 255.0
        
        # Local search window (accounts for scanning warping/skew offsets)
        for dx in range(-6, 7):
            for dy in range(-6, 7):
                test_cx = cx + dx
                test_cy = cy + dy
                
                x1 = max(0, int(test_cx - self.bubble_radius))
                x2 = min(w, int(test_cx + self.bubble_radius + 1))
                y1 = max(0, int(test_cy - self.bubble_radius))
                y2 = min(h, int(test_cy + self.bubble_radius + 1))
                
                crop = image[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                # Color dropout: extract the Red channel (index 2) to eliminate pink/red gridlines
                gray = crop[:, :, 2] if len(crop.shape) == 3 else crop
                
                mask = np.zeros(gray.shape, dtype=np.uint8)
                cv2.circle(mask, (crop.shape[1] // 2, crop.shape[0] // 2), self.bubble_radius - 1, 255, -1)
                
                mean_val = cv2.mean(gray, mask=mask)[0]
                if mean_val < best_mean:
                    best_mean = mean_val
                    
        return float(best_mean)

    def detect_grid_digits(self, aligned_image, grid_config):
        """
        Decodes an OMR grid column-by-column. 
        If multiple bubbles are filled, selects the darkest. If none, returns None ('?').
        """
        columns = grid_config["columns"]
        start_y = grid_config["start_y"]
        dy = grid_config["dy"]
        column_types = grid_config["column_types"]
        
        decoded_chars = []
        
        for c_idx, cx in enumerate(columns):
            col_type = column_types[c_idx]
            num_rows = grid_config["rows_alpha"] if col_type == "alpha" else grid_config["rows_numeric"]
            
            means = []
            for r in range(num_rows):
                cy = start_y + r * dy
                means.append(self.check_bubble_mean(aligned_image, cx, cy))
                
            # Sort bubbles from darkest (lowest mean value) to lightest
            sorted_indices = sorted(range(len(means)), key=lambda i: means[i])
            darkest_idx = sorted_indices[0]
            second_darkest_idx = sorted_indices[1]
            
            # 1. Bubble is shaded if darkest mean is below the threshold
            if means[darkest_idx] < self.fill_threshold:
                # 2. Check for double shading (conflict)
                if means[second_darkest_idx] < self.fill_threshold and (means[second_darkest_idx] - means[darkest_idx] < 35):
                    # Robust handling: resolve by taking the absolute darkest bubble
                    darkest_char = config.ALPHA_CHARS[darkest_idx] if col_type == "alpha" else str(darkest_idx)
                    print(f"[OMR Detector] Double-shading resolved: chose darkest row {darkest_char} over row {second_darkest_idx}")
                    decoded_chars.append(darkest_char)
                else:
                    val = config.ALPHA_CHARS[darkest_idx] if col_type == "alpha" else str(darkest_idx)
                    decoded_chars.append(val)
            else:
                # 3. Unshaded fallback
                decoded_chars.append("?") # None / Unshaded
                
        return "".join(decoded_chars)





# ==============================================================================
# COMPONENT 3: Cross Validation & Conflict Resolution
# ==============================================================================
class CrossValidator:
    """
    Cross-checks OMR bubble detections against Tesseract HTR predictions.
    Resolves minor systematic confusions, flags major mismatches, and outputs
    auditable extraction results.
    """
    def __init__(self):
        # Alphanumeric systematic handwriting confusion corrections
        self.digit_corrections = {
            'O': '0', 'Q': '0', 'U': '0', 'D': '0',
            'I': '1', 'L': '1', 'H': '1',
            'Z': '2', 'T': '2',
            'S': '5',
            'G': '6',
            'B': '8', 'W': '8',
        }
        self.digit_only_fields = {
            "paper_code", "valuer_marks", "head_valuer_marks",
            "answer_book_sr_no", "semester", "year"
        }

    def apply_digit_corrections(self, text, field_name):
        """
        Applies OCR-to-digit translation rules for numerical fields.
        """
        if field_name and field_name.lower() in self.digit_only_fields:
            return "".join(self.digit_corrections.get(c, c) for c in text)
        return text

    def cross_validate_field(self, omr_val, htr_val, field_name):
        """
        Cross-checks OMR bubble value vs. Tesseract HTR value digit-by-digit.
        '?' in HTR means that cell was unreadable — treated as 'unverified', NOT a mismatch.

        Returns: (validated_string, status_string, warning_string)
        """
        # Apply letter→digit corrections (e.g. S→5, O→0)
        cleaned_htr = self.apply_digit_corrections(htr_val or "", field_name).upper()
        cleaned_omr = (omr_val or "").upper()

        # Strip OMR placeholders for comparison
        clean_omr = cleaned_omr.replace("?", "").replace("X", "").replace("_", "")
        clean_htr = cleaned_htr.replace("?", "").replace("X", "").replace("_", "")

        # ── Scenario 1: OMR itself has conflicts/blanks, HTR is clean ──────────
        if ("?" in cleaned_omr or "X" in cleaned_omr) and clean_htr:
            warn = f"Resolved shaded bubble conflict in {field_name} using HTR reading: '{clean_htr}'"
            return clean_htr, "SUCCESS", warn

        # ── Scenario 2: Digit-by-digit comparison for digit fields ─────────────
        is_digit_field = field_name and field_name.lower() in self.digit_only_fields
        if is_digit_field and clean_omr and cleaned_htr:
            # Align by position (OMR is ground truth for length)
            conflicts = []
            verified_positions = 0

            for i, omr_ch in enumerate(cleaned_omr):
                if i < len(cleaned_htr):
                    htr_ch = cleaned_htr[i]
                    if htr_ch == "?":
                        continue  # Unreadable — skip, don't flag
                    verified_positions += 1
                    if htr_ch != omr_ch:
                        conflicts.append(f"pos {i+1}: OMR='{omr_ch}' HTR='{htr_ch}'")

            if not conflicts:
                # All readable positions match (or all were unreadable)
                unreadable = cleaned_htr.count("?")
                if unreadable > 0:
                    warn = f"{field_name}: {unreadable} digit(s) unverifiable by HTR (OCR returned '?')"
                    return clean_omr, "SUCCESS", warn
                return clean_omr, "SUCCESS", ""

            # Real conflict found in readable positions → flag it
            conflict_str = ", ".join(conflicts)
            warn = (f"{field_name} mismatch: OMR='{cleaned_omr}' vs HTR='{cleaned_htr}' "
                    f"[conflicts at {conflict_str}]")
            return cleaned_omr, "FLAGGED", warn

        # ── Scenario 3: Full string match (alphanumeric fields) ────────────────
        if clean_omr == clean_htr and clean_omr:
            return clean_omr, "SUCCESS", ""

        # ── Scenario 4: Full string mismatch ───────────────────────────────────
        if clean_omr and clean_htr:
            warn = f"{field_name} mismatch: OMR='{cleaned_omr}' vs HTR='{cleaned_htr}'"
            return clean_omr, "FLAGGED", warn

        # ── Scenario 5: HTR completely empty ───────────────────────────────────
        return clean_omr, "SUCCESS", ""



# ==============================================================================
# PIPELINE ORCHESTRATOR
# ==============================================================================
class UnifiedPipelineOrchestrator:
    """
    Main orchestrator coordinating sheet loading, anchor-based alignment,
    barcode decoding, OMR reading, Tesseract HTR, and cross-validation.
    """
    def __init__(self):
        self.omr_detector = OMRBubbleDetector()
        self.validator = CrossValidator()
        # Initialize Tesseract (or fallback OCR engine) once at startup
        self._ocr_engine = htr.init_ocr()
        print(f"[Pipeline] HTR engine: {self._ocr_engine}")

    def process_image(self, img_bgr, filename):
        """
        Processes a single BGR OpenCV image page.
        """
        # 1. Barcode Decoding
        barcode = bc.decode_barcode(img_bgr)
        print(f"\nProcessing {filename} | Barcode: {barcode}")
        
        # 2. Alignment & Classification
        sheet_type = None
        aligned = None
        
        try:
            aligned = prep.align_sheet_part3(img_bgr)
            sheet_type = "PART3"
            print("  --> Classified sheet as PART-III (Evaluation Sheet)")
        except Exception:
            try:
                aligned = prep.align_sheet_part1(img_bgr)
                sheet_type = "PART1"
                print("  --> Classified sheet as PART-I (Candidate Data Sheet)")
            except Exception as e:
                print(f"  [Error] Alignment failed: {e}")
                
        if not sheet_type:
            return {
                "Barcode": barcode,
                "Sheet Type": "Unknown",
                "Validation Status": "FAIL",
                "Validation Warnings": ["Anchor alignment failed"],
                "File": filename
            }
            
        # Save aligned image in debug folder
        cv2.imwrite(os.path.join(config.DEBUG_DIR, f"aligned_{filename}"), aligned)
        
        data = {
            "Barcode": barcode,
            "Sheet Type": sheet_type,
            "File": filename,
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        warnings = []
        flagged_fields = []
        
        # 3. Extraction and Cross-Validation
        if sheet_type == "PART1":
            # Extract Branch, Paper Code, and Enrollment Number
            for name, grid in p1_cfg.OMR_GRIDS.items():
                omr_val = self.omr_detector.detect_grid_digits(aligned, grid)
                if name == "enrollment_number" and len(omr_val) == 12:
                    omr_val = omr_val[:5] + omr_val[6:] # Strip design spacer

                bbox = p1_cfg.HANDWRITTEN_CROPS[name]
                # Use Tesseract HTR (via htr.py)
                htr_val = htr.extract_handwritten_text(
                    aligned, bbox,
                    expected_val_from_omr=omr_val,
                    field_name=name
                )

                # Cross-validate
                val_val, status, warn = self.validator.cross_validate_field(omr_val, htr_val, name)

                display_name = name.replace('_', ' ').title()
                data[f"{display_name} (OMR)"] = omr_val
                data[f"{display_name} (Handwritten)"] = htr_val
                data[f"{display_name} (Validated)"] = val_val

                if name == "enrollment_number":
                    data["Candidate Enrollment Number (OMR)"] = omr_val
                    data["Candidate Enrollment Number (Handwritten)"] = htr_val
                    data["Candidate Enrollment Number (Validated)"] = val_val

                if status == "FLAGGED":
                    flagged_fields.append(name)
                if warn:
                    warnings.append(warn)
                    
            # Capture regular/ex OMR
            reg_ex = utils.omr_reader.read_regular_ex(aligned, p1_cfg.REGULAR_BUBBLE, p1_cfg.EX_BUBBLE) if hasattr(utils.omr_reader, 'read_regular_ex') else "BLANK"
            data["Regular/Ex (OMR)"] = reg_ex
            
        elif sheet_type == "PART3":
            # Extract Head Valuer, Valuer, and Answer Book Sr No
            for name, grid in p3_cfg.OMR_GRIDS.items():
                omr_val = self.omr_detector.detect_grid_digits(aligned, grid)
                bbox = p3_cfg.HANDWRITTEN_CROPS[name]
                # Use Tesseract HTR (via htr.py)
                htr_val = htr.extract_handwritten_text(
                    aligned, bbox,
                    expected_val_from_omr=omr_val,
                    field_name=name
                )

                # Cross-validate
                val_val, status, warn = self.validator.cross_validate_field(omr_val, htr_val, name)

                data[f"{name.replace('_', ' ').title()} (OMR)"] = omr_val
                data[f"{name.replace('_', ' ').title()} (Handwritten)"] = htr_val
                data[f"{name.replace('_', ' ').title()} (Validated)"] = val_val

                if status == "FLAGGED":
                    flagged_fields.append(name)
                if warn:
                    warnings.append(warn)
                    
        data["Validation Status"] = "FLAGGED" if flagged_fields else "SUCCESS"
        data["Validation Warnings"] = warnings
        data["Flagged Fields"] = flagged_fields
        return data


# ==============================================================================
# BATCH PDF/IMAGE PROCESSOR
# ==============================================================================
def run_unified_pipeline(file_paths):
    """
    Renders PDFs or images, runs the orchestrator, and saves auditable CSV results.
    """
    orchestrator = UnifiedPipelineOrchestrator()
    raw_results = []
    
    for path in file_paths:
        filename = os.path.basename(path)
        ext = os.path.splitext(filename)[1].lower()
        
        if ext == ".pdf":
            try:
                import fitz # PyMuPDF
                doc = fitz.open(path)
                for page_num in range(len(doc)):
                    page = doc.load_page(page_num)
                    pix = page.get_pixmap(matrix=fitz.Matrix(2.5, 2.5))
                    img_data = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
                    img_bgr = cv2.cvtColor(img_data, cv2.COLOR_RGBA2BGR) if pix.n == 4 else cv2.cvtColor(img_data, cv2.COLOR_RGB2BGR)
                    
                    res = orchestrator.process_image(img_bgr, f"{os.path.splitext(filename)[0]}_page_{page_num+1}.png")
                    raw_results.append(res)
            except Exception as e:
                print(f"Error processing PDF {filename}: {e}")
        else:
            img = cv2.imread(path)
            if img is not None:
                res = orchestrator.process_image(img, filename)
                raw_results.append(res)
                
    # Combine Part-I and Part-III data sharing the same Barcode
    records = {}
    for res in raw_results:
        barcode = res.get("Barcode")
        if not barcode:
            barcode = f"UNKNOWN_{res.get('File')}"
            
        if barcode not in records:
            records[barcode] = {
                "Barcode": barcode,
                "Timestamp": res.get("Timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                # Part-I fields
                "Branch Code (OMR)": None,
                "Branch Code (Handwritten)": None,
                "Branch Code (Validated)": None,
                "Paper Code (OMR)": None,
                "Paper Code (Handwritten)": None,
                "Paper Code (Validated)": None,
                "Candidate Enrollment Number (OMR)": None,
                "Candidate Enrollment Number (Handwritten)": None,
                "Candidate Enrollment Number (Validated)": None,
                "Part-I File": None,
                # Part-III fields
                "Head Valuer Marks (OMR)": None,
                "Head Valuer Marks (Handwritten)": None,
                "Head Valuer Marks (Validated)": None,
                "Valuer Marks (OMR)": None,
                "Valuer Marks (Handwritten)": None,
                "Valuer Marks (Validated)": None,
                "Answer Book Sr No (OMR)": None,
                "Answer Book Sr No (Handwritten)": None,
                "Answer Book Sr No (Validated)": None,
                "Part-III File": None,
                # Audit
                "Audit Status": "SUCCESS",
                "Audit Warnings": []
            }
            
        rec = records[barcode]
        
        # Merge warnings
        if res.get("Validation Warnings"):
            rec["Audit Warnings"] = rec.get("Audit Warnings", []) + res["Validation Warnings"]
        if res.get("Validation Status") == "FLAGGED":
            rec["Audit Status"] = "FLAGGED"
            
        if res.get("Sheet Type") == "PART1":
            rec["Part-I File"] = res.get("File")
            rec["Branch Code (OMR)"] = res.get("Branch Code (OMR)")
            rec["Branch Code (Handwritten)"] = res.get("Branch Code (Handwritten)")
            rec["Branch Code (Validated)"] = res.get("Branch Code (Validated)")
            rec["Paper Code (OMR)"] = res.get("Paper Code (OMR)")
            rec["Paper Code (Handwritten)"] = res.get("Paper Code (Handwritten)")
            rec["Paper Code (Validated)"] = res.get("Paper Code (Validated)")
            rec["Candidate Enrollment Number (OMR)"] = res.get("Candidate Enrollment Number (OMR)")
            rec["Candidate Enrollment Number (Handwritten)"] = res.get("Candidate Enrollment Number (Handwritten)")
            rec["Candidate Enrollment Number (Validated)"] = res.get("Candidate Enrollment Number (Validated)")
            
        elif res.get("Sheet Type") == "PART3":
            rec["Part-III File"] = res.get("File")
            rec["Head Valuer Marks (OMR)"] = res.get("Head Valuer Marks (OMR)")
            rec["Head Valuer Marks (Handwritten)"] = res.get("Head Valuer Marks (Handwritten)")
            rec["Head Valuer Marks (Validated)"] = res.get("Head Valuer Marks (Validated)")
            rec["Valuer Marks (OMR)"] = res.get("Valuer Marks (OMR)")
            rec["Valuer Marks (Handwritten)"] = res.get("Valuer Marks (Handwritten)")
            rec["Valuer Marks (Validated)"] = res.get("Valuer Marks (Validated)")
            rec["Answer Book Sr No (OMR)"] = res.get("Answer Book Sr No (OMR)")
            rec["Answer Book Sr No (Handwritten)"] = res.get("Answer Book Sr No (Handwritten)")
            rec["Answer Book Sr No (Validated)"] = res.get("Answer Book Sr No (Validated)")
            
    # Save CSVs
    excel_records = []
    for barcode, record in records.items():
        # Excel padding format
        excel_record = {}
        for k, v in record.items():
            if v is not None and (k.endswith(" (OMR)") or k.endswith(" (Handwritten)") or k.endswith(" (Validated)") or k == "Barcode"):
                excel_record[k] = f'="{v}"'
            else:
                excel_record[k] = v
        excel_records.append(excel_record)
        
        print(f"\n[Audit Report] Processing candidate: {barcode}")
        print(f"  --> Audit Status: {record['Audit Status']}")
        if record.get("Audit Warnings"):
            print("  --> Flagged Discrepancies:")
            for w in record["Audit Warnings"]:
                print(f"      * {w}")

    if excel_records:
        df = pd.DataFrame(excel_records)
        current_date = datetime.now().strftime("%d_%m_%Y")
        out_path = os.path.join(config.OUTPUT_DIR, f"{current_date}_validated.csv")
        df.to_csv(out_path, index=False)
        print(f"\n[Audit Report] Consolidated auditable records written successfully to: {out_path}")


if __name__ == "__main__":
    import glob
    input_dir = os.path.join(config.PROJECT_DIR, "input")
    pdfs = glob.glob(os.path.join(input_dir, "*.pdf"))
    if pdfs:
        run_unified_pipeline(pdfs)
    else:
        print("[Error] No PDF files found in input directory to run unified pipeline!")
