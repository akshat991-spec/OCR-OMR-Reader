# Alphanumeric OMR & Handwritten OCR Evaluation Pipeline

A high-precision image processing and computer vision pipeline designed to scan, classify, decode, and validate candidate data sheets (Part-I) and evaluation marks sheets (Part-III). This pipeline uses OpenCV for anchor-based alignment and OMR bubble intensity analysis, Tesseract OCR (`pytesseract`) as the primary handwritten text recognition (HTR) engine (with optional PaddleOCR/EasyOCR fallbacks), and a Flask web interface with built-in audit cross-validation.

---

## Features

- **Decentralized Anchor Alignment**: Robustly aligns warped or skewed scans to standard templates using localized visual search:
  - **Part-I (Candidate Sheets)**: Aligned via 3 circular anchors.
  - **Part-III (Evaluation Sheets)**: Aligned via 4 circular anchors.
- **Barcode Auto-Decoding**: Uses `pyzbar` with multiple fallback image preprocessors (CLAHE, upsampling, Otsu binarization) to decode sheet barcodes.
- **Color Dropout & Intensity-based OMR**: Filters out red/pink gridlines and evaluates bubble shading column-by-column, resolving double-shading issues.
- **Dynamic OCR/HTR Engine Integration**: Supports multiple backends for handwritten text recognition:
  - **Tesseract OCR (`pytesseract`)** (Primary engine — char-by-char and word mode)
  - **PaddleOCR** (Optional fallback)
  - **EasyOCR** (Optional fallback)
  - **OMR-Assisted Precision Fallback** (Used when no external OCR engine is available)
- **Cross-Validation & Audit System**: Digit-by-digit validation comparing OMR readings with handwritten inputs, resolving conflicts, and outputting consolidated results.
- **Date-based Auditable CSV Output**: Consolidates results into a single daily report named `[DD_MM_YYYY].csv` (or `[DD_MM_YYYY]_validated.csv` for the unified pipeline).

---

## Directory Structure

```
Project-1/
│
├── app.py                    # Flask web server & REST API endpoints
├── config.py                 # Centralized pipeline variables & thresholds
├── main.py                   # Consolidated batch execution pipeline
├── unified_pipeline.py       # Full unified orchestrator & validation runner
├── requirements.txt          # Python dependencies
│
├── static/                   # Web UI (HTML, CSS, JS, favicon)
│   ├── index.html
│   ├── styles.css
│   ├── script.js
│   └── favicon.png
│
├── sheets/
│   ├── part1_config.py       # Coordinates for Part-I (Candidate) fields
│   └── part3_config.py       # Coordinates for Part-III (Evaluation) fields
│
├── utils/
│   ├── barcode.py            # Barcode processing & decoding strategies
│   ├── preprocessor.py       # Sheet alignment & warping calculations
│   ├── omr_reader.py         # Grayscale bubble intensity reading
│   ├── htr.py                # Handwritten text recognition wrappers
│   └── validator.py          # Part-I and Part-III business validation rules
│
├── input/                    # Raw scans (PDFs, images) to process
├── output/                   # Processed CSV sheets & reports
└── debug/                    # Visual inspection debug outputs (aligned crops)
```

---

## Installation & Setup

### 1. Prerequisites

Before running the Python code, you must install the required system-level dependencies.

#### **Tesseract OCR (HTR engine dependency)**
* **Windows**: Download and install the binary installer from [UB-Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki). Add the installation path (typically `C:\Program Files\Tesseract-OCR`) to your system environment variables (`PATH`), or specify it directly in your python environment.
* **macOS**: Install via Homebrew: `brew install tesseract`
* **Linux**: Install via APT: `sudo apt install tesseract-ocr`

#### **ZBar (Barcode reader dependency)**
* **Windows**: Ensure the `zbar` DLLs are accessible (packaged with `pyzbar` or install zbar window tools).
* **macOS**: Install via Homebrew: `brew install zbar`
* **Linux**: Install via APT: `sudo apt install libzbar0`

---

### 2. Python Dependencies

Clone this project to your local workspace, navigate to the `Project-1` folder, and install the dependencies listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

*(Note: Depending on your system configuration, you might need to install `torch` separately if you plan to use `easyocr` with GPU acceleration.)*

---

## Running the Pipelines

### Option A: Interactive Command Line & Native Dialogs (`main.py`)
This script processes batches of images/PDFs and generates consolidated candidate CSV files in the `output/` folder.

To run:
```bash
python main.py
```
- **File Picker Option**: On Windows, the system will prompt if you want to use the native Windows file explorer to select sheets.
- **Output**: Writes all processed candidate entries into a single CSV named after the run date: `output/[DD_MM_YYYY].csv`.

### Option B: Unified Auditing Pipeline (`unified_pipeline.py`)
This script operates on files located in the `input/` folder and performs cross-validation and discrepancy auditing:

To run:
```bash
python unified_pipeline.py
```
- Place input scans/PDFs inside the `Project-1/input/` directory.
- **Output**: Logs audit results, lists flagged discrepancies (e.g. OMR vs. HTR mismatches) on the console, and writes the consolidated auditable CSV to `output/[DD_MM_YYYY]_validated.csv`.

---

### Option C: Web Interface (`app.py`)
Start the Flask web app to upload sheets via drag-and-drop, generate CSVs, and merge candidate + evaluator reports in the browser:

```bash
python app.py
```
Then open `http://127.0.0.1:5000` in your browser.

---

## Configuration Tuning (`config.py`)

You can customize the pipeline's behavior by editing the values in `config.py`:
- `FILL_THRESHOLD`: Grayscale intensity limit (default: `140`). Lowering this makes the pipeline require darker strokes to mark a bubble as filled.
- `BUBBLE_RADIUS`: Search radius for bubble circle calculations (default: `5`).
- `PART1_CANVAS_SIZE` & `PART3_CANVAS_SIZE`: Resolution standardizations for warping alignment logic.
