import os
import cv2
import pandas as pd
import numpy as np
from datetime import datetime
from flask import Flask, request, jsonify, send_file
from werkzeug.utils import secure_filename
import io

# Import pipeline components
from unified_pipeline import UnifiedPipelineOrchestrator

app = Flask(__name__, static_folder='static', static_url_path='/static')
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'input')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize pipeline orchestrator globally
orchestrator = UnifiedPipelineOrchestrator()

# Column specifications based on requested filtering
CANDIDATE_COLS = [
    "Barcode", "Timestamp", "Branch Code (OMR)", "Branch Code (Handwritten)", "Branch Code (Validated)",
    "Paper Code (OMR)", "Paper Code (Handwritten)", "Paper Code (Validated)",
    "Candidate Enrollment Number (OMR)", "Candidate Enrollment Number (Handwritten)", "Candidate Enrollment Number (Validated)",
    "Regular/Ex (OMR)", "Validation Status", "Validation Warnings"
]

EVALUATOR_COLS = [
    "Barcode", "Timestamp", "Head Valuer Marks (OMR)", "Head Valuer Marks (Handwritten)", "Head Valuer Marks (Validated)",
    "Valuer Marks (OMR)", "Valuer Marks (Handwritten)", "Valuer Marks (Validated)",
    "Answer Book Sr No (OMR)", "Answer Book Sr No (Handwritten)", "Answer Book Sr No (Validated)",
    "Validation Status", "Validation Warnings"
]

def process_files(files, sheet_type_filter):
    """Process uploaded files and return raw results."""
    raw_results = []
    
    for file in files:
        if file.filename == '':
            continue
            
        filename = secure_filename(file.filename)
        if not filename:
            continue
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        ext = os.path.splitext(filename)[1].lower()
        if ext == ".pdf":
            try:
                import fitz
                doc = fitz.open(filepath)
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
            img = cv2.imread(filepath)
            if img is not None:
                res = orchestrator.process_image(img, filename)
                raw_results.append(res)
                
    # Filter by required sheet type (PART1 or PART3)
    filtered = [r for r in raw_results if r.get("Sheet Type") == sheet_type_filter]
    return filtered

def convert_to_csv_bytes(data, columns):
    """Convert list of dicts to CSV bytes using pandas."""
    if not data:
        df = pd.DataFrame(columns=columns)
    else:
        df = pd.DataFrame(data)
        # Add missing columns with None/NaN to ensure schema matches
        for col in columns:
            if col not in df.columns:
                df[col] = None
        # Reorder and filter columns
        df = df[columns]
        
    # Format for excel padding (optional, matching original logic)
    for col in df.columns:
        if col in ["Validation Status", "Validation Warnings", "Timestamp", "Barcode"]:
            continue
        # df[col] = df[col].apply(lambda x: f'="{x}"' if pd.notnull(x) else x)

    output = io.BytesIO()
    df.to_csv(output, index=False)
    output.seek(0)
    return output

@app.after_request
def add_headers(response):
    response.headers['Access-Control-Expose-Headers'] = 'Content-Disposition'
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, post-check=0, pre-check=0, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

@app.route('/')
def index():
    # Serve static index.html
    return app.send_static_file('index.html')

@app.route('/api/process/sheet1', methods=['POST'])
def process_candidates():
    if 'files' not in request.files:
        return jsonify({"error": "No files provided"}), 400
        
    files = request.files.getlist('files')
    data = process_files(files, sheet_type_filter="PART1")
    
    csv_bytes = convert_to_csv_bytes(data, CANDIDATE_COLS)
    
    return send_file(
        csv_bytes,
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"sheet1_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )

@app.route('/api/process/sheet2', methods=['POST'])
def process_evaluators():
    if 'files' not in request.files:
        return jsonify({"error": "No files provided"}), 400
        
    files = request.files.getlist('files')
    data = process_files(files, sheet_type_filter="PART3")
    
    csv_bytes = convert_to_csv_bytes(data, EVALUATOR_COLS)
    
    return send_file(
        csv_bytes,
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"sheet2_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )

@app.route('/api/merge', methods=['POST'])
def merge_csvs():
    if 'candidate_csv' not in request.files or 'evaluator_csv' not in request.files:
        return jsonify({"error": "Both candidate_csv and evaluator_csv must be provided"}), 400
        
    cand_file = request.files['candidate_csv']
    eval_file = request.files['evaluator_csv']
    
    try:
        df_cand = pd.read_csv(cand_file, dtype={'Barcode': str})
        df_eval = pd.read_csv(eval_file, dtype={'Barcode': str})

        if 'Barcode' not in df_cand.columns or 'Barcode' not in df_eval.columns:
            return jsonify({"error": "Both CSV files must contain a 'Barcode' column"}), 400

        df_cand['Barcode'] = df_cand['Barcode'].fillna('').astype(str)
        df_eval['Barcode'] = df_eval['Barcode'].fillna('').astype(str)

        # Outer join on Barcode
        merged_df = pd.merge(df_cand, df_eval, on="Barcode", how="outer", suffixes=('_Cand', '_Eval'))
        
        output = io.BytesIO()
        merged_df.to_csv(output, index=False)
        output.seek(0)
        
        return send_file(
            output,
            mimetype="text/csv",
            as_attachment=True,
            download_name=f"merged_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=False, host='127.0.0.1', port=5000)
