def clean_string(s):
    if not s:
        return ""
    return "".join(c for c in s if c.isalnum()).upper()

def validate_part1(data):
    """
    Validates Part-I sheet results.
    Checks if OMR matches Handwritten, flags warnings, and checks length rules.
    """
    warnings = []
    status = "SUCCESS"
    
    # 1. Barcode check
    if not data.get("Barcode"):
        status = "FAIL"
        warnings.append("Barcode not decoded (Primary Key missing)")
        
    # 2. Branch Code
    br_omr_raw = data.get("Branch Code (OMR)") or ""
    br_omr = clean_string(br_omr_raw)
    br_hw = clean_string(data.get("Branch Code (Handwritten)"))
    if "?" in br_omr_raw:
        status = "WARNING" if status != "FAIL" else "FAIL"
        warnings.append("Branch Code OMR has blank columns")
    if "X" in br_omr_raw:
        status = "WARNING" if status != "FAIL" else "FAIL"
        warnings.append("Branch Code OMR has multiple marks")
    if br_omr != br_hw:
        status = "WARNING" if status != "FAIL" else "FAIL"
        warnings.append(f"Branch Code mismatch: OMR={br_omr} vs Handwritten={br_hw}")
        
    # 3. Paper Code
    pc_omr_raw = data.get("Paper Code (OMR)") or ""
    pc_omr = clean_string(pc_omr_raw)
    pc_hw = clean_string(data.get("Paper Code (Handwritten)"))
    if "?" in pc_omr_raw:
        status = "WARNING" if status != "FAIL" else "FAIL"
        warnings.append("Paper Code OMR has blank columns")
    if "X" in pc_omr_raw:
        status = "WARNING" if status != "FAIL" else "FAIL"
        warnings.append("Paper Code OMR has multiple marks")
    if pc_omr != pc_hw:
        status = "WARNING" if status != "FAIL" else "FAIL"
        warnings.append(f"Paper Code mismatch: OMR={pc_omr} vs Handwritten={pc_hw}")
        
    # 4. Enrollment Number
    en_omr_raw = data.get("Enrollment Number (OMR)") or ""
    en_omr = clean_string(en_omr_raw)
    en_hw = clean_string(data.get("Enrollment Number (Handwritten)"))
    if "?" in en_omr_raw:
        status = "WARNING" if status != "FAIL" else "FAIL"
        warnings.append("Enrollment Number OMR has blank columns")
    if "X" in en_omr_raw:
        status = "WARNING" if status != "FAIL" else "FAIL"
        warnings.append("Enrollment Number OMR has multiple marks")
    if en_omr != en_hw:
        status = "WARNING" if status != "FAIL" else "FAIL"
        warnings.append(f"Enrollment Number mismatch: OMR={en_omr} vs Handwritten={en_hw}")
    if len(en_omr) != 11:
        status = "WARNING" if status != "FAIL" else "FAIL"
        warnings.append(f"Invalid Enrollment Number length: {len(en_omr)} (expected 11)")
        
    # 5. Regular/Ex
    reg_ex = data.get("Regular/Ex (OMR)")
    if reg_ex in ["BLANK", "CONFLICT"]:
        status = "WARNING" if status != "FAIL" else "FAIL"
        warnings.append(f"Regular/Ex bubble is {reg_ex}")
        
    return status, "; ".join(warnings)

def validate_part3(data):
    """
    Validates Part-III sheet results.
    Checks Head Valuer and Valuer marks, cross-references them, and verifies Answer Book Sr No.
    """
    warnings = []
    status = "SUCCESS"
    
    if not data.get("Barcode"):
        status = "FAIL"
        warnings.append("Barcode not decoded (Primary Key missing)")
        
    # 1. Head Valuer Marks
    hvm_omr_raw = data.get("Head Valuer Marks (OMR)") or ""
    hvm_omr = clean_string(hvm_omr_raw)
    hvm_hw = clean_string(data.get("Head Valuer Marks (Handwritten)"))
    if "?" in hvm_omr_raw:
        status = "WARNING" if status != "FAIL" else "FAIL"
        warnings.append("Head Valuer Marks OMR has blank columns")
    if "X" in hvm_omr_raw:
        status = "WARNING" if status != "FAIL" else "FAIL"
        warnings.append("Head Valuer Marks OMR has multiple marks")
    if hvm_omr != hvm_hw:
        status = "WARNING" if status != "FAIL" else "FAIL"
        warnings.append(f"Head Valuer Marks mismatch: OMR={hvm_omr} vs Handwritten={hvm_hw}")
        
    # 2. Valuer Marks
    vm_omr_raw = data.get("Valuer Marks (OMR)") or ""
    vm_omr = clean_string(vm_omr_raw)
    vm_hw = clean_string(data.get("Valuer Marks (Handwritten)"))
    if "?" in vm_omr_raw:
        status = "WARNING" if status != "FAIL" else "FAIL"
        warnings.append("Valuer Marks OMR has blank columns")
    if "X" in vm_omr_raw:
        status = "WARNING" if status != "FAIL" else "FAIL"
        warnings.append("Valuer Marks OMR has multiple marks")
    if vm_omr != vm_hw:
        status = "WARNING" if status != "FAIL" else "FAIL"
        warnings.append(f"Valuer Marks mismatch: OMR={vm_omr} vs Handwritten={vm_hw}")
        
    # 3. Marks Cross-check
    # Head Valuer marks are typically final, but if they differ significantly from Valuer marks, flag warning
    try:
        hv_val = int(hvm_omr)
        v_val = int(vm_omr)
        if hv_val != v_val:
            status = "WARNING" if status != "FAIL" else "FAIL"
            warnings.append(f"Valuer and Head Valuer marks differ: Valuer={vm_omr} vs Head={hvm_omr}")
    except ValueError:
        pass
        
    # 4. Answer Book Sr No
    abs_omr_raw = data.get("Answer Book Sr No (OMR)") or ""
    abs_omr = clean_string(abs_omr_raw)
    abs_hw = clean_string(data.get("Answer Book Sr No (Handwritten)"))
    if "?" in abs_omr_raw:
        status = "WARNING" if status != "FAIL" else "FAIL"
        warnings.append("Answer Book Sr No OMR has blank columns")
    if "X" in abs_omr_raw:
        status = "WARNING" if status != "FAIL" else "FAIL"
        warnings.append("Answer Book Sr No OMR has multiple marks")
    if abs_omr != abs_hw:
        status = "WARNING" if status != "FAIL" else "FAIL"
        warnings.append(f"Answer Book Sr No mismatch: OMR={abs_omr} vs Handwritten={abs_hw}")
        
    return status, "; ".join(warnings)
