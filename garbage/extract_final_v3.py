import pdfplumber
import pandas as pd
import re
import os

# --- CONFIGURATION ---
PDF_FILENAME = "round 1 Maharashtra.pdf"
OUTPUT_FILENAME = "Maharashtra_Cutoffs_Complete.xlsx"

def get_column_centers(header_words):
    centers = {}
    for w in header_words:
        center = (w['x0'] + w['x1']) / 2
        centers[w['text']] = center
    return centers

def find_nearest_column(val_center, col_centers):
    if not col_centers: return None
    closest_col = min(col_centers.items(), key=lambda item: abs(item[1] - val_center))
    col_name, col_center_x = closest_col
    if abs(col_center_x - val_center) > 80: 
        return None
    return col_name

def parse_pdf_complete(pdf_path, output_path):
    if not os.path.exists(pdf_path):
        print(f"Error: File '{pdf_path}' not found.")
        return

    all_records = []
    print(f"Scanning {pdf_path}...")

    # Global Context
    ctx_college = ""
    ctx_branch = ""
    ctx_quota = ""
    current_col_centers = {}
    active_row = {}

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages):
            
            # VISUAL CROP: Ignore footer
            page_height = page.height
            footer_cutoff = page_height - 60 
            
            words = page.extract_words(x_tolerance=3, y_tolerance=3)
            valid_words = [w for w in words if w['bottom'] < footer_cutoff]
            if not valid_words: continue

            # Group into lines
            lines = []
            current_line = [valid_words[0]]
            for w in valid_words[1:]:
                if abs(w['top'] - current_line[-1]['top']) < 10:
                    current_line.append(w)
                else:
                    lines.append(current_line)
                    current_line = [w]
            lines.append(current_line)

            # --- HELPER: Save Row ---
            def save_active_row(p_idx):
                nonlocal active_row
                if not active_row: return
                stage = active_row.get("Stage", "I")
                
                for cat, values in active_row["Data"].items():
                    if not values: continue
                    full_text = " ".join(values)
                    
                    p_match = re.search(r'\(([\d\.]+)\)', full_text)
                    if p_match:
                        perc = p_match.group(1)
                        merit = full_text.replace(p_match.group(0), "").strip()
                    else:
                        merit = full_text.strip()
                    
                    merit = re.sub(r'[^0-9]', '', merit)
                    
                    if merit:
                        try:
                            if int(merit) < 800000: 
                                all_records.append({
                                    "College": ctx_college,
                                    "Branch": ctx_branch,
                                    "Quota": ctx_quota,
                                    "Stage": stage,
                                    "Category": cat,
                                    "Merit No": merit,
                                    "Percentile": perc,
                                    "Page": p_idx + 1
                                })
                        except: pass
                active_row = {}

            # --- PROCESS LINES ---
            skip_next_line = False

            for i, line_words in enumerate(lines):
                if skip_next_line:
                    skip_next_line = False
                    continue

                line_text = " ".join([w['text'] for w in line_words])

                # Filters
                if re.search(r'\d{2}/\d{2}/\d{4}', line_text): continue
                if "Status:" in line_text: continue 

                # 1. College
                if re.match(r'^\s*\d{4,5}\s*-\s*', line_text):
                    save_active_row(page_num)
                    ctx_college = line_text
                    ctx_branch = ""
                    current_col_centers = {} 
                    print(f"Page {page_num+1}: College -> {ctx_college[:40]}...")
                    continue

                # 2. Branch
                if re.match(r'^\s*\d{9,10}\s*-\s*', line_text):
                    save_active_row(page_num)
                    ctx_branch = line_text
                    ctx_quota = "State Level"
                    current_col_centers = {} 
                    continue

               # 3. Quota Headers (Exact 4-Way Split)
                
                # 3. Quota Headers (The Complete 5-Way Split)

                # Case 1: State Level (Check first as it is distinct)
                if "State Level" in line_text and len(line_text) < 30:
                    save_active_row(page_num)
                    ctx_quota = "State Level"
                    current_col_centers = {}
                    continue

                # Case 2: HU -> OHU (Home seat given to Outsider)
                elif "Home University Seats Allotted to Other Than Home University Candidates" in line_text:
                    save_active_row(page_num)
                    ctx_quota = "Home (Allocated to Other)"
                    current_col_centers = {}
                    continue

                # Case 3: OHU -> HU (Outsider seat given to Local) -- THE NEW ONE
                elif "Other Than Home University Seats Allotted to Home University Candidates" in line_text:
                    save_active_row(page_num)
                    ctx_quota = "Other (Allocated to Home)"
                    current_col_centers = {}
                    continue

                # Case 4: HU -> HU (Standard Home)
                elif "Home University Seats Allotted to Home University Candidates" in line_text:
                    save_active_row(page_num)
                    ctx_quota = "Home University"
                    current_col_centers = {}
                    continue

                # Case 5: OHU -> OHU (Standard Other)
                elif "Other Than Home University Seats Allotted to Other Than Home University Candidates" in line_text:
                    save_active_row(page_num)
                    ctx_quota = "Other University"
                    current_col_centers = {}
                    continue

                # 4. Header Detection (FIXED)
                # Now checks for EWS, TFWS, PWD, DEF explicitly
                is_header = False
                header_keywords = ["OPEN", "SC", "ST", "OBC", "NT", "VJ", "SBC", "TFWS", "EWS", "PWD", "DEF", "ORPHAN"]
                
                # Check if ANY keyword is in the line
                if any(k in line_text for k in header_keywords):
                     # Ensure it's not a data row (no long numbers)
                     if not re.search(r'\d{4,}', line_text): 
                         is_header = True

                if is_header:
                    save_active_row(page_num)
                    current_col_centers = get_column_centers(line_words)
                    
                    # Merge Logic
                    if i + 1 < len(lines):
                        next_line = lines[i+1]
                        next_text = " ".join([w['text'] for w in next_line])
                        merged_something = False
                        if not re.search(r'\d{4,}', next_text):
                            for nw in next_line:
                                nw_center = (nw['x0'] + nw['x1']) / 2
                                nearest = find_nearest_column(nw_center, current_col_centers)
                                if nearest and len(nw['text']) < 6:
                                    merged_something = True
                        if merged_something:
                            skip_next_line = True
                    continue

                # 5. Data Extraction
                if current_col_centers:
                    # Stage Detection
                    stage_marker = None
                    for w in line_words:
                        if w['text'] in ['I', 'II', 'III', 'IV']:
                            stage_marker = w['text']
                            break
                    
                    if stage_marker:
                        save_active_row(page_num)
                        active_row = {
                            "Stage": stage_marker,
                            "Data": {col: [] for col in current_col_centers}
                        }
                    
                    # Auto-Start Row (Fallback)
                    if not active_row and re.search(r'\d', line_text):
                         active_row = {
                            "Stage": "I",
                            "Data": {col: [] for col in current_col_centers}
                        }

                    if active_row:
                        for w in line_words:
                            if w['text'] in ['I', 'II', 'III', 'IV']: continue
                            w_center = (w['x0'] + w['x1']) / 2
                            nearest_col = find_nearest_column(w_center, current_col_centers)
                            if nearest_col:
                                active_row["Data"][nearest_col].append(w['text'])
            
            # Flush Page
            save_active_row(page_num)

    # --- SAVE ---
    if all_records:
        df = pd.DataFrame(all_records)

        # 1. Split College Column (Code vs Name)
        # We split at the first " - " occurrence
        df[['College Code', 'College Name']] = df['College'].str.split(' - ', n=1, expand=True)

        # 2. Split Branch Column (Code vs Name)
        df[['Branch Code', 'Branch Name']] = df['Branch'].str.split(' - ', n=1, expand=True)

        # 3. Clean Reorder (Optional but recommended)
        # This puts your new columns at the front
        cols_order = [
            'College Code', 'College Name', 
            'Branch Code', 'Branch Name', 
            'Quota', 'Stage', 'Category', 
            'Merit No', 'Percentile'
        ]
        # Select these columns safely
        final_cols = [c for c in cols_order if c in df.columns]
        df = df[final_cols]

        df.to_excel(output_path, index=False)
        print(f"SUCCESS! Extracted {len(df)} records.")
        print(f"File saved to: {output_path}")
    else:
        print("No data extracted.")

if __name__ == "__main__":
    parse_pdf_complete(PDF_FILENAME, OUTPUT_FILENAME)