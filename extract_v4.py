import pdfplumber
import pandas as pd
import re
import os

# --- CONFIGURATION ---
ROOT_FOLDER = "cutoff"  # Folder containing your 2021, 2022, etc. subfolders
OUTPUT_FILENAME = "Master_Cutoff_Data.csv"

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
    # Strict tolerance to prevent column drift
    if abs(col_center_x - val_center) > 80: 
        return None
    return col_name

def parse_single_pdf(pdf_path, year, round_val):
    if not os.path.exists(pdf_path):
        print(f"Error: File '{pdf_path}' not found.")
        return []

    file_records = []
    print(f"   -> Scanning: {os.path.basename(pdf_path)} (Year: {year}, Round: {round_val})")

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
                    
                    # Regex to separate Percentile (in brackets) from Merit No
                    p_match = re.search(r'\(([\d\.]+)\)', full_text)
                    if p_match:
                        perc = p_match.group(1)
                        merit = full_text.replace(p_match.group(0), "").strip()
                    else:
                        perc = "" 
                        merit = full_text.strip()
                    
                    merit = re.sub(r'[^0-9]', '', merit)
                    
                    if merit:
                        try:
                            # 900000 is a safe upper limit for Merit Rank
                            if int(merit) < 900000: 
                                file_records.append({
                                    "Year": year,
                                    "Round": round_val,
                                    "College": ctx_college,
                                    "Branch": ctx_branch,
                                    "Quota": ctx_quota,
                                    "Stage": stage,
                                    "Category": cat,
                                    "Merit No": merit,
                                    "Percentile": perc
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

                # 1. College Detection
                if re.match(r'^\s*\d{4,5}\s*-\s*', line_text):
                    save_active_row(page_num)
                    ctx_college = line_text
                    ctx_branch = ""
                    current_col_centers = {} 
                    continue

                # 2. Branch Detection
                if re.match(r'^\s*\d{9,10}\s*-\s*', line_text):
                    save_active_row(page_num)
                    ctx_branch = line_text
                    ctx_quota = "State Level" 
                    current_col_centers = {} 
                    continue

                # 3. Quota Headers (5-Way Split)
                if "State Level" in line_text and len(line_text) < 30:
                    save_active_row(page_num)
                    ctx_quota = "State Level"
                    current_col_centers = {}
                    continue
                elif "Home University Seats Allotted to Other Than Home University Candidates" in line_text:
                    save_active_row(page_num)
                    ctx_quota = "Home (Allocated to Other)"
                    current_col_centers = {}
                    continue
                elif "Other Than Home University Seats Allotted to Home University Candidates" in line_text:
                    save_active_row(page_num)
                    ctx_quota = "Other (Allocated to Home)"
                    current_col_centers = {}
                    continue
                elif "Home University Seats Allotted to Home University Candidates" in line_text:
                    save_active_row(page_num)
                    ctx_quota = "Home University"
                    current_col_centers = {}
                    continue
                elif "Other Than Home University Seats Allotted to Other Than Home University Candidates" in line_text:
                    save_active_row(page_num)
                    ctx_quota = "Other University"
                    current_col_centers = {}
                    continue

                # 4. Header Detection
                is_header = False
                # Added 'PWDOPENH', 'LSCH' etc to cover the new screenshot variations
                header_keywords = ["OPEN", "SC", "ST", "OBC", "NT", "VJ", "SBC", "TFWS", "EWS", "PWD", "DEF", "ORPHAN", "LOPEN", "GOPEN"]
                
                if any(k in line_text for k in header_keywords):
                     if not re.search(r'\d{4,}', line_text): 
                         is_header = True

                if is_header:
                    save_active_row(page_num)
                    current_col_centers = get_column_centers(line_words)
                    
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

                # 5. Data Extraction (UPDATED FOR NEW SCREENSHOT)
                if current_col_centers:
                    stage_marker = None
                    
                    # NEW LOGIC: Look for any Roman Numeral (I-X) at the start of a word
                    # This catches "VII", "I-Non", "I", etc.
                    for w in line_words:
                        # Regex matches: Start of string -> Roman Numeral -> End OR Dash/Space
                        if re.match(r'^(I|II|III|IV|V|VI|VII|VIII|IX|X)([- ]|$)', w['text'], re.IGNORECASE):
                            stage_marker = w['text']
                            break
                    
                    if stage_marker:
                        save_active_row(page_num)
                        active_row = {
                            "Stage": stage_marker,
                            "Data": {col: [] for col in current_col_centers}
                        }
                    
                    # Fallback for implicit rows
                    if not active_row and re.search(r'\d', line_text):
                         active_row = {
                            "Stage": "I",
                            "Data": {col: [] for col in current_col_centers}
                        }

                    if active_row:
                        for w in line_words:
                            # Skip the stage marker itself so it doesn't get added as data
                            if re.match(r'^(I|II|III|IV|V|VI|VII|VIII|IX|X)([- ]|$)', w['text'], re.IGNORECASE): 
                                continue
                            
                            w_center = (w['x0'] + w['x1']) / 2
                            nearest_col = find_nearest_column(w_center, current_col_centers)
                            if nearest_col:
                                active_row["Data"][nearest_col].append(w['text'])
            
            save_active_row(page_num)
            
    return file_records

def main():
    print("--- STARTING BATCH EXTRACTION (ROBUST MODE) ---")
    master_records = []

    if not os.path.exists(ROOT_FOLDER):
        print(f"CRITICAL ERROR: Folder '{ROOT_FOLDER}' does not exist.")
        return

    for root, dirs, files in os.walk(ROOT_FOLDER):
        for file in files:
            if file.lower().endswith(".pdf"):
                full_path = os.path.join(root, file)
                
                # Regex matches "2021ENGG" or "2025_CAP_1" etc.
                match = re.search(r'(\d{4}).*CAP[_ ]?(\d)', file, re.IGNORECASE)
                
                if match:
                    year = int(match.group(1))
                    round_val = int(match.group(2))
                    records = parse_single_pdf(full_path, year, round_val)
                    master_records.extend(records)
                    print(f"   -> Extracted {len(records)} records.")
                else:
                    # Fallback: If filename fails, try folder name
                    folder_year_match = re.search(r'(\d{4})', root)
                    if folder_year_match:
                         year = int(folder_year_match.group(1))
                         # Assume Round 1 if not specified, or parse from folder
                         round_val = 1 
                         records = parse_single_pdf(full_path, year, round_val)
                         master_records.extend(records)
                         print(f"   -> Extracted {len(records)} records (Year from folder).")
                    else:
                        print(f"   SKIPPED: Could not detect Year/Round for {file}")

    if master_records:
        print("\n--- PROCESSING DATAFRAME ---")
        df = pd.DataFrame(master_records)
        
        # Safe split
        if 'College' in df.columns:
            df[['College Code', 'College Name']] = df['College'].str.split(' - ', n=1, expand=True)
        if 'Branch' in df.columns:
            df[['Branch Code', 'Branch Name']] = df['Branch'].str.split(' - ', n=1, expand=True)

        cols_order = [
            'Year', 'Round', 
            'College Code', 'College Name', 
            'Branch Code', 'Branch Name', 
            'Quota', 'Stage', 'Category', 
            'Merit No', 'Percentile'
        ]
        
        final_cols = [c for c in cols_order if c in df.columns]
        df = df[final_cols]
        df.to_csv(OUTPUT_FILENAME, index=False)
        print(f"\nSUCCESS! Master Dataset saved to: {OUTPUT_FILENAME}")
        print(f"Total Rows: {len(df)}")
    else:
        print("\nNo records found.")

if __name__ == "__main__":
    main()