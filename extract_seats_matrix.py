import pdfplumber
import pandas as pd
import re
import os

# --- CONFIGURATION ---
SEAT_MATRIX_FOLDER = "seat matrix"
OUTPUT_FILENAME = "Master_Seat_Matrix.csv"

def parse_seat_matrix(pdf_path, year):
    records = []
    print(f"Scanning: {os.path.basename(pdf_path)} (Year: {year})")
    
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if not text: continue
            
            lines = text.split('\n')
            for line in lines:
                # --- REGEX EXPLANATION ---
                # ^\s* -> Start of line (ignoring spaces)
                # (\d{9,10})    -> THE FIX: Matches 9 OR 10 digits (e.g., 1002... or 01002...)
                # \s+           -> Space
                # (.+?)         -> Branch Name (Group 2)
                # \s+           -> Space
                # (\d+)         -> Sanctioned Intake (SI) (Group 3)
                # \s            -> Followed by another space (avoids matching random numbers)
                
                match = re.search(r'^\s*(\d{9,10})\s+(.+?)\s+(\d+)\s', line)
                if match:
                    branch_code = match.group(1)
                    course_name = match.group(2).strip()
                    intake = match.group(3)
                    
                    # Safety filter: Intake is rarely > 500
                    if int(intake) < 500: 
                        records.append({
                            "Year": year,
                            "Branch Code": branch_code,
                            "Seat_Intake": int(intake)
                        })

    print(f"   -> Found {len(records)} branches.")
    return records

def main():
    all_seat_data = []

    if not os.path.exists(SEAT_MATRIX_FOLDER):
        print(f"Error: Folder '{SEAT_MATRIX_FOLDER}' not found.")
        return

    # 1. Loop through all PDFs
    for file in os.listdir(SEAT_MATRIX_FOLDER):
        if file.lower().endswith(".pdf"):
            full_path = os.path.join(SEAT_MATRIX_FOLDER, file)
            
            # Extract Year from filename
            year_match = re.search(r'(\d{4})', file)
            if year_match:
                year = int(year_match.group(1))
                
                # Parse
                data = parse_seat_matrix(full_path, year)
                all_seat_data.extend(data)

    # 2. Save
    if all_seat_data:
        df = pd.DataFrame(all_seat_data)
        # Drop duplicates in case a page is scanned twice
        df = df.drop_duplicates(subset=['Year', 'Branch Code'])
        
        df.to_csv(OUTPUT_FILENAME, index=False)
        print(f"\nSUCCESS! Extracted Seat Matrix.")
        print(f"Saved to: {OUTPUT_FILENAME}")
        print(f"Total Rows: {len(df)}")
    else:
        print("No data extracted.")

if __name__ == "__main__":
    main()