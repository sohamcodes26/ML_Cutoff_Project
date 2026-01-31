import pandas as pd
import numpy as np
import os

# --- CONFIGURATION ---
CUTOFF_FILE = "Master_Cutoff_Data.csv"
SEAT_FILE = "Master_Seat_Matrix.csv"
OUTPUT_FILE = "Final_Model_Training_Data.csv"

# Hardcoded Candidate Counts (Approximate Test Takers)
# This adds the "Inflation" context to the model
CANDIDATE_COUNTS = {
    2021: 161752,
    2022: 232964,
    2023: 313730,
    2024: 295577,
    2025: 422863
}

def main():
    print("--- STARTING FINAL MERGE ---")

    # 1. Load Data
    if not os.path.exists(CUTOFF_FILE) or not os.path.exists(SEAT_FILE):
        print("CRITICAL ERROR: Missing CSV files. Make sure both Master CSVs exist.")
        return

    print("1. Loading CSVs... (This may take a moment)")
    df_cutoff = pd.read_csv(CUTOFF_FILE, low_memory=False)
    df_seats = pd.read_csv(SEAT_FILE)

    print(f"   Cutoff Rows: {len(df_cutoff)}")
    print(f"   Seat Rows:   {len(df_seats)}")

    # 2. Standardize Branch Codes (The "Leading Zero" Fix)
    # Convert to string and strip leading zeros so '01002' matches '1002'
    print("2. Standardizing Branch Codes...")
    df_cutoff['Branch Code'] = df_cutoff['Branch Code'].astype(str).str.strip().str.lstrip('0')
    df_seats['Branch Code'] = df_seats['Branch Code'].astype(str).str.strip().str.lstrip('0')

    # 3. Calculate Global System Seats (Supply vs Demand)
    print("3. Calculating System Capacity...")
    system_seats = df_seats.groupby('Year')['Seat_Intake'].sum().to_dict()
    df_cutoff['Total_System_Seats'] = df_cutoff['Year'].map(system_seats)
    
    # Map Candidate Counts
    df_cutoff['Total_Candidates'] = df_cutoff['Year'].map(CANDIDATE_COUNTS)

    # 4. Merge Seats into Cutoff Data
    print("4. Merging Seat Matrix...")
    # Left join because we want to keep cutoff data even if seat info is missing
    df_merged = pd.merge(
        df_cutoff, 
        df_seats[['Year', 'Branch Code', 'Seat_Intake']], 
        on=['Year', 'Branch Code'], 
        how='left'
    )

    # Fill missing seats with median (Safety net)
    median_seats = df_merged['Seat_Intake'].median()
    df_merged['Seat_Intake'] = df_merged['Seat_Intake'].fillna(median_seats)

    # 5. Feature Engineering: The "Time Travel" Columns
    print("5. Generating Lag Features (Previous Year Data)...")
    
    # Sort strictly for shift operation
    # Sort by: College -> Branch -> Category -> Quota -> Year
    df_merged = df_merged.sort_values(
        by=['College Code', 'Branch Code', 'Category', 'Quota', 'Round', 'Year']
    )

    # Group by the specific "Bucket" (College+Branch+Category+Quota+Round)
    # Example: COEP CS Open Round 1 (2021 -> 2022 -> 2023)
    grouped = df_merged.groupby(['College Code', 'Branch Code', 'Category', 'Quota', 'Round'])

    # Shift Logic: Take the current row's Cutoff and put it in the NEXT year's row
    # We create a TEMPORARY lag column first
    df_merged['Prev_Year_Cutoff'] = grouped['Percentile'].shift(1)
    df_merged['Prev_Year_Intake'] = grouped['Seat_Intake'].shift(1)

    # 6. Calculate Intake Change
    # Formula: (Current - Prev) / Prev
    df_merged['Intake_Change'] = (df_merged['Seat_Intake'] - df_merged['Prev_Year_Intake']) / df_merged['Prev_Year_Intake']
    df_merged['Intake_Change'] = df_merged['Intake_Change'].fillna(0.0) # No change if no history

    # 7. Identify "New Branches" (Cold Start)
    # If Prev_Year_Cutoff is NaN, it's likely a new branch (or 2019 data)
    df_merged['Is_New'] = df_merged['Prev_Year_Cutoff'].isna().astype(int)

    # 8. Clean Up (Drop 2019/2021 rows that have no history)
    # We can't train on the very first year because it has no "Previous Year"
    print("6. Cleaning up...")
    df_final = df_merged.dropna(subset=['Prev_Year_Cutoff'])

    # 9. Save
    print(f"7. Saving to {OUTPUT_FILE}...")
    df_final.to_csv(OUTPUT_FILE, index=False)
    
    print("\nSUCCESS! Dataset Ready for Machine Learning.")
    print(f"Final Training Rows: {len(df_final)}")
    print("Columns:", list(df_final.columns))

if __name__ == "__main__":
    main()