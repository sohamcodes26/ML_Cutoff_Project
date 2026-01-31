import pandas as pd
import numpy as np
import os

# --- CONFIGURATION ---
CUTOFF_FILE = "Master_Cutoff_Data.csv"
SEAT_FILE = "Master_Seat_Matrix.csv"
OUTPUT_FILE = "Final_Model_Training_Data_Fixed.csv"

CANDIDATE_COUNTS = {
    2019: 175000,
    2020: 174679,
    2021: 192036,
    2022: 231264,
    2023: 313730,
    2024: 379800,
    2025: 420000 
}

def regenerate_data():
    print("--- REGENERATING COMPLETE DATASET ---")

    # 1. Load Data with String Force
    print("1. Loading raw files...")
    df_cutoff = pd.read_csv(CUTOFF_FILE, low_memory=False, dtype={'Branch Code': str})
    df_seats = pd.read_csv(SEAT_FILE, dtype={'Branch Code': str})

    # 2. Aggressive Cleaning (The Fix for '0' Intake Change)
    print("2. Cleaning Branch Codes...")
    def clean_code(code):
        if pd.isna(code): return "0"
        return str(code).split('.')[0].strip().lstrip('0')

    df_cutoff['Branch Code'] = df_cutoff['Branch Code'].apply(clean_code)
    df_seats['Branch Code'] = df_seats['Branch Code'].apply(clean_code)
    
    # Convert Year back to int (it gets read as string due to dtype above)
    df_cutoff['Year'] = pd.to_numeric(df_cutoff['Year'], errors='coerce')
    df_seats['Year'] = pd.to_numeric(df_seats['Year'], errors='coerce')

    # 3. Calculate Global Features (The Missing Columns)
    print("3. Calculating Global Stats...")
    
    # Fix Seat_Intake to numeric
    df_seats['Seat_Intake'] = pd.to_numeric(df_seats['Seat_Intake'], errors='coerce').fillna(60)
    
    # Total System Seats (Supply)
    system_seats = df_seats.groupby('Year')['Seat_Intake'].sum().to_dict()
    df_cutoff['Total_System_Seats'] = df_cutoff['Year'].map(system_seats)
    
    # Total Candidates (Demand)
    df_cutoff['Total_Candidates'] = df_cutoff['Year'].map(CANDIDATE_COUNTS)

    # 4. Merge
    print("4. Merging Seat Matrix...")
    df_merged = pd.merge(
        df_cutoff, 
        df_seats[['Year', 'Branch Code', 'Seat_Intake']], 
        on=['Year', 'Branch Code'], 
        how='left'
    )
    
    # Fill missing seats
    median_val = df_merged['Seat_Intake'].median()
    df_merged['Seat_Intake'] = df_merged['Seat_Intake'].fillna(median_val)

    # 5. Time Travel Features (Prev Year Cutoff)
    print("5. Generating Time-Travel Features...")
    
    # Fix Percentile to numeric
    df_merged['Percentile'] = pd.to_numeric(df_merged['Percentile'], errors='coerce')
    
    # Sort
    df_merged = df_merged.sort_values(
        by=['College Code', 'Branch Code', 'Category', 'Quota', 'Round', 'Year']
    )
    
    # Shift
    grouped = df_merged.groupby(['College Code', 'Branch Code', 'Category', 'Quota', 'Round'])
    
    df_merged['Prev_Year_Cutoff'] = grouped['Percentile'].shift(1)
    df_merged['Prev_Year_Intake'] = grouped['Seat_Intake'].shift(1)
    
    # Intake Change
    df_merged['Intake_Change'] = (df_merged['Seat_Intake'] - df_merged['Prev_Year_Intake']) / df_merged['Prev_Year_Intake']
    df_merged['Intake_Change'] = df_merged['Intake_Change'].fillna(0.0)
    
    # Is_New (The other missing column)
    # If Prev_Year_Cutoff is missing, it is a "New" entry for the model
    df_merged['Is_New'] = df_merged['Prev_Year_Cutoff'].isna().astype(int)

    # 6. Final Filter & Save
    # We KEEP 2025 rows (even if Prev_Cutoff is NaN) so we can predict them later
    # But for TRAINING (2020-2024), we drop NaNs.
    # The script handles this split, so we just save everything here.
    
    print(f"6. Saving to {OUTPUT_FILE}...")
    df_merged.to_csv(OUTPUT_FILE, index=False)
    
    # Verification
    cols = list(df_merged.columns)
    if 'Total_Candidates' in cols and 'Is_New' in cols:
        print("SUCCESS: All columns are present.")
    else:
        print("FAIL: Still missing columns.")

if __name__ == "__main__":
    regenerate_data()