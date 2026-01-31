import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
DATA_FILE = "Master_Cutoff_Data.csv"
MODEL_FILE = "Simple_Cutoff_Model_2025.json"

# Candidate Counts (Global Inflation Signal)
CANDIDATE_COUNTS = {
    2019: 175000, 2020: 174679, 2021: 192036,
    2022: 231264, 2023: 313730, 2024: 379800, 2025: 420000
}

def normalize_category(cat):
    """
    Simplifies categories. 
    Examples: 'GOPENH' -> 'OPEN', 'LOPENO' -> 'OPEN', 'GSCH' -> 'SC'
    Rationale: The 'Quota' column already handles Home/Other distinction.
    """
    if pd.isna(cat): return "UNKNOWN"
    cat = str(cat).upper().strip()
    
    # Core categories to map to
    cores = ['OPEN', 'SC', 'ST', 'OBC', 'NT1', 'NT2', 'NT3', 'NT', 'VJ', 'SBC', 'TFWS', 'EWS']
    
    for core in cores:
        if core in cat:
            return core
    return cat

def train_simple_test_2025():
    print("--- STARTING TRAINING (Targeting 2025) ---")

    # 1. Load Data
    print("1. Loading Master Cutoff Data...")
    df = pd.read_csv(DATA_FILE, low_memory=False)
    
    # Clean Branch Code
    df['Branch Code'] = df['Branch Code'].astype(str).str.split('.').str[0].str.strip().str.lstrip('0')
    
    # Force Percentile to Numeric
    df['Percentile'] = pd.to_numeric(df['Percentile'], errors='coerce')
    df = df.dropna(subset=['Percentile'])

    # 2. Normalize Categories
    print("2. Normalizing Categories...")
    df['Category_Clean'] = df['Category'].apply(normalize_category)
    
    # 3. Add Candidate Counts
    df['Total_Candidates'] = df['Year'].map(CANDIDATE_COUNTS)

    # 4. Create History (The Lag Feature)
    print("3. Creating History Features...")
    # Sort strictly: College -> Branch -> Category -> Quota -> Round -> Year
    df = df.sort_values(by=['College Code', 'Branch Code', 'Category_Clean', 'Quota', 'Round', 'Year'])
    
    # Group by the normalized bucket
    grouped = df.groupby(['College Code', 'Branch Code', 'Category_Clean', 'Quota', 'Round'])
    
    # Shift to get previous year's score
    df['Prev_Year_Cutoff'] = grouped['Percentile'].shift(1)
    
    # Calculate Cutoff Change (Target)
    df['Cutoff_Change'] = df['Percentile'] - df['Prev_Year_Cutoff']

    # 5. Clean Up
    # Drop rows with no history
    df_model = df.dropna(subset=['Prev_Year_Cutoff', 'Cutoff_Change'])
    
    # Remove crazy outliers
    df_model = df_model[(df_model['Cutoff_Change'] > -40) & (df_model['Cutoff_Change'] < 40)]

    # 6. CRITICAL SPLIT (Train < 2025, Test == 2025)
    print("4. Splitting Data...")
    
    # TRAIN: All years BEFORE 2025 (2020, 2021, 2022, 2023, 2024)
    train_df = df_model[df_model['Year'] < 2025]
    
    # TEST: ONLY 2025
    test_df = df_model[df_model['Year'] == 2025]

    print(f"   Training Rows (2020-2024): {len(train_df)}")
    print(f"   Testing Rows  (2025):      {len(test_df)}")

    if len(test_df) == 0:
        print("CRITICAL ERROR: No 2025 rows found in Master_Cutoff_Data.csv!")
        return

    # 7. Train
    print("5. Training XGBoost...")
    features = ['Prev_Year_Cutoff', 'Total_Candidates', 'Round']
    target = 'Cutoff_Change' 

    model = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        n_jobs=-1
    )
    
    model.fit(train_df[features], train_df[target])

    # 8. Predict & Evaluate
    print("6. Testing on 2025 Data...")
    pred_change = model.predict(test_df[features])
    
    # Reconstruct the actual Score
    final_pred = test_df['Prev_Year_Cutoff'] + pred_change
    final_pred = final_pred.clip(upper=100.0)

    # Stats
    r2 = r2_score(test_df['Percentile'], final_pred)
    mae = mean_absolute_error(test_df['Percentile'], final_pred)
    
    print("\n" + "="*40)
    print(f"   FINAL ACCURACY (R-SQUARED): {r2:.4f}")
    print(f"   MAE (Error):     {mae:.4f}")
    print("="*40)
    
    # 9. Visual Check (First 5 Rows)
    comparison = pd.DataFrame({
        'Prev_Year': test_df['Prev_Year_Cutoff'].values[:5],
        'Actual_2025': test_df['Percentile'].values[:5],
        'Predicted_2025': final_pred.values[:5],
        'Error': abs(test_df['Percentile'].values[:5] - final_pred.values[:5])
    })
    print("\nSample Results:")
    print(comparison)

    # Save
    model.save_model(MODEL_FILE)
    print(f"\nModel saved to {MODEL_FILE}")

if __name__ == "__main__":
    train_simple_test_2025()