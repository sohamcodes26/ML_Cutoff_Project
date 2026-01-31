import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
DATA_FILE = "Final_Model_Training_Data_Fixed.csv"
MODEL_FILE = "MHT_CET_Residual_Model.json"

def normalize_category(cat):
    """Standardizes Category Names to fix 2024-2025 mismatch"""
    if pd.isna(cat): return "UNKNOWN"
    cat = str(cat).upper().strip()
    cores = ['OPEN', 'SC', 'ST', 'OBC', 'NT1', 'NT2', 'NT3', 'NT', 'VJ', 'SBC', 'TFWS', 'EWS']
    for core in cores:
        if core in cat: return core
    return cat

def train_residual_model():
    print("--- STARTING RESIDUAL LEARNING (The 'Gap' Strategy) ---")
    
    # 1. Load & Clean
    print("1. Loading and Cleaning Data...")
    df = pd.read_csv(DATA_FILE)
    df['Category_Clean'] = df['Category'].apply(normalize_category)
    
    # Fix Types
    df['Percentile'] = pd.to_numeric(df['Percentile'], errors='coerce')
    df['Seat_Intake'] = pd.to_numeric(df['Seat_Intake'], errors='coerce').fillna(60)
    
    # 2. Re-Link History (The Critical Fix)
    print("2. Establishing History Links...")
    # Sort strictly to align years
    df = df.sort_values(by=['College Code', 'Branch Code', 'Category_Clean', 'Round', 'Year'])
    grouped = df.groupby(['College Code', 'Branch Code', 'Category_Clean', 'Round'])
    
    # Create the Predictors
    df['Prev_Year_Cutoff'] = grouped['Percentile'].shift(1)
    df['Prev_Year_Intake'] = grouped['Seat_Intake'].shift(1)
    df['Intake_Change'] = (df['Seat_Intake'] - df['Prev_Year_Intake']) / df['Prev_Year_Intake']
    df['Intake_Change'] = df['Intake_Change'].fillna(0.0)
    
    # 3. CREATE THE NEW TARGET: "Cutoff_Change"
    # We want to predict this difference!
    df['Cutoff_Change'] = df['Percentile'] - df['Prev_Year_Cutoff']
    
    # 4. Filter Valid Rows
    # We need rows that have BOTH current percentile AND previous history
    df_model = df.dropna(subset=['Prev_Year_Cutoff', 'Percentile', 'Cutoff_Change'])
    
    # Remove outliers (e.g., changes > 30 percentile are usually data errors)
    df_model = df_model[ (df_model['Cutoff_Change'] > -30) & (df_model['Cutoff_Change'] < 30) ]

    # 5. Split (Train on History, Test on 2025)
    train_df = df_model[df_model['Year'] < 2025]
    test_df = df_model[df_model['Year'] == 2025]
    
    print(f"   Training Rows: {len(train_df)}")
    print(f"   Testing Rows:  {len(test_df)}")
    
    # Features (Notice we added Total_Candidates to capture Inflation)
    features = ['Prev_Year_Cutoff', 'Prev_Year_Intake', 'Seat_Intake', 
                'Intake_Change', 'Total_Candidates', 'Round']
    
    # Target is CHANGE, not the raw score
    target = 'Cutoff_Change' 

    # 6. Train
    print("3. Training Residual Model...")
    model = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=1000,
        learning_rate=0.02,  # Very slow learning for precision
        max_depth=7,
        n_jobs=-1
    )
    model.fit(train_df[features], train_df[target])

    # 7. Predict
    print("4. Predicting 2025...")
    # Model predicts the CHANGE (e.g., +2.5)
    predicted_change = model.predict(test_df[features])
    
    # We add the change to the Previous Year's score to get the final answer
    final_predictions = test_df['Prev_Year_Cutoff'] + predicted_change
    
    # Cap predictions at 100 (Cannot exceed 100 percentile)
    final_predictions = final_predictions.clip(upper=100.0)

    # 8. Evaluate
    actuals = test_df['Percentile']
    r2 = r2_score(actuals, final_predictions)
    mae = mean_absolute_error(actuals, final_predictions)
    
    print("\n" + "="*40)
    print(f"   FINAL ACCURACY (R-SQUARED): {r2:.4f}")
    print(f"   AVERAGE ERROR (MAE):        {mae:.4f}")
    print("="*40)
    
    if r2 > 0.75:
        print("   ✅ SUCCESS: Model is stable and ready.")
    else:
        print("   ⚠️ STILL LOW: Data mismatch issues persist.")

    # 9. Save
    model.save_model(MODEL_FILE)
    
    # 10. Sample
    comparison = pd.DataFrame({
        'Prev_Year': test_df['Prev_Year_Cutoff'].values[:5],
        'Actual_2025': actuals.values[:5],
        'Predicted_Change': predicted_change[:5],
        'Final_Prediction': final_predictions.values[:5],
        'Error': abs(actuals.values[:5] - final_predictions.values[:5])
    })
    print("\nSample Results (Residual Approach):")
    print(comparison)

if __name__ == "__main__":
    train_residual_model()