import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import joblib

# --- CONFIGURATION ---
DATA_FILE = "Final_Model_Training_Data_Fixed.csv"
MODEL_FILE = "MHT_CET_Cutoff_Model.json"

def train_cutoff_model():
    print("--- STARTING MODEL TRAINING ---")
    
    # 1. Load Data
    print("1. Loading Dataset...")
    df = pd.read_csv(DATA_FILE)
    
    # 2. Define Features (X) and Target (y)
    # We remove 'Identifiers' like College Name because the model
    # should learn from PATTERNS (Percentile, Seats), not just memorize names.
    features = [
        'Prev_Year_Cutoff',    # The most important predictor
        'Prev_Year_Intake',
        'Seat_Intake',
        'Intake_Change',
        'Total_System_Seats',
        'Total_Candidates',
        'Is_New',
        'Round'                # Round 1 vs Round 3 behavior differs
    ]
    
    target = 'Percentile'

    # 3. Time-Travel Split
    # Train on history (2020-2023), Test on the latest year (2024)
    print("2. Splitting Data (Train: 2020-2023 | Test: 2024)...")
    
    train_df = df[df['Year'] < 2024]
    test_df = df[df['Year'] == 2024]
    
    X_train = train_df[features]
    y_train = train_df[target]
    
    X_test = test_df[features]
    y_test = test_df[target]
    
    print(f"   Training Rows: {len(X_train)}")
    print(f"   Testing Rows:  {len(X_test)}")

    # 4. Train XGBoost Model
    print("3. Training XGBoost Model... (This learns the patterns)")
    model = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=500,      # Number of "trees" in the forest
        learning_rate=0.05,    # Learn slowly to avoid overfitting
        max_depth=6,           # Depth of each tree
        n_jobs=-1              # Use all CPU cores
    )
    
    model.fit(X_train, y_train)

    # 5. Evaluate
    print("4. Evaluating Performance...")
    predictions = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    print("\n" + "="*30)
    print(f"   RESULTS (On 2024 Data)")
    print(f"   Mean Absolute Error (MAE): {mae:.4f}")
    print(f"   R-Squared Score (Accuracy): {r2:.4f}")
    print("="*30)
    
    # Interpret Results
    if r2 > 0.90:
        print("   -> EXCELLENT MODEL! Very high accuracy.")
    elif r2 > 0.80:
        print("   -> GOOD MODEL. Useful for predictions.")
    else:
        print("   -> NEEDS IMPROVEMENT. Check data quality.")

    # 6. Save the Model
    print(f"\n5. Saving Model to '{MODEL_FILE}'...")
    model.save_model(MODEL_FILE)
    
    # 7. Feature Importance (Optional: See what matters most)
    print("6. Plotting Feature Importance...")
    xgb.plot_importance(model)
    plt.title("What drives the Cutoff?")
    plt.show()

if __name__ == "__main__":
    train_cutoff_model()