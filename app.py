import streamlit as st
import pandas as pd
import xgboost as xgb

# --- CONFIGURATION ---
MODEL_FILE = "MHT_CET_Residual_Model.json"
DATA_FILE = "Final_Model_Training_Data_Fixed.csv" 

# --- LOAD RESOURCES ---
@st.cache_resource
def load_resources():
    # 1. Load Model
    model = xgb.XGBRegressor()
    model.load_model(MODEL_FILE)
    
    # 2. Load Data (for lookup)
    df = pd.read_csv(DATA_FILE)
    
    # Clean up names for the dropdowns
    df['College Name'] = df['College Name'].astype(str).str.strip()
    df['Branch Name'] = df['Branch Name'].astype(str).str.strip()
    
    # Filter for the latest historical year (2024) to get the "Base Stats"
    df_2024 = df[df['Year'] == 2024].copy()
    
    return model, df_2024

try:
    model, df_lookup = load_resources()
except FileNotFoundError:
    st.error(f"❌ Error: Could not find {DATA_FILE} or {MODEL_FILE}. Please check file names.")
    st.stop()

# --- UI DESIGN ---
st.set_page_config(page_title="MHT CET 2025 Predictor", page_icon="🎓", layout="wide")

st.title("🎓 MHT CET 2025 Cutoff Predictor")
st.markdown("Select your target college below. The AI will auto-fetch the 2024 stats and predict the 2025 cutoff.")

# --- SIDEBAR: GLOBAL MARKET ---
st.sidebar.header("🌍 2025 Market Settings")
candidates = st.sidebar.slider("Total Candidates (Inflation)", 300000, 600000, 420000, 5000)
round_val = st.sidebar.selectbox("CAP Round", [1, 2, 3])

# --- SELECTION FILTERS ---
# We use a cascading filter approach (College -> Branch -> Category)

col1, col2 = st.columns(2)

with col1:
    # 1. Select College
    all_colleges = sorted(df_lookup['College Name'].unique())
    selected_college = st.selectbox("1️⃣ Select College", all_colleges)
    
    # Filter data for this college
    college_data = df_lookup[df_lookup['College Name'] == selected_college]

    # 2. Select Branch
    all_branches = sorted(college_data['Branch Name'].unique())
    selected_branch = st.selectbox("2️⃣ Select Branch", all_branches)

    # Filter data for this branch
    branch_data = college_data[college_data['Branch Name'] == selected_branch]

with col2:
    # 3. Select Category
    all_categories = sorted(branch_data['Category'].unique())
    selected_category = st.selectbox("3️⃣ Select Category", all_categories)
    
    # 4. Select Quota (Home vs Other)
    # Filter data for category first
    cat_data = branch_data[branch_data['Category'] == selected_category]
    all_quotas = sorted(cat_data['Quota'].unique())
    selected_quota = st.selectbox("4️⃣ Select Quota", all_quotas)

# --- GET HISTORICAL DATA ---
# Find the specific row that matches all 4 selections
row = cat_data[cat_data['Quota'] == selected_quota]

if len(row) == 0:
    st.error("❌ No 2024 data found for this specific combination. Please try a different Category/Quota.")
    st.stop()
else:
    # Extract the numbers from 2024
    # We use .iloc[0] because we expect exactly one match
    prev_cutoff = float(row.iloc[0]['Percentile'])
    prev_seats = int(row.iloc[0]['Seat_Intake'])
    
    # Display the found data
    st.info(f"✅ **Found 2024 Stats:** Cutoff = **{prev_cutoff:.2f}** | Seats = **{prev_seats}**")

# --- 2025 SCENARIO ---
st.markdown("---")
st.subheader("🔮 2025 Prediction Scenario")
col_pred1, col_pred2 = st.columns([1, 2])

with col_pred1:
    # User only needs to update Seats if they know they changed
    curr_seats = st.number_input("Expected 2025 Seats", min_value=1, value=prev_seats)

# --- PREDICT ---
if st.button("🚀 Predict 2025 Cutoff", type="primary"):
    
    # 1. Calculate Change
    if prev_seats > 0:
        intake_change = (curr_seats - prev_seats) / prev_seats
    else:
        intake_change = 0.0

    # 2. Build Input for Model
    input_data = pd.DataFrame({
        'Prev_Year_Cutoff': [prev_cutoff],
        'Prev_Year_Intake': [prev_seats],
        'Seat_Intake': [curr_seats],
        'Intake_Change': [intake_change],
        'Total_Candidates': [candidates],
        'Round': [round_val]
    })

    # 3. Get Prediction (Change)
    pred_change = model.predict(input_data)[0]

    # --- ELITE COLLEGE LOGIC (The Fix) ---
    is_elite_adjustment = False
    if prev_cutoff > 97.0 and pred_change < 0:
        pred_change = pred_change * 0.1
        is_elite_adjustment = True

    # 4. Final Score
    final_score = prev_cutoff + pred_change
    
    # Caps
    if final_score > 99.99: final_score = 99.99
    if final_score < 0.1: final_score = 0.1

    # --- SHOW RESULT ---
    st.markdown("### 🎯 Prediction Results")
    
    res1, res2, res3 = st.columns(3)
    res1.metric("Predicted 2025 Cutoff", f"{final_score:.4f}")
    res2.metric("Expected Change", f"{pred_change:+.4f}")
    res3.metric("Previous (2024)", f"{prev_cutoff:.4f}")

    if is_elite_adjustment:
        st.caption("🛡️ **Elite Tier Logic Applied:** Drop dampened because this is a top-tier college with high demand.")