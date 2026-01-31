import pandas as pd

# Load the fixed dataset
df = pd.read_csv("Final_Model_Training_Data_Fixed.csv")

# Filter for 2025
df_2025 = df[df['Year'] == 2025]

# Look at the first 5 rows (the same ones that failed in your test)
subset = df_2025.head(5)[['College Code', 'Branch Code', 'Prev_Year_Cutoff', 'Percentile']]

print("--- INSPECTING 2025 INPUT DATA ---")
print(subset)

# Check how many 2025 rows have Missing History
zeros = len(df_2025[df_2025['Prev_Year_Cutoff'] == 0])
nans = df_2025['Prev_Year_Cutoff'].isna().sum()

print("\n--- DIAGNOSTICS ---")
print(f"Total 2025 Rows: {len(df_2025)}")
print(f"Rows with Prev_Year_Cutoff = 0:   {zeros}")
print(f"Rows with Prev_Year_Cutoff = NaN: {nans}")

if zeros + nans > 1000:
    print("\n🚨 CRITICAL ISSUE FOUND: The link between 2024 and 2025 is BROKEN.")
    print("The model sees '0' history, so it predicts low scores.")
else:
    print("\n✅ Data looks fine. The issue is likely the model parameters.")