import numpy as np
import pandas as pd
from GetWeatherData import fetch_open_meteo_hourly, preprocess, split_train_val, MONTREAL
import matplotlib.pyplot as plt


# 1. Fetch and process data
start_date = "2026-01-01"
end_date = "2026-03-31"
df_raw = fetch_open_meteo_hourly(start_date, end_date, location=MONTREAL)
df = preprocess(df_raw)

# 2. Split into Training and Validation sets (14 days)
df_train, df_val = split_train_val(df, val_hours=336)

# 3. Define the Features
features = [
    'T', 'T_lag1', 'T_lag2', 'T_lag3', 
    'W', 'W_lag1', 'W_lag2', 'W_lag3',
    'P', 'P_lag1', 'P_lag2', 'P_lag3', 
    'sin_day', 'cos_day', 
]

# 4. Prepare X Matrices (These stay exactly the same for all horizons)
X_train = df_train[features].to_numpy()
X_train = np.column_stack((np.ones(len(X_train)), X_train))
X_T = X_train.T

X_val = df_val[features].to_numpy()
X_val = np.column_stack((np.ones(len(X_val)), X_val))

# The persistence baseline forecast is always the current temperature
y_persistence = df_val['T'].to_numpy()

# 5. Define all target horizons
targets = {
    '1h': 'T_target_1h',
    '3h': 'T_target_3h',
    '6h': 'T_target_6h',
    '12h': 'T_target_12h',
    '24h': 'T_target_24h',
    '48h': 'T_target_48h'
}

# Dictionary to store predictions for the plot
predictions = {}

print(f"{'Horizon':<8} | {'Model RMSE':<12} | {'Base RMSE':<12} | {'Model MAE':<12} | {'Base MAE':<12}")
print("-" * 65)

# 6. Loop through each horizon to calculate theta and metrics
for horizon, target_col in targets.items():
    # Extract target vectors
    y_train = df_train[target_col].to_numpy()
    y_val = df_val[target_col].to_numpy()
    
    # Solve Normal Equation
    theta = np.linalg.solve(X_T @ X_train, X_T @ y_train)
    
    # Predict
    y_pred = X_val @ theta
    predictions[horizon] = y_pred
    
    # Calculate Error Metrics
    rmse = np.sqrt(np.mean((y_pred - y_val)**2))
    mae = np.mean(np.abs(y_pred - y_val))
    
    rmse_base = np.sqrt(np.mean((y_persistence - y_val)**2))
    mae_base = np.mean(np.abs(y_persistence - y_val))
    
    # Solve Normal Equation
    theta = np.linalg.solve(X_T @ X_train, X_T @ y_train)
    
    # --- NEW CODE: Print Theta Parameters for the report ---
    
    print(f"\n[{horizon} Forecast] Theta Parameters:")
    all_feature_names = ['Bias (Intercept)'] + features
    for name, weight in zip(all_feature_names, theta):
        print(f"  {name:<16}: {weight:>8.4f}")
    print("-" * 30)
    # -------------------------------------------------------

    # Predict
    y_pred = X_val @ theta
    # Print table row
    print(f"{horizon:<8} | {rmse:<12.4f} | {rmse_base:<12.4f} | {mae:<12.4f} | {mae_base:<12.4f}")

# 7. Visualization (Observed vs Predicted for 24-hour forecast)
# We plot the 24h forecast as it clearly shows the model's reliance on daily cycles
plt.figure(figsize=(12, 6))
# Note: For accurate plotting, we must align the observed target y with the index
y_val_24h = df_val['T_target_24h'].to_numpy()

plt.plot(df_val.index, y_val_24h, label='Observed Temperature (Actual 24h Future)', color='black', linewidth=1.5)
plt.plot(df_val.index, predictions['24h'], label='Predicted Temperature (24h Forecast)', color='blue', linestyle='--', linewidth=1.5)

plt.title('Montreal Winter Validation: Observed vs. 24-Hour Predicted Temperature')
plt.ylabel('Temperature [°C]')
plt.xlabel('Date')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()