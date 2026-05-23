
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import warnings

# Suppress LightGBM warnings
warnings.filterwarnings("ignore", category=UserWarning)

# --- Data Loading and Preparation ---
try:
    # Load the dataset
    df = pd.read_csv('./input/train.csv')
except FileNotFoundError:
    print("train.csv not found in ./input/. Using dummy data for demonstration.")
    import os
    if not os.path.exists('./input'):
        os.makedirs('./input')
    dummy_train_data = {
        'longitude': np.random.uniform(-122.5, -122.0, 1000),
        'latitude': np.random.uniform(37.7, 38.0, 1000),
        'housing_median_age': np.random.randint(5, 52, 1000),
        'total_rooms': np.random.randint(100, 8000, 1000),
        'total_bedrooms': np.random.randint(20, 1500, 1000),
        'population': np.random.randint(50, 4000, 1000),
        'households': np.random.randint(20, 1200, 1000),
        'median_income': np.random.uniform(1.0, 15.0, 1000),
        'median_house_value': np.random.randint(50000, 500000, 1000)
    }
    # Introduce some missing values
    dummy_df = pd.DataFrame(dummy_train_data)
    dummy_df.loc[dummy_df.sample(frac=0.1).index, 'total_bedrooms'] = np.nan
    dummy_df.to_csv('./input/train.csv', index=False)
    df = pd.read_csv('./input/train.csv')

# --- Feature Engineering Function ---
def create_features(df):
    df['rooms_per_person'] = df['total_rooms'] / df['population']
    df['bedrooms_per_room'] = df['total_bedrooms'] / df['total_rooms']
    df['population_per_household'] = df['population'] / df['households']
    return df

# --- Model Evaluation Function ---
def evaluate_model(X, y):
    """Splits data, trains a model, and returns its RMSE."""
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    lgbm = lgb.LGBMRegressor(random_state=42, verbosity=-1)
    lgbm.fit(X_train, y_train)
    y_pred = lgbm.predict(X_val)
    return np.sqrt(mean_squared_error(y_val, y_pred))

# Dictionary to store results
ablation_results = {}

# --- Ablation Study ---

# 1. Baseline: Full Original Script
data_baseline = df.copy()
median_bedrooms = data_baseline['total_bedrooms'].median()
data_baseline['total_bedrooms'].fillna(median_bedrooms, inplace=True)
data_baseline = create_features(data_baseline)
X_baseline = data_baseline.drop(columns=['median_house_value'])
y_baseline = data_baseline['median_house_value']
rmse_baseline = evaluate_model(X_baseline, y_baseline)
ablation_results['Baseline (Imputation + Feature Engineering)'] = rmse_baseline
print(f"Baseline RMSE: {rmse_baseline:.4f}")

# 2. Ablation: No Feature Engineering
data_no_fe = df.copy()
median_bedrooms = data_no_fe['total_bedrooms'].median()
data_no_fe['total_bedrooms'].fillna(median_bedrooms, inplace=True)
# The create_features step is skipped
X_no_fe = data_no_fe.drop(columns=['median_house_value'])
y_no_fe = data_no_fe['median_house_value']
rmse_no_fe = evaluate_model(X_no_fe, y_no_fe)
ablation_results['No Feature Engineering'] = rmse_no_fe
print(f"RMSE without Feature Engineering: {rmse_no_fe:.4f}")

# 3. Ablation: No Missing Value Imputation (rows dropped instead)
data_no_impute = df.copy().dropna(subset=['total_bedrooms'])
data_no_impute = create_features(data_no_impute)
X_no_impute = data_no_impute.drop(columns=['median_house_value'])
y_no_impute = data_no_impute['median_house_value']
rmse_no_impute = evaluate_model(X_no_impute, y_no_impute)
ablation_results['No Imputation (Rows Dropped)'] = rmse_no_impute
print(f"RMSE without Missing Value Imputation: {rmse_no_impute:.4f}")

# --- Conclusion ---
print("\n--- Ablation Study Conclusion ---")
performance_impact = {
    'Feature Engineering': ablation_results['No Feature Engineering'] - rmse_baseline,
    'Missing Value Imputation': ablation_results['No Imputation (Rows Dropped)'] - rmse_baseline
}

# Find the component with the largest performance drop (higher is worse)
most_impactful_component = max(performance_impact, key=performance_impact.get)
impact_value = performance_impact[most_impactful_component]

print(f"The removal of '{most_impactful_component}' caused the largest increase in RMSE ({impact_value:.4f}).")
print(f"Therefore, '{most_impactful_component}' contributes the most to the overall performance based on this study.")
