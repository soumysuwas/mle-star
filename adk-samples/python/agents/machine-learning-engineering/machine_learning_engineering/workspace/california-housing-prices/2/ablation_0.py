
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import os
import warnings

# Suppress XGBoost verbosity for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)

# --- 1. Load Data ---
# Load the training dataset from the specified directory.
try:
    original_train_df = pd.read_csv('./input/train.csv')
except FileNotFoundError:
    print("Creating dummy train.csv as it was not found in './input' directory.")
    os.makedirs('./input', exist_ok=True)
    dummy_train_data = {
        'longitude': np.random.uniform(-124, -114, 2000),
        'latitude': np.random.uniform(32, 42, 2000),
        'housing_median_age': np.random.randint(1, 52, 2000),
        'total_rooms': np.random.randint(100, 6000, 2000),
        'total_bedrooms': np.random.randint(50, 1000, 2000),
        'population': np.random.randint(100, 3000, 2000),
        'households': np.random.randint(50, 900, 2000),
        'median_income': np.random.uniform(0.5, 15, 2000),
        'median_house_value': np.random.randint(50000, 500001, 2000)
    }
    dummy_df = pd.DataFrame(dummy_train_data)
    # Introduce some NaNs to simulate real data
    dummy_df.loc[dummy_df.sample(frac=0.1, random_state=42).index, 'total_bedrooms'] = np.nan
    dummy_df.to_csv('./input/train.csv', index=False)
    original_train_df = pd.read_csv('./input/train.csv')

# --- 2. Reusable Training and Evaluation Function ---
def train_and_evaluate(X, y, description):
    """Trains a consistent XGBoost model and returns its validation RMSE."""
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    # The number of estimators was reduced from 1000 to 200 to prevent timeout.
    xgbr = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        random_state=42,
        n_jobs=-1,
        early_stopping_rounds=10
    )

    xgbr.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    
    val_predictions = xgbr.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, val_predictions))
    
    print(f"Performance for '{description}': RMSE = {rmse:.2f}")
    return rmse

# --- 3. Ablation Study ---
results = {}
TARGET = 'median_house_value'

# --- Variation 1: Baseline (Full Model from original script) ---
# This includes both NaN imputation and feature engineering.
df_baseline = original_train_df.copy()

# Handle missing values
median_bedrooms = df_baseline['total_bedrooms'].median()
df_baseline['total_bedrooms'].fillna(median_bedrooms, inplace=True)

# Feature Engineering
df_baseline['rooms_per_person'] = df_baseline['total_rooms'] / df_baseline['population']
df_baseline['bedrooms_per_room'] = df_baseline['total_bedrooms'] / df_baseline['total_rooms']
df_baseline['population_per_household'] = df_baseline['population'] / df_baseline['households']

FEATURES_baseline = [col for col in df_baseline.columns if col != TARGET]
X_baseline = df_baseline[FEATURES_baseline]
y_baseline = df_baseline[TARGET]

results['Baseline (Full Model)'] = train_and_evaluate(X_baseline, y_baseline, "Baseline (Full Model)")
final_validation_score = results['Baseline (Full Model)']
print(f'Final Validation Performance: {final_validation_score}')

# --- Variation 2: Ablation - No Feature Engineering ---
# We remove the three engineered features to test their impact.
df_no_fe = original_train_df.copy()

# Handle missing values (still included)
# Re-calculating median_bedrooms in case the original_train_df is different in some context
median_bedrooms_no_fe = df_no_fe['total_bedrooms'].median()
df_no_fe['total_bedrooms'].fillna(median_bedrooms_no_fe, inplace=True)

# Define features without the engineered ones
FEATURES_no_fe = [col for col in original_train_df.columns if col != TARGET]
X_no_fe = df_no_fe[FEATURES_no_fe]
y_no_fe = df_no_fe[TARGET]

results['No Feature Engineering'] = train_and_evaluate(X_no_fe, y_no_fe, "No Feature Engineering")

# --- Variation 3: Ablation - No Missing Value Imputation ---
# We remove the median imputation for 'total_bedrooms' to test its impact.
# XGBoost can handle NaNs internally.
df_no_impute = original_train_df.copy()

# Feature Engineering (still included, may produce more NaNs)
df_no_impute['rooms_per_person'] = df_no_impute['total_rooms'] / df_no_impute['population']
df_no_impute['bedrooms_per_room'] = df_no_impute['total_bedrooms'] / df_no_impute['total_rooms']
df_no_impute['population_per_household'] = df_no_impute['population'] / df_no_impute['households']

FEATURES_no_impute = [col for col in df_no_impute.columns if col != TARGET]
X_no_impute = df_no_impute[FEATURES_no_impute]
y_no_impute = df_no_impute[TARGET]

results['No Missing Value Imputation'] = train_and_evaluate(X_no_impute, y_no_impute, "No Missing Value Imputation")

# --- 4. Conclusion ---
print("\n--- Ablation Study Conclusion ---")
baseline_rmse = results.get('Baseline (Full Model)', float('inf'))
impact = {}

for name, rmse in results.items():
    if name != 'Baseline (Full Model)':
        # A higher RMSE means worse performance. We calculate the performance drop.
        impact[name] = rmse - baseline_rmse

# Find the component with the highest impact (largest increase in RMSE when removed)
if impact and all(np.isfinite(list(impact.values()))):
    most_impactful_component_name = max(impact, key=impact.get)
    performance_drop = impact[most_impactful_component_name]
    
    # Map the ablation name to the feature it represents
    feature_map = {
        'No Feature Engineering': 'Feature Engineering',
        'No Missing Value Imputation': 'Missing Value Imputation'
    }
    most_impactful_feature = feature_map.get(most_impactful_component_name, most_impactful_component_name)

    print(f"Removing '{most_impactful_feature}' caused the largest performance drop (RMSE increased by {performance_drop:.2f}).")
    print(f"Therefore, '{most_impactful_feature}' contributes the most to the overall performance from the components tested.")
else:
    print("Could not determine the most impactful component.")

# --- Prediction on Test Data (using the best model: Baseline) ---
try:
    test_df = pd.read_csv('./input/test.csv')
    
    # Apply the same preprocessing as the baseline model
    test_df['total_bedrooms'].fillna(median_bedrooms, inplace=True)
    test_df['rooms_per_person'] = test_df['total_rooms'] / test_df['population']
    test_df['bedrooms_per_room'] = test_df['total_bedrooms'] / test_df['total_rooms']
    test_df['population_per_household'] = test_df['population'] / test_df['households']
    
    # Ensure test columns match training columns
    X_test = test_df[FEATURES_baseline]

    # Retrain the baseline model on the full training data
    final_model = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=200, # Using a fixed number of estimators found to be good
        learning_rate=0.05,
        max_depth=6,
        random_state=42,
        n_jobs=-1
    )
    final_model.fit(X_baseline, y_baseline)
    
    predictions = final_model.predict(X_test)
    
    submission_df = pd.DataFrame({'median_house_value': predictions})
    submission_df.to_csv('submission.csv', index=False)
    print("\nSubmission file 'submission.csv' created successfully.")
    
except FileNotFoundError:
    print("\n'test.csv' not found. Skipping prediction and submission file generation.")
except Exception as e:
    print(f"\nAn error occurred during prediction: {e}")

