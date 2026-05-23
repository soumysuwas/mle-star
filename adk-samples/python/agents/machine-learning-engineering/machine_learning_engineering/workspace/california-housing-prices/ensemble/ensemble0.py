
import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import os

# --- 1. Common Data Loading ---
# Load the datasets, with a fallback to create dummy data if not found.
try:
    train_df_orig = pd.read_csv('./input/train.csv')
    test_df_orig = pd.read_csv('./input/test.csv')
except FileNotFoundError:
    print("Ensure train.csv and test.csv are in the ./input/ directory. Creating dummy files.")
    if not os.path.exists('./input'):
        os.makedirs('./input')
    dummy_train_data = {
        'longitude': [-122.23, -122.22, -122.24], 'latitude': [37.88, 37.86, 37.85],
        'housing_median_age': [41.0, 21.0, 52.0], 'total_rooms': [880.0, 7099.0, 1467.0],
        'total_bedrooms': [129.0, 1106.0, 190.0], 'population': [322.0, 2401.0, 496.0],
        'households': [126.0, 1138.0, 177.0], 'median_income': [8.3252, 8.3014, 7.2574],
        'median_house_value': [452600.0, 358500.0, 352100.0]
    }
    dummy_test_data = {col: val[:2] for col, val in dummy_train_data.items() if col != 'median_house_value'}
    train_df_orig = pd.DataFrame(dummy_train_data)
    test_df_orig = pd.DataFrame(dummy_test_data)
    train_df_orig.to_csv('./input/train.csv', index=False)
    test_df_orig.to_csv('./input/test.csv', index=False)

# --- 2. Common Preprocessing ---
# Handle potential missing values in 'total_bedrooms' using the median from the training data.
median_bedrooms = train_df_orig['total_bedrooms'].median()
train_df_orig['total_bedrooms'].fillna(median_bedrooms, inplace=True)
test_df_orig['total_bedrooms'].fillna(median_bedrooms, inplace=True)


# --- 3. Solution 1: LightGBM Model ---
# This section processes and trains the first model.

# Make copies to avoid modifying the original dataframes
train_df_lgbm = train_df_orig.copy()
test_df_lgbm = test_df_orig.copy()

# Feature Engineering (from Solution 1)
def create_features_lgbm(df):
    df['rooms_per_person'] = df['total_rooms'] / df['population']
    df['bedrooms_per_room'] = df['total_bedrooms'] / df['total_rooms']
    df['population_per_household'] = df['population'] / df['households']
    df['lat_lon_interaction'] = df['latitude'] * df['longitude']
    df['median_income_sq'] = df['median_income']**2
    return df

train_df_lgbm = create_features_lgbm(train_df_lgbm)
test_df_lgbm = create_features_lgbm(test_df_lgbm)

# Prepare data for LGBM
train_labels = train_df_lgbm['median_house_value']
train_df_lgbm = train_df_lgbm.drop(columns=['median_house_value'])

# Align columns to ensure consistency between train and test sets
common_cols_lgbm = list(set(train_df_lgbm.columns) & set(test_df_lgbm.columns))
train_df_lgbm = train_df_lgbm[common_cols_lgbm]
test_df_lgbm = test_df_lgbm[common_cols_lgbm]

X_lgbm = train_df_lgbm
y_lgbm = train_labels

# Split data for validation. random_state ensures the split is the same for both models.
X_train_lgbm, X_val_lgbm, y_train, y_val = train_test_split(X_lgbm, y_lgbm, test_size=0.2, random_state=42)

# Train a model on the training split for validation purposes
lgbm_val = lgb.LGBMRegressor(random_state=42)
lgbm_val.fit(X_train_lgbm, y_train)
y_pred_val_lgbm = lgbm_val.predict(X_val_lgbm)

# Per the plan, retrain on the full dataset for the final prediction
lgbm_final = lgb.LGBMRegressor(random_state=42)
lgbm_final.fit(X_lgbm, y_lgbm)
predictions_lgbm = lgbm_final.predict(test_df_lgbm)


# --- 4. Solution 2: XGBoost Model ---
# This section processes and trains the second model.

# Make fresh copies from the preprocessed originals
train_df_xgb = train_df_orig.copy()
test_df_xgb = test_df_orig.copy()

# Feature Engineering (from Solution 2)
def create_features_xgb(df):
    df['rooms_per_person'] = df['total_rooms'] / df['population']
    df['bedrooms_per_room'] = df['total_bedrooms'] / df['total_rooms']
    df['population_per_household'] = df['population'] / df['households']
    df['income_per_person'] = df['median_income'] / df['population']
    df['lat_lon_interaction'] = df['latitude'] * df['longitude']
    df['median_income_sq'] = df['median_income']**2
    df['housing_median_age_sq'] = df['housing_median_age']**2
    df['income_x_age'] = df['median_income'] * df['housing_median_age']
    return df

train_df_xgb = create_features_xgb(train_df_xgb)
test_df_xgb = create_features_xgb(test_df_xgb)

# Prepare data for XGBoost
TARGET = 'median_house_value'
FEATURES = [col for col in train_df_xgb.columns if col != TARGET]
X_xgb = train_df_xgb[FEATURES]
y_xgb = train_df_xgb[TARGET]
X_test_submission_xgb = test_df_xgb[FEATURES]

# Ensure column order is the same
X_test_submission_xgb = X_test_submission_xgb[FEATURES]

# Split data for validation (y_train and y_val will be identical to the LGBM split)
X_train_xgb, X_val_xgb, _, _ = train_test_split(X_xgb, y_xgb, test_size=0.2, random_state=42)

# Model parameters
xgb_params = {
    'objective': 'reg:squarederror', 'n_estimators': 1000, 'learning_rate': 0.05,
    'max_depth': 6, 'random_state': 42, 'n_jobs': -1
}

# Train a model on the training split for validation
xgbr_val = xgb.XGBRegressor(**xgb_params)
xgbr_val.fit(X_train_xgb, y_train)
val_predictions_xgb = xgbr_val.predict(X_val_xgb)

# Retrain on the full dataset for the final prediction (as in original script)
final_model_xgb = xgb.XGBRegressor(**xgb_params)
final_model_xgb.fit(X_xgb, y_xgb)
test_predictions_xgb = final_model_xgb.predict(X_test_submission_xgb)


# --- 5. Ensemble and Final Submission ---

# Combine validation predictions with a 50/50 weighted average
ensemble_val_preds = 0.5 * y_pred_val_lgbm + 0.5 * val_predictions_xgb

# Evaluate the ensemble performance on the hold-out validation set
rmse_ensemble = np.sqrt(mean_squared_error(y_val, ensemble_val_preds))
print(f"Final Validation Performance: {rmse_ensemble}")

# Combine test predictions for the final submission
final_predictions = 0.5 * predictions_lgbm + 0.5 * test_predictions_xgb

# Create the submission DataFrame
submission_df = pd.DataFrame({'median_house_value': final_predictions})

# Save the final submission file
submission_df.to_csv('submission.csv', index=False)
print("Ensemble submission file 'submission.csv' created successfully.")
