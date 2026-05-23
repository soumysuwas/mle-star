
import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import Ridge
import os

# --- Dummy Data Generation (if needed) ---
# This function sets up dummy data if input files are not found,
# allowing the script to run for demonstration purposes.
def setup_dummy_data():
    if not os.path.exists('./input'):
        os.makedirs('./input')
    if not os.path.exists('./input/train.csv'):
        print("Creating dummy train.csv as it was not found.")
        dummy_train_data = {
            'longitude': [-122.23, -122.22, -122.24, -122.25, -122.25],
            'latitude': [37.88, 37.86, 37.85, 37.85, 37.85],
            'housing_median_age': [41.0, 21.0, 52.0, 52.0, 52.0],
            'total_rooms': [880.0, 7099.0, 1467.0, 1274.0, 1627.0],
            'total_bedrooms': [129.0, 1106.0, 190.0, 235.0, 280.0],
            'population': [322.0, 2401.0, 496.0, 558.0, 565.0],
            'households': [126.0, 1138.0, 177.0, 219.0, 259.0],
            'median_income': [8.3252, 8.3014, 7.2574, 5.6431, 3.8462],
            'median_house_value': [452600.0, 358500.0, 352100.0, 341300.0, 342200.0]
        }
        train_df = pd.DataFrame(dummy_train_data)
        train_df.to_csv('./input/train.csv', index=False)
    if not os.path.exists('./input/test.csv'):
        print("Creating dummy test.csv as it was not found.")
        dummy_test_data = {
            'longitude': [-122.26, -122.27], 'latitude': [37.85, 37.85],
            'housing_median_age': [52.0, 52.0], 'total_rooms': [2202.0, 2643.0],
            'total_bedrooms': [434.0, 478.0], 'population': [910.0, 1098.0],
            'households': [402.0, 469.0], 'median_income': [3.2031, 3.1250]
        }
        test_df = pd.DataFrame(dummy_test_data)
        test_df.to_csv('./input/test.csv', index=False)

setup_dummy_data()


# ==============================================================================
# PART 1: GENERATE PREDICTIONS FROM SOLUTION 1 (LightGBM)
# ==============================================================================
def generate_lgbm_predictions():
    """
    This function encapsulates the logic from Python Solution 1.
    It trains a LightGBM model and saves its validation and test predictions to files.
    """
    print("--- Generating LightGBM predictions ---")
    # Load the datasets
    train_df = pd.read_csv('./input/train.csv')
    test_df = pd.read_csv('./input/test.csv')

    # Preprocessing
    median_bedrooms = train_df['total_bedrooms'].median()
    train_df['total_bedrooms'].fillna(median_bedrooms, inplace=True)
    test_df['total_bedrooms'].fillna(median_bedrooms, inplace=True)

    # Feature Engineering for LightGBM
    def create_features_lgbm(df):
        df['rooms_per_person'] = df['total_rooms'] / df['population']
        df['bedrooms_per_room'] = df['total_bedrooms'] / df['total_rooms']
        df['population_per_household'] = df['population'] / df['households']
        df['lat_lon_interaction'] = df['latitude'] * df['longitude']
        df['median_income_sq'] = df['median_income']**2
        return df

    train_df = create_features_lgbm(train_df)
    test_df = create_features_lgbm(test_df)

    train_labels = train_df['median_house_value']
    train_df = train_df.drop(columns=['median_house_value'])

    # Align columns
    common_cols = list(set(train_df.columns) & set(test_df.columns))
    train_df = train_df[common_cols]
    test_df = test_df[common_cols]

    # Model Training and Validation
    X = train_df
    y = train_labels
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    lgbm = lgb.LGBMRegressor(random_state=42)
    lgbm.fit(X_train, y_train)

    # Make and save predictions for blending
    y_pred_val = lgbm.predict(X_val)
    pd.DataFrame(y_pred_val).to_csv('lgbm_val_preds.csv', index=False, header=['prediction'])
    
    test_preds = lgbm.predict(test_df)
    pd.DataFrame(test_preds).to_csv('lgbm_test_preds.csv', index=False, header=['prediction'])
    print("LightGBM predictions saved.")


# ==============================================================================
# PART 2: GENERATE PREDICTIONS FROM SOLUTION 2 (XGBoost)
# ==============================================================================
def generate_xgb_predictions():
    """
    This function encapsulates the logic from Python Solution 2.
    It trains an XGBoost model and saves its validation and test predictions to files.
    """
    print("--- Generating XGBoost predictions ---")
    # Load Data
    train_df = pd.read_csv('./input/train.csv')
    test_df = pd.read_csv('./input/test.csv')

    # Data Preprocessing
    median_bedrooms = train_df['total_bedrooms'].median()
    train_df['total_bedrooms'].fillna(median_bedrooms, inplace=True)
    test_df['total_bedrooms'].fillna(median_bedrooms, inplace=True)

    # Feature Engineering for XGBoost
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

    train_df = create_features_xgb(train_df)
    test_df = create_features_xgb(test_df)

    TARGET = 'median_house_value'
    FEATURES = [col for col in train_df.columns if col != TARGET]
    
    X = train_df[FEATURES]
    y = train_df[TARGET]
    X_test_submission = test_df[FEATURES]

    # Ensure columns are in the same order
    X_test_submission = X_test_submission[FEATURES]

    # Train/Validation Split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    # Model Training
    xgbr = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        random_state=42,
        n_jobs=-1
    )
    xgbr.fit(X_train, y_train)

    # Make and save predictions for blending
    val_predictions = xgbr.predict(X_val)
    pd.DataFrame(val_predictions).to_csv('xgb_val_preds.csv', index=False, header=['prediction'])
    
    # Predict on test data using the model trained on X_train (NOT retrained on full data)
    test_predictions = xgbr.predict(X_test_submission)
    pd.DataFrame(test_predictions).to_csv('xgb_test_preds.csv', index=False, header=['prediction'])
    print("XGBoost predictions saved.")


# ==============================================================================
# PART 3: STACKING ENSEMBLE (META-MODEL)
# ==============================================================================
def blend_predictions():
    """
    This function implements the stacking ensemble. It trains a meta-model on the
    out-of-sample predictions of the base models.
    """
    print("--- Blending predictions with a meta-model ---")
    # First, generate the predictions from the base models
    generate_lgbm_predictions()
    generate_xgb_predictions()
    
    # --- Prepare data for meta-model ---
    
    # 1. Get the true validation labels (y_val)
    # This requires re-running the split on the original target variable to ensure alignment.
    original_train_df = pd.read_csv('./input/train.csv')
    y = original_train_df['median_house_value']
    # The X data doesn't matter here, we just need the y_val from the split
    _, _, _, y_val = train_test_split(original_train_df, y, test_size=0.2, random_state=42)
    
    # 2. Load the out-of-sample validation predictions from base models
    lgbm_val_preds = pd.read_csv('lgbm_val_preds.csv')
    xgb_val_preds = pd.read_csv('xgb_val_preds.csv')
    
    # 3. Create the training set for the meta-model
    X_meta_train = pd.concat([lgbm_val_preds, xgb_val_preds], axis=1)
    X_meta_train.columns = ['lgbm_pred', 'xgb_pred']
    
    # --- Train the meta-model ---
    meta_model = Ridge(random_state=42)
    meta_model.fit(X_meta_train, y_val)
    
    # --- Evaluate the meta-model on the validation set ---
    final_val_preds = meta_model.predict(X_meta_train)
    final_rmse = np.sqrt(mean_squared_error(y_val, final_val_preds))
    print(f"Final Validation Performance: {final_rmse}")
    
    # --- Generate final submission ---
    
    # 1. Load the test predictions from base models
    lgbm_test_preds = pd.read_csv('lgbm_test_preds.csv')
    xgb_test_preds = pd.read_csv('xgb_test_preds.csv')
    
    # 2. Create the test set for the meta-model
    X_meta_test = pd.concat([lgbm_test_preds, xgb_test_preds], axis=1)
    X_meta_test.columns = ['lgbm_pred', 'xgb_pred']
    
    # 3. Make final predictions
    final_predictions = meta_model.predict(X_meta_test)
    
    # 4. Save the submission file
    submission_df = pd.DataFrame({'median_house_value': final_predictions})
    submission_df.to_csv('submission.csv', index=False)
    
    print("Final submission file 'submission.csv' created successfully.")
    
    # Clean up intermediate files
    try:
        os.remove('lgbm_val_preds.csv')
        os.remove('lgbm_test_preds.csv')
        os.remove('xgb_val_preds.csv')
        os.remove('xgb_test_preds.csv')
    except OSError as e:
        print(f"Error removing temporary files: {e}")

# --- Execute the full pipeline ---
if __name__ == "__main__":
    blend_predictions()
