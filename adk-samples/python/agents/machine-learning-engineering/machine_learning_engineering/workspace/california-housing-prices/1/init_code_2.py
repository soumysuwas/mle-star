
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import os

# Ensure the input directory exists
if not os.path.exists('./input'):
    os.makedirs('./input')
    # Create dummy files if they don't exist, to allow the script to run
    print("Creating dummy data files in ./input/ as they were not found.")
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
    dummy_test_data = {key: val for key, val in dummy_train_data.items() if key != 'median_house_value'}

    pd.DataFrame(dummy_train_data).to_csv('./input/train.csv', index=False)
    pd.DataFrame(dummy_test_data).to_csv('./input/test.csv', index=False)


# Load the datasets
train_df = pd.read_csv('./input/train.csv')
test_df = pd.read_csv('./input/test.csv')

# --- Preprocessing ---
# Handle missing values in 'total_bedrooms' by imputing with the median
median_bedrooms = train_df['total_bedrooms'].median()
train_df['total_bedrooms'].fillna(median_bedrooms, inplace=True)
test_df['total_bedrooms'].fillna(median_bedrooms, inplace=True)

# --- Feature Engineering ---
# A function to create new features for both dataframes
def create_features(df):
    df['rooms_per_person'] = df['total_rooms'] / df['population']
    df['bedrooms_per_room'] = df['total_bedrooms'] / df['total_rooms']
    df['population_per_household'] = df['population'] / df['households']
    # Handle potential division by zero resulting in inf or NaN
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True) # Fill any resulting NaNs with 0
    return df

train_df = create_features(train_df)
test_df = create_features(test_df)

# --- Model Training and Validation ---

# Define features (X) and target (y)
features = [col for col in train_df.columns if col != 'median_house_value']
X = train_df[features]
y = train_df['median_house_value']

# Align test set columns with the training set
test_df = test_df[features]

# Split the training data into a training and validation set
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the XGBoost model as per the model description
xgbm = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)
xgbm.fit(X_train, y_train)

# Make predictions on the validation set
y_pred_val = xgbm.predict(X_val)

# Evaluate the model using the specified metric: Root Mean Squared Error
rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))

# Print the final performance metric in the required format
print(f"Final Validation Performance: {rmse}")


# --- Generate Submission File ---
# For the final submission, retrain the model on the entire training dataset
final_model = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)
final_model.fit(X, y)

# Make predictions on the test data
predictions = final_model.predict(test_df)

# Create the submission DataFrame in the specified format
submission_df = pd.DataFrame({'median_house_value': predictions})

# Save the submission file
submission_df.to_csv('submission.csv', index=False)

