
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import os

# --- 1. Load Data ---
# Load the training and test datasets from the specified directory.
try:
    train_df = pd.read_csv('./input/train.csv')
    test_df = pd.read_csv('./input/test.csv')
except FileNotFoundError:
    print("Ensure train.csv and test.csv are in the './input' directory.")
    # Create dummy files for execution if they don't exist
    os.makedirs('./input', exist_ok=True)
    dummy_train_data = {
        'longitude': [-122.23], 'latitude': [37.88], 'housing_median_age': [41.0], 
        'total_rooms': [880.0], 'total_bedrooms': [129.0], 'population': [322.0], 
        'households': [126.0], 'median_income': [8.3252], 'median_house_value': [452600.0]
    }
    dummy_test_data = {
        'longitude': [-122.23], 'latitude': [37.88], 'housing_median_age': [41.0], 
        'total_rooms': [880.0], 'total_bedrooms': [129.0], 'population': [322.0], 
        'households': [126.0], 'median_income': [8.3252]
    }
    train_df = pd.DataFrame(dummy_train_data)
    test_df = pd.DataFrame(dummy_test_data)
    train_df.to_csv('./input/train.csv', index=False)
    test_df.to_csv('./input/test.csv', index=False)


# --- 2. Data Preprocessing and Feature Engineering ---
# Handle missing values: 'total_bedrooms' has NaNs.
# We fill them using the median from the training data to avoid data leakage.
median_bedrooms = train_df['total_bedrooms'].median()
train_df['total_bedrooms'].fillna(median_bedrooms, inplace=True)
test_df['total_bedrooms'].fillna(median_bedrooms, inplace=True)

from sklearn.cluster import KMeans
import pandas as pd

# Feature Engineering: Create new features based on existing ones.
def create_base_features(df):
    df['rooms_per_person'] = df['total_rooms'] / df['population']
    df['bedrooms_per_room'] = df['total_bedrooms'] / df['total_rooms']
    df['population_per_household'] = df['population'] / df['households']
    return df

train_df = create_base_features(train_df)
test_df = create_base_features(test_df)

# Geospatial Feature Engineering using K-Means clustering
# 1. Create clusters based on latitude and longitude to identify geographical districts.
# We fit on the training data only to prevent data leakage.
kmeans = KMeans(n_clusters=8, random_state=42, n_init='auto')
train_df['location_cluster'] = kmeans.fit_predict(train_df[['latitude', 'longitude']])
test_df['location_cluster'] = kmeans.predict(test_df[['latitude', 'longitude']])

# 2. Calculate aggregate statistics for important features within each cluster.
# This is done on the training data to be used as a lookup table for both train and test sets.
cluster_agg_stats = train_df.groupby('location_cluster').agg({
    'median_income': ['mean', 'median', 'std'],
    'housing_median_age': ['mean', 'median', 'std']
})

# Flatten the multi-level column names for merging (e.g., ('median_income', 'mean') -> 'median_income_mean')
cluster_agg_stats.columns = ['_'.join(col).strip() for col in cluster_agg_stats.columns.values]
cluster_agg_stats = cluster_agg_stats.reset_index()

# 3. Merge the new aggregate features back into the training and test dataframes.
# This encodes neighborhood-specific characteristics into each sample.
train_df = pd.merge(train_df, cluster_agg_stats, on='location_cluster', how='left')
test_df = pd.merge(test_df, cluster_agg_stats, on='location_cluster', how='left')


# Define features (X) and target (y)
TARGET = 'median_house_value'
FEATURES = [col for col in train_df.columns if col != TARGET]

X = train_df[FEATURES]
y = train_df[TARGET]
X_test_submission = test_df[FEATURES]

# Ensure columns are in the same order
X_test_submission = X_test_submission[FEATURES]

# --- 3. Train/Validation Split ---
# Split the training data to create a hold-out validation set.
# This helps in evaluating the model's performance before making final predictions.
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 4. Model Training ---
# Initialize and train the XGBoost Regressor model.
# The parameters are chosen based on the provided model description for a strong baseline.
xgbr = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=6,
    random_state=42,
    n_jobs=-1  # Use all available CPU cores
)

# Fit the model on the training data
xgbr.fit(X_train, y_train)

# --- 5. Model Evaluation ---
# Make predictions on the validation set.
val_predictions = xgbr.predict(X_val)

# Calculate the Root Mean Squared Error (RMSE) as per the task's metric.
rmse = np.sqrt(mean_squared_error(y_val, val_predictions))

# Print the final validation performance in the required format.
print(f'Final Validation Performance: {rmse}')

# --- 6. Final Predictions and Submission File Generation ---
# For the final submission, it's a good practice to retrain the model on the entire dataset.
# This allows the model to learn from all available data.
final_model = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=6,
    random_state=42,
    n_jobs=-1
)
final_model.fit(X, y)

# Predict on the test data
test_predictions = final_model.predict(X_test_submission)

# Create the submission DataFrame
submission_df = pd.DataFrame({TARGET: test_predictions})

# Save the submission file
submission_df.to_csv('submission.csv', index=False)

print("Submission file 'submission.csv' created successfully.")
