
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import os

# --- 1. Load Data ---
# Load the training and test datasets from the specified directory.
# This assumes the files 'train.csv' and 'test.csv' are located in an './input' folder.
train_df = pd.read_csv('./input/train.csv')
test_df = pd.read_csv('./input/test.csv')

# --- 2. Data Preprocessing ---
# A simple preprocessing step to handle missing values.
# The 'total_bedrooms' column has missing values, which we will fill with the median.
# Using the median from the training data to avoid data leakage into the test set.
median_bedrooms = train_df['total_bedrooms'].median()
train_df['total_bedrooms'].fillna(median_bedrooms, inplace=True)
test_df['total_bedrooms'].fillna(median_bedrooms, inplace=True)

# --- 3. Feature and Target Definition ---
# Define the features (independent variables) and the target (dependent variable).
features = ['longitude', 'latitude', 'housing_median_age', 'total_rooms',
            'total_bedrooms', 'population', 'households', 'median_income']
target = 'median_house_value'

X = train_df[features]
y = train_df[target]
X_submission = test_df[features]

# --- 4. Train/Validation Split ---
# Split the training data into a training set and a hold-out validation set.
# This allows us to evaluate the model's performance on unseen data before submission.
# A random_state is used for reproducibility.
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 5. Model Training ---
# Initialize and train the Random Forest Regressor model.
# The parameters are chosen based on the provided model description for a simple, solid baseline.
# n_jobs=-1 is used to leverage all available CPU cores for faster training.
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    max_depth=10,
    min_samples_leaf=10,
    n_jobs=-1
)

# Fit the model to the training data.
model.fit(X_train, y_train)

# --- 6. Model Evaluation ---
# Make predictions on the validation set.
val_predictions = model.predict(X_val)

# Calculate the Root Mean Squared Error (RMSE) which is the specified metric for the task.
rmse = np.sqrt(mean_squared_error(y_val, val_predictions))

# Print the final validation performance in the required format.
print(f'Final Validation Performance: {rmse}')

# --- 7. Final Prediction and Submission File Generation ---
# To create the best possible submission, we retrain the model on the entire training dataset.
# This allows the model to learn from all the available data.
final_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    max_depth=10,
    min_samples_leaf=10,
    n_jobs=-1
)
final_model.fit(X, y)

# Predict the median house values for the test dataset.
test_predictions = final_model.predict(X_submission)

# Create a DataFrame for the submission file in the specified format.
submission_df = pd.DataFrame({'median_house_value': test_predictions})

# Save the submission DataFrame to a CSV file.
submission_df.to_csv('submission.csv', index=False)
