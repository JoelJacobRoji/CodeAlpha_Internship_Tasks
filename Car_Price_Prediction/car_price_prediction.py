import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import datetime
import os
import warnings

# Machine Learning libraries from scikit-learn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

warnings.filterwarnings('ignore')
sns.set_theme(style="darkgrid")

print("--- STARTING CAR PRICE PREDICTION MODEL ---")

# ==========================================
# STEP 1: DATA LOADING
# ==========================================
# The standard file name from that Kaggle dataset is usually 'car data.csv'
file_path = 'car data.csv' 

if os.path.exists(file_path):
    df = pd.read_csv(file_path)
    print("Dataset loaded successfully!")
else:
    print(f"Error: Could not find '{file_path}'. Please ensure the Kaggle CSV is in this folder.")
    exit()

print(f"\nDataset Shape: {df.shape[0]} cars and {df.shape[1]} features.")

# ==========================================
# STEP 2: FEATURE ENGINEERING
# ==========================================
# 1. Calculate Car Age (Making the AI smarter)
current_year = datetime.datetime.now().year
df['Car_Age'] = current_year - df['Year']

# 2. Drop columns that don't help the math
# 'Car_Name' has too many unique values and 'Year' is now redundant because we have 'Car_Age'
df.drop(['Car_Name', 'Year'], axis=1, inplace=True)

print("\nFeature Engineering Complete. Created 'Car_Age' and dropped text-heavy 'Car_Name'.")

# ==========================================
# STEP 3: DATA PREPROCESSING (Encoding)
# ==========================================
# The AI cannot read words like "Petrol" or "Manual". We must convert them to 0s and 1s.
# pd.get_dummies() automatically finds text columns and converts them into binary columns (One-Hot Encoding)
df = pd.get_dummies(df, drop_first=True)

print("Categorical variables converted to numbers (One-Hot Encoding).")

# ==========================================
# STEP 4: DEFINING FEATURES (X) AND TARGET (y)
# ==========================================
# 'Selling_Price' is what we want to predict (y)
# Everything else is the data we use to make the prediction (X)
X = df.drop('Selling_Price', axis=1)
y = df['Selling_Price']

# ==========================================
# STEP 5: TRAIN / TEST SPLIT
# ==========================================
# We give the AI 80% of the data to learn the rules, and hide 20% to test it later.
# random_state=42 ensures we get the exact same random split every time we run the script.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nData Split: {X_train.shape[0]} cars for Training, {X_test.shape[0]} cars for Testing.")

# ==========================================
# STEP 6: MODEL BUILDING & TRAINING
# ==========================================
print("\nTraining the Random Forest Regressor Model... Please wait.")
# We use Random Forest because it is excellent at handling complex, non-linear relationships
model = RandomForestRegressor(n_estimators=100, random_state=42)

# This is where the actual "Learning" happens!
model.fit(X_train, y_train)

# ==========================================
# STEP 7: MODEL EVALUATION & PREDICTIONS
# ==========================================
# Now we force the AI to guess the prices for the 20% of cars it has never seen
predictions = model.predict(X_test)

# Calculate Accuracy Metrics
# R-squared: How much of the variance in price did our model successfully explain? (Closer to 1.0 is better)
r2 = r2_score(y_test, predictions)

# Mean Absolute Error: On average, how many dollars/rupees is our AI wrong by? (Lower is better)
mae = mean_absolute_error(y_test, predictions)

print("\n--- 📊 MODEL PERFORMANCE ---")
print(f"R-Squared Score: {r2:.4f} (The model explains {r2*100:.1f}% of the price differences)")
print(f"Mean Absolute Error: {mae:.2f} (On average, predictions are off by this much from the real price)")

# ==========================================
# STEP 8: VISUALIZING THE RESULTS
# ==========================================
plt.figure(figsize=(10, 6))

# Plot the Actual test prices vs the Predicted prices
plt.scatter(y_test, predictions, color='blue', alpha=0.6, label='Predictions vs Actuals')

# Draw a perfect prediction line (y=x). The closer the dots are to this line, the smarter the AI.
max_val = max(max(y_test), max(predictions))
min_val = min(min(y_test), min(predictions))
plt.plot([min_val, max_val], [min_val, max_val], color='red', linewidth=2, linestyle='--', label='Perfect Prediction Line')

plt.title('Machine Learning Accuracy: Actual Prices vs Predicted Prices')
plt.xlabel('Actual Selling Price')
plt.ylabel('Predicted Selling Price')
plt.legend()
plt.tight_layout()
plt.show()

print("---------------------------------------------")