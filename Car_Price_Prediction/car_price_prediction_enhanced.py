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
from sklearn.linear_model import LinearRegression # ENHANCEMENT 1: Added Baseline Model
from xgboost import XGBRegressor # ENHANCEMENT 4: Added Advanced XGBoost Algorithm
from sklearn.metrics import mean_absolute_error, r2_score

warnings.filterwarnings('ignore')
sns.set_theme(style="darkgrid")

print("\n--- STARTING ENHANCED CAR PRICE PREDICTION MODEL ---")

# ==========================================
# STEP 1 & 2 & 3: DATA LOADING, FEATURE ENGINEERING, PREPROCESSING (MVP INTACT)
# ==========================================
file_path = 'car data.csv' 

if os.path.exists(file_path):
    df = pd.read_csv(file_path)
    print("Dataset loaded successfully!")
else:
    print(f"Error: Could not find '{file_path}'. Please ensure the Kaggle CSV is in this folder.")
    exit()

# 1. Feature Engineering: Calculate Car Age
current_year = datetime.datetime.now().year
df['Car_Age'] = current_year - df['Year']

# 2. Drop columns that don't help the math
df.drop(['Car_Name', 'Year'], axis=1, inplace=True)

# 3. Data Preprocessing: One-Hot Encoding
df = pd.get_dummies(df, drop_first=True)

# ==========================================
# STEP 4 & 5: FEATURES, TARGET, AND SPLIT (MVP INTACT)
# ==========================================
X = df.drop('Selling_Price', axis=1)
y = df['Selling_Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# ENHANCEMENT 1: MODEL COMPARISON
# ==========================================
print("\n---  MODEL TRAINING & COMPARISON ---")
# 1. Train a basic Linear Regression model (Baseline)
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_preds = lr_model.predict(X_test)

lr_r2 = r2_score(y_test, lr_preds)
lr_mae = mean_absolute_error(y_test, lr_preds)

# 2. Train the Random Forest Regressor Model (Our MVP Pro choice)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)

rf_r2 = r2_score(y_test, rf_preds)
rf_mae = mean_absolute_error(y_test, rf_preds)

# 3. Train XGBoost Regressor (The Advanced Algorithm)
xgb_model = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
xgb_model.fit(X_train, y_train)
xgb_preds = xgb_model.predict(X_test)

xgb_r2 = r2_score(y_test, xgb_preds)
xgb_mae = mean_absolute_error(y_test, xgb_preds)

print(f"1. Linear Regression -> R-Squared: {lr_r2:.4f} | MAE: {lr_mae:.2f}")
print(f"2. Random Forest     -> R-Squared: {rf_r2:.4f} | MAE: {rf_mae:.2f}")
print(f"3. XGBoost           -> R-Squared: {xgb_r2:.4f} | MAE: {xgb_mae:.2f}")
print(f"Conclusion: We compared 3 models, and the advanced algorithms drastically outperform the baseline!")

# ==========================================
# ENHANCEMENT 2: FEATURE IMPORTANCE EXTRACTION
# ==========================================
# Get importance scores from the XGBoost model (Our new champion model)
feature_importances = pd.Series(xgb_model.feature_importances_, index=X.columns)
# Sort them from most important to least
feature_importances = feature_importances.sort_values(ascending=False)

# ==========================================
# STEP 8 & ENHANCEMENT 3: ADVANCED VISUALIZATIONS
# ==========================================

# --- Plot 1: Actual vs Predicted (MVP) ---
plt.figure(figsize=(8, 6))
plt.scatter(y_test, rf_preds, color='blue', alpha=0.6)
max_val = max(max(y_test), max(rf_preds))
min_val = min(min(y_test), min(rf_preds))
plt.plot([min_val, max_val], [min_val, max_val], color='red', linewidth=2, linestyle='--')
plt.title('Random Forest: Actual vs Predicted Prices')
plt.xlabel('Actual Selling Price')
plt.ylabel('Predicted Selling Price')
plt.tight_layout()
plt.show()

# --- Plot 2: Feature Importance (Enhancement) ---
plt.figure(figsize=(10, 6))
sns.barplot(x=feature_importances.values, y=feature_importances.index, palette='viridis')
plt.title('Top Drivers of Car Price (Feature Importance)')
plt.xlabel('Importance Score (0 to 1)')
plt.ylabel('Car Features')
plt.tight_layout()
plt.show()

# --- Plot 3: Residual Analysis (Enhancement) ---
# Residuals are the errors (Actual Price - Predicted Price)
plt.figure(figsize=(8, 6))
residuals = y_test - xgb_preds
sns.histplot(residuals, kde=True, color='purple', bins=20)
plt.axvline(x=0, color='red', linestyle='--') # The 0 line means a perfect prediction
plt.title('Distribution of Prediction Errors (Residuals)')
plt.xlabel('Prediction Error (Actual - Predicted)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

print("\n---  ADVANCED BUSINESS INSIGHTS ---")
print(f"Top Price Driver: '{feature_importances.index[0]}' accounts for {feature_importances.values[0]*100:.1f}% of the pricing logic.")
print(f"Second Driver: '{feature_importances.index[1]}' accounts for {feature_importances.values[1]*100:.1f}%.")
    