import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings

# Ignore warnings for cleaner output
warnings.filterwarnings('ignore')

# Set a professional visual theme
sns.set_theme(style="whitegrid")

print("\n--- STARTING ENHANCED UNEMPLOYMENT ANALYSIS ---")

# ==========================================
# STEP 1 & 2: DATA LOADING AND CLEANING
# ==========================================
file_path = 'Unemployment_Rate_upto_11_2020.csv'

if os.path.exists(file_path):
    df = pd.read_csv(file_path)
    print("Dataset loaded successfully!")
else:
    print(f"Error: Could not find {file_path}. Please ensure it's in the same folder.")
    exit()

# Drop completely empty rows
df = df.dropna(how='all')

# Clean column names (strip leading/trailing spaces)
df.columns = df.columns.str.strip()

# Clean the actual date strings by stripping spaces before conversion
df['Date'] = df['Date'].astype(str).str.strip()

# Convert 'Date' to datetime object using the exact format DD-MM-YYYY
df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y', errors='coerce')

# Drop any rows where the Date couldn't be parsed
df = df.dropna(subset=['Date'])

# Sort data by Date
df = df.sort_values(by='Date')

# ==========================================
# STEP 3: BASIC EDA & DISTRIBUTIONS
# ==========================================
print("\n--- Basic Dataset Statistics ---")
print(df.describe())

plt.figure(figsize=(15, 6))

# Plot 1: Histogram
plt.subplot(1, 2, 1)
sns.histplot(df['Estimated Unemployment Rate (%)'], bins=20, kde=True, color='skyblue')
plt.title('Distribution of Unemployment Rate')
plt.xlabel('Unemployment Rate (%)')
plt.ylabel('Frequency')

# Plot 2: Regional Average
plt.subplot(1, 2, 2)
if 'Region.1' in df.columns:
    region_stats = df.groupby('Region.1')['Estimated Unemployment Rate (%)'].mean().reset_index()
    sns.barplot(x='Region.1', y='Estimated Unemployment Rate (%)', data=region_stats, palette='viridis')
    plt.title('Average Unemployment by Geographical Region')
    plt.ylabel('Avg Unemployment Rate (%)')
    plt.xlabel('Geographical Region')
    plt.xticks(rotation=45)
else:
    plt.text(0.5, 0.5, "'Region.1' column not found", ha='center')

plt.tight_layout()
plt.show()

# ==========================================
# ENHANCEMENT 1: CORRELATION HEATMAP
# ==========================================
plt.figure(figsize=(8, 6))
# Select only the numeric socio-economic columns
numeric_cols = ['Estimated Unemployment Rate (%)', 'Estimated Employed', 'Estimated Labour Participation Rate (%)']
correlation_matrix = df[numeric_cols].corr()

sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
plt.title('Correlation Matrix: Economic Indicators')
plt.tight_layout()
plt.show()


# ==========================================
# STEP 4 & ENHANCEMENT 2: COVID-19 IMPACT & ROLLING AVERAGE
# ==========================================
plt.figure(figsize=(12, 6))

# Calculate National Average per month
national_avg = df.groupby('Date')['Estimated Unemployment Rate (%)'].mean().reset_index()

# Calculate a 3-month rolling average to smooth out the trend
national_avg['Rolling_Avg'] = national_avg['Estimated Unemployment Rate (%)'].rolling(window=3, min_periods=1).mean()

# Plot the raw monthly average
sns.lineplot(x='Date', y='Estimated Unemployment Rate (%)', data=national_avg, 
             marker='o', label='Monthly Average', color='blue', alpha=0.5)

# Plot the Rolling Average
sns.lineplot(x='Date', y='Rolling_Avg', data=national_avg, 
             color='red', linewidth=3, label='3-Month Rolling Trend')

# Draw the lockdown line
plt.axvline(pd.to_datetime('2020-03-24'), color='black', linestyle='--', linewidth=2, label='Nationwide Lockdown Starts')

plt.title('Unemployment Rate Over Time (with Rolling Trend)')
plt.xlabel('Date')
plt.ylabel('Average Unemployment Rate (%)')
plt.legend()
plt.tight_layout()
plt.show()


# ==========================================
# STEP 5: REGIONAL DEEP DIVE (STATE-WISE)
# ==========================================
# Filter for months during/after the COVID lockdown (March 2020 onwards)
covid_data = df[df['Date'] >= pd.to_datetime('2020-03-01')]

state_avg = covid_data.groupby('Region')['Estimated Unemployment Rate (%)'].mean().reset_index()
state_avg = state_avg.sort_values(by='Estimated Unemployment Rate (%)', ascending=False)

plt.figure(figsize=(12, 8))
sns.barplot(x='Estimated Unemployment Rate (%)', y='Region', data=state_avg, palette='Reds_r')
plt.title('Average Unemployment Rate by State (COVID-19 Era: Mar 2020 onwards)')
plt.xlabel('Average Unemployment Rate (%)')
plt.ylabel('State')
plt.tight_layout()
plt.show()

# ==========================================
# STEP 6 & ENHANCEMENT 3: ADVANCED INSIGHTS
# ==========================================
print("\n--- 📊 KEY INSIGHTS & METRICS ---")

# Calculate Pre and Post COVID Averages
pre_covid_avg = df[df['Date'] < pd.to_datetime('2020-03-01')]['Estimated Unemployment Rate (%)'].mean()
post_covid_avg = df[df['Date'] >= pd.to_datetime('2020-03-01')]['Estimated Unemployment Rate (%)'].mean()

print(f"1. Pre-COVID Average Unemployment: {pre_covid_avg:.2f}%")
print(f"2. Post-COVID Average Unemployment: {post_covid_avg:.2f}%")
print(f"   -> Absolute Jump: {(post_covid_avg - pre_covid_avg):.2f}%")

# Highest State
highest_state = state_avg.iloc[0]['Region']
highest_rate = state_avg.iloc[0]['Estimated Unemployment Rate (%)']
print(f"3. Hardest Hit State: {highest_state} (Avg {highest_rate:.2f}% during pandemic)")

# Find the month with the absolute maximum unemployment rate
max_month_row = national_avg.loc[national_avg['Estimated Unemployment Rate (%)'].idxmax()]
print(f"4. Peak Crisis Month: {max_month_row['Date'].strftime('%B %Y')} with {max_month_row['Estimated Unemployment Rate (%)']:.2f}% national average.")

print("\n--- POLICY RECOMMENDATION ---")
print(f"Given the extreme peak in {max_month_row['Date'].strftime('%B %Y')} and the severe impact on {highest_state}, future relief policies must include rapid, state-specific emergency fund releases within the first 30 days of a lockdown, rather than flat national distributions.")
print("---------------------------------------------------------")