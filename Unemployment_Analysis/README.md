# 📊 Unemployment Rate Analysis in India (COVID-19 Impact)

## 📝 Project Overview

This project was completed as part of a **Data Science Internship at CodeAlpha**. The primary objective is to analyze India's unemployment rate data to quantify the economic shock caused by the COVID-19 pandemic.

By comparing **pre-lockdown** and **post-lockdown** unemployment trends, this analysis identifies major regional patterns and develops **data-driven insights** that can support future economic and social policy decisions.

---

# 🎯 Objectives

- **Quantify the Shock**
  - Compare unemployment rates before and after the nationwide lockdown in March 2020.

- **Regional Analysis**
  - Analyze differences between **Rural vs Urban** unemployment.
  - Identify the states most severely affected by the crisis.

- **Policy Formulation**
  - Translate analytical findings into actionable recommendations such as targeted relief funding for vulnerable populations like urban daily-wage workers.

---

# 🛠️ Methodology & Blueprint

## Step 1: Environment Setup & Data Loading

Python was used as the primary analytical tool.

### Libraries Used

- `pandas` → Data manipulation
- `numpy` → Numerical operations
- `matplotlib` → Data visualization
- `seaborn` → Statistical plotting & advanced visualizations

---

## Step 2: Data Cleaning & Preprocessing

Real-world datasets often contain inconsistencies and hidden formatting issues. The following preprocessing steps were implemented:

### ✅ Null Handling

Removed hidden empty rows exported from the source dataset.

```python
df.dropna(how='all')
```

### ✅ String Cleaning

Eliminated invisible trailing spaces in column names that could trigger `KeyError` exceptions.

```python
df.columns.str.strip()
```

### ✅ Date Parsing

Converted textual date strings into proper datetime objects to enable accurate chronological plotting.

```python
pd.to_datetime()
```

---

# 📈 Step 3: Exploratory Data Analysis (EDA)

The analysis first established a **pre-crisis baseline** to understand normal unemployment behavior before the pandemic.

### Key EDA Operations

- Used `df.describe()` to evaluate overall data health.
- Generated histograms to visualize unemployment rate distributions.
- Measured central tendency and spread of the dataset.

### 🔍 Key Statistical Insight

- The **mean unemployment rate** was significantly skewed upward due to COVID-19 spikes.
- The **standard deviation** was exceptionally high, mathematically confirming the extreme volatility introduced by the pandemic.

---

# 🦠 Step 4: Investigating the COVID-19 Impact

## 📉 Time Series Analysis

A chronological line plot was created featuring a marker for the nationwide lockdown period.

### Major Finding

The sudden leap in unemployment immediately after lockdown implementation demonstrates a strong correlation between:

- Mobility restrictions
- Economic shutdown
- Employment collapse

### Comparative Analysis

Exact average unemployment rates were calculated for:

- **Pre-COVID Period**
- **During-COVID Period**

This provided measurable dimensions to the economic shock.

---

# 🌍 Step 5: Regional Deep Dive

## 📊 State-wise Horizontal Bar Chart

A state-level analysis was performed to identify unemployment hotspots.

### Why This Matters

National averages often hide local suffering.

For example:

- A national unemployment average of **20%**
- Could actually represent:
  - One state at **5%**
  - Another at **35%**

This visualization successfully identifies the regions requiring urgent intervention and economic relief.

---

# 🐛 Key Learnings: The "Date Format" Bug

During preprocessing, a critical issue was encountered where all `Date` values were converted into:

```python
NaT (Not a Time)
```

This caused empty graphs and broken visualizations.

## ❌ Root Cause

The dataset contained:

- Invisible spaces inside date strings

Example:

```python
" 31-05-2020 "
```

Additionally, Pandas defaulted to the **American MM-DD-YYYY format**, causing parsing failures when values like `31` were interpreted as months.

---

## ✅ The Fix

### Step 1: Remove Invisible Spaces

```python
df['Date'].astype(str).str.strip()
```

### Step 2: Explicitly Force Indian Date Format

```python
format='%d-%m-%Y'
```

This created a robust and error-free preprocessing pipeline.

---

# 🚀 Upcoming Enhancements (v2.0)

The current version successfully captures the core impact of COVID-19 on unemployment trends. Future improvements include:

## 🔥 Correlation Heatmap

Investigate whether rising unemployment directly correlates with:

- Declining labor force participation
- Workers giving up job searches entirely

## 📈 Time-Series Smoothing

Implement a **3-Month Rolling Average** to:

- Reduce monthly noise
- Reveal true underlying economic trends

## ⚡ MoM Volatility Metrics

Programmatically calculate:

- Highest Month-over-Month unemployment jumps
- Sharpest employment collapses during crisis periods

---

# 📌 Conclusion

This project demonstrates how data analytics can be used to:

- Measure economic disruption
- Identify vulnerable regions
- Support evidence-based policy recommendations

The COVID-19 pandemic introduced unprecedented labor market volatility, and this analysis provides a quantitative foundation for understanding its long-term impact on India's workforce.

---

# 🧠 Skills Demonstrated

- Data Cleaning & Preprocessing
- Exploratory Data Analysis (EDA)
- Time Series Analysis
- Statistical Interpretation
- Data Visualization
- Policy-Oriented Analytical Thinking
- Debugging Real-World Dataset Issues

---

# 💻 Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Jupyter Notebook