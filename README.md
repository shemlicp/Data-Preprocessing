# Employee Data Preprocessing Pipeline

## Project Overview
This project designs and implements an end-to-end data preprocessing pipeline in Python to prepare raw employee records (`Employees.csv`) for machine learning. It addresses common real-world data quality challenges—including duplicate entries, hidden missing values, inconsistent categorical labels, outliers, and varying feature scales—to produce clean, reliable, and model-ready datasets.

---

## Dataset Summary
* **File:** `Employees.csv`
* **Raw Dimensions:** 148 rows × 6 columns
* **Features:**
  * `Company`: Employer name (categorical)
  * `Age`: Employee age in years (numerical)
  * `Salary`: Employee compensation (numerical)
  * `Place`: Work city/location (categorical)
  * `Country`: Work country (categorical)
  * `Gender`: Binary gender indicator (`0` or `1`)

---

## Preprocessing Workflow

### 1. Data Exploration
* Inspected dataset dimensions and listed all unique values along with their counts across each feature.
* Generated descriptive statistics (`.describe(include='all')`) to examine central tendency, spread, and missingness.
* Standardized all column names to lowercase and stripped whitespace for consistent indexing.

### 2. Data Cleaning
* **Duplicate Removal:** Identified and removed exact duplicate rows to prevent bias.
* **Invalid Value Handling:** Converted impossible `0` entries in the `age` column into `NaN` so they do not skew age statistics.
* **Format Standardization:** Corrected inconsistent spellings in categorical fields (e.g., `Congnizant` → `Cognizant`, `Podicherry` → `Pondicherry`, `Infosys Pvt Lmt` → `Infosys`).
* **Outlier Detection:** Applied the Interquartile Range (**IQR**) method (`Q1 - 1.5 * IQR` and `Q3 + 1.5 * IQR`) and visualized distributions using Matplotlib boxplots.
* **Missing Value Imputation:** Imputed numerical missing values (`age`, `salary`) using the **median** (to remain robust against outliers) and categorical missing values (`company`, `place`) using the **mode**.

### 3. Data Analysis & Visualization
* **Conditional Filtering:** Extracted records matching `age > 40` and `salary < 5000` to identify senior employees in lower compensation brackets.
* **Relationship Analysis:** Plotted a scatter chart comparing `age` vs. `salary` across the workforce.
* **Geographic Distribution:** Aggregated employee headcount by `place` and visualized city-wise counts using a bar chart (with **Mumbai** and **Calcutta** representing the largest hubs).

### 4. Data Encoding
* Converted string columns (`company`, `place`, `country`) into machine-readable numerical formats using two approaches:
  * **Label Encoding:** Assigned integer IDs to categories for compact representation.
  * **One-Hot Encoding:** Created binary indicator columns (`pd.get_dummies(..., drop_first=True)`) to prevent models from assuming false ordinal relationships between nominal cities or companies.

### 5. Feature Scaling
* Standardized the one-hot encoded feature matrix using two scalers from `scikit-learn`:
  * **StandardScaler:** Centered features around a mean of `0` with a standard deviation of `1` (suited for linear models, SVMs, and PCA).
  * **MinMaxScaler:** Rescaled all feature values to a strict `[0, 1]` range (suited for neural networks and distance-based algorithms like KNN).

---

## Technologies Used
* **Python 3**
* **Pandas & NumPy** (Data manipulation, cleaning, and encoding)
* **Matplotlib** (Boxplots, scatter plots, and bar charts)
* **Scikit-Learn** (`LabelEncoder`, `StandardScaler`, `MinMaxScaler`)

---

## How to Run
1. Place `Employees.csv` in the same directory as the notebook or script.
2. Ensure required libraries are installed:
   ```bash
   pip install pandas numpy matplotlib scikit-learn
   ```
3. Run the preprocessing script or Jupyter Notebook cells sequentially from top to bottom.
