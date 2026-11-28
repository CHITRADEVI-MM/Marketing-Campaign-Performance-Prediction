# 📊 Multi-Brand Marketing Campaign Performance Analysis & Prediction

An end-to-end Machine Learning and Data Analytics project that analyzes marketing campaign performance across three leading Indian beauty e-commerce brands—**Nykaa**, **Purplle**, and **Tira**—and predicts **Campaign Revenue** (Regression) and **Campaign Profitability** (Classification) through an interactive **Streamlit** web application.

---

## 🎯 Project Overview

Marketing teams often struggle with fragmented, noisy campaign data containing missing values, multi-channel strings, and inconsistent ROI calculations. This project solves that problem in two stages:

1. **Exploratory Data Analysis (EDA):** Merges and cleans `166,665` campaign records across all three brands to uncover brand-level performance, channel effectiveness, and key revenue drivers.
2. **Predictive Modeling & Deployment:** Trains and evaluates multiple supervised Machine Learning models to predict expected **Revenue** and classify whether a campaign will end in a **Profit or Loss**, deployed via an interactive **Streamlit** dashboard.

---

## 📂 Dataset Summary

* **Sources:** `nykaa_campaign_data_with_nulls.csv`, `purplle_campaign_data_with_nulls.csv`, `tira_campaign_data_with_nulls.csv`
* **Total Records:** `166,665` rows (`55,555` per brand) and `17` columns after merging (`0` exact duplicates)
* **Date Range:** `01-07-2024` to `24-06-2025`
* **Missing Values:** `~3.25%` to `5.01%` across raw columns
* **Feature-Engineered Shape:** `(166,665, 43)`

---

## 🛠️ End-to-End Pipeline & Methodology

### 1. Data Cleaning & Preprocessing
* **Brand Tagging & Merging:** Tagged each dataset with its respective `Brand` name and concatenated them into a unified DataFrame.
* **ID & Date Reconstruction:** Reconstructed missing `Campaign_ID` values per brand (`NY`, `PU`, `TI`) and parsed `Date` into `datetime` format.
* **Missing Value Imputation:**
  * **Categorical columns** (`Campaign_Type`, `Target_Audience`, `Language`, `Customer_Segment`, `Channel_Used`): Imputed using **Mode**.
  * **Numerical columns** (`Duration`, `Impressions`, `Clicks`, `Leads`, `Conversions`, `Acquisition_Cost`, `Engagement_Score`, `Revenue`): Imputed using **Median** to remain robust against right-skewed outliers (e.g., `Acquisition_Cost` mean `₹376.83` vs. median `₹208.72`).
* **ROI Validation:** Identified that `Acquisition_Cost` represents Cost Per Acquisition (per conversion), making $\text{Total Spend} = \text{Acquisition\_Cost} \times \text{Conversions}$. Recalculated ROI using:
  $$\text{ROI} = \frac{\text{Revenue} - (\text{Acquisition\_Cost} \times \text{Conversions})}{\text{Acquisition\_Cost} \times \text{Conversions}}$$

### 2. Feature Engineering
* **Target Creation (`Profit_Flag`):** Engineered a binary target from validated ROI (`1 = Profit` if $\text{ROI} > 0$, `0 = Loss` otherwise), resulting in **77.64% Profit** (`129,397`) and **22.36% Loss** (`37,268`).
* **Multi-Label Encoding:** Split comma-separated `Channel_Used` values (`Email`, `Facebook`, `Google`, `Instagram`, `WhatsApp`, `YouTube`) into 6 binary indicator columns using `str.get_dummies(sep=', ')`.
* **Date & Categorical Encoding:** Extracted `Date_Year`, `Date_Month`, and `Date_Day`, and applied One-Hot Encoding (`pd.get_dummies`) to remaining categorical features.

### 3. Exploratory Data Analysis (EDA)
* **Brand Comparison:** Evaluated average Revenue, Conversions, Acquisition Cost, ROI, and Profit Rate across Nykaa, Purplle, and Tira.
* **Top & Bottom Campaigns:** Analyzed top 10 and bottom 10 revenue-generating campaigns.
* **Channel Effectiveness:** Compared average Revenue, ROI, and Profit Rate across all 6 marketing channels.
* **Correlation Analysis:** Built a correlation heatmap identifying `Conversions` ($r = 0.88$), `Leads` ($r = 0.81$), and `Clicks` ($r = 0.72$) as the strongest positive drivers of Revenue.

---

## 🤖 Model Evaluation & Benchmarks

Both tasks used an `80/20` train-test split (`random_state=42`, stratified for classification) and exceeded the project's $\ge 0.95$ performance benchmarks.

### Regression — Revenue Prediction (Target: $R^2 \ge 0.95$)

| Model | $R^2$ Score | RMSE (₹) | MAE (₹) |
| :--- | :---: | :---: | :---: |
| **Random Forest Regressor** *(Selected)* | **0.9974** | **24,429.11** | **10,194.44** |
| Decision Tree Regressor | 0.9861 | 56,026.55 | 31,849.64 |
| Linear Regression | 0.7820 | 222,242.32 | 140,780.57 |

### Classification — Profit vs. Loss Prediction (Target: Accuracy $\ge 0.95$)
> **Data Leakage Prevention:** `ROI` was strictly excluded from classification features since `Profit_Flag` is derived directly from `ROI`.

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Decision Tree Classifier** *(Selected)* | **98.81%** | **0.9924** | **0.9923** | **0.9924** |
| Random Forest Classifier | 97.40% | 0.9779 | 0.9889 | 0.9834 |
| Logistic Regression | 95.07% | 0.9617 | 0.9753 | 0.9685 |

---

## 💡 Key Business Insights

* **Top Revenue Drivers:** `Conversions` (`60.4%`), `ROI` (`31.1%`), and `Acquisition_Cost` (`8.2%`) explain nearly `99.7%` of Revenue prediction importance.
* **Top Profitability Drivers:** `Acquisition_Cost` (`63.5%`), `Revenue` (`24.6%`), and `Conversions` (`11.0%`) account for `99.1%` of Profit/Loss decisions.
* **Actionable Recommendations:**
  1. **Prioritize CPA Optimization:** Controlling Cost Per Acquisition (`Acquisition_Cost`) is the single strongest lever for turning losing campaigns profitable.
  2. **Optimize Conversion Funnel Over Duration:** Campaign `Duration` has virtually zero correlation with Revenue ($r = 0.00$). Marketing budgets should focus on improving click-to-lead and lead-to-conversion rates rather than extending campaign length.

---

## 🖥️ Streamlit Web Application (`app.py`)

The interactive web app provides two dedicated prediction tabs:
1. **💰 Revenue Prediction:** Estimates expected campaign revenue, total spend, and net profit, accompanied by a **Financial Breakdown** bar chart.
2. **📈 Profit / Loss Prediction:** Classifies campaign profitability with model confidence percentage, calculated true ROI, and a **Campaign Engagement Funnel** chart (`Impressions → Clicks → Leads → Conversions`).

---

## 📁 Project Structure

```text
MarketingCampaignPerformancePrediction(ML)/
├── app.py                                 # Streamlit web application
├── Marketing_Campaign_Performance_Prediction_System.ipynb        # End-to-end EDA & ML training notebook
├── requirements.txt                       # Python dependencies
├── README.md                              # Project documentation
├── revenue_regression_model.pkl           # Saved Random Forest Regressor
├── regression_features.pkl                # Exact feature columns for Regression
├── profit_loss_classification_model.pkl   # Saved Decision Tree Classifier
├── classification_features.pkl            # Exact feature columns for Classification
├── cleaned_campaign_data.csv              # Cleaned dataset deliverable
├── feature_engineered_campaign_data.csv   # Feature-engineered dataset deliverable
└── raw_data/
    ├── nykaa_campaign_data_with_nulls.csv
    ├── purplle_campaign_data_with_nulls.csv
    └── tira_campaign_data_with_nulls.csv
```

---

## ⚙️ Installation & How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone <https://github.com/CHITRADEVI-MM/Marketing-Campaign-Performance-Prediction>
   cd MarketingCampaignPerformancePrediction(ML)
   ```

2. **Install required dependencies:**
   ```bash
   pip install streamlit pandas numpy scikit-learn joblib matplotlib seaborn
   ```

3. **Ensure the 4 saved `.pkl` files** (`revenue_regression_model.pkl`, `regression_features.pkl`, `profit_loss_classification_model.pkl`, `classification_features.pkl`) are placed in the same directory as `app.py`.

4. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

---

## 🧰 Tech Stack

* **Language:** Python 3.x
* **Data Processing:** Pandas, NumPy
* **Visualization:** Matplotlib, Seaborn
* **Machine Learning:** Scikit-learn, Joblib
* **Web Deployment:** Streamlit
