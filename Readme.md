# Customer Churn Prediction with Probability Calibration & Explainable AI (SHAP)

An end-to-end machine learning pipeline built in **Python** to predict telecom customer churn on the **Iranian Churn Dataset**, benchmark four classification algorithms (**Logistic Regression**, **Random Forest**, **XGBoost**, and **CatBoost**), calibrate predicted churn probabilities, and explain model decisions using **SHAP** alongside **Customer Value** ROI targeting.

---

## Project Objectives
1. **Data Auditing & Leakage Prevention:** Deduplicate records (3,150 → 2,850 unique subscribers), standardize whitespace in feature headers, and isolate `Customer Value` as a post-prediction business ROI variable rather than a predictive feature.
2. **Imbalance & Outlier-Aware Modeling:** Address the **5.39 : 1** class imbalance (84.35% Non-Churn vs. 15.65% Churn) and heavy right-skewed usage outliers (`Frequency of SMS` 11.68% outliers, `Subscription Length` 7.30%, `Seconds of Use` 6.63%) using Stratified K-Fold cross-validation and `RobustScaler` / `StandardScaler` pipelines.
3. **Model Benchmarking & Calibration:** Tune and compare **Logistic Regression**, **Random Forest**, **XGBoost**, and **CatBoost** using ROC-AUC, Precision-Recall AUC, F1-score, and Brier Score calibration (`CalibratedClassifierCV`).
4. **Business-Driven Explainability:** Use **SHAP** to identify key churn drivers (`Complains`, `Status`, `Subscription Length`, `Frequency of use`, `Call Failure`) and prioritize high-risk, high-`Customer Value` accounts for retention campaigns.

---

## Dataset Overview (`data/Customer Churn.csv`)
* **Original Size:** 3,150 rows × 14 columns (0 missing values; 300 exact duplicate rows removed → **2,850 unique rows**)
* **Target Variable (`y`):** `Churn` (`0` = Retained: 2,404 [84.35%], `1` = Churned: 446 [15.65%])
* **Business Variable:** `Customer Value` (continuous monetary score reserved for retention ROI prioritization)
* **Predictive Features (12):** `Call Failure`, `Complains`, `Subscription Length`, `Charge Amount`, `Seconds of Use`, `Frequency of use`, `Frequency of SMS`, `Distinct Called Numbers`, `Age Group`, `Tariff Plan`, `Status`, `Age`

---

## Repository Structure

```text
Customer-Churn-Prediction-XAI/
├── data/
│   └── Customer Churn.csv
├── notebooks/
│   └── customer_churn_prediction.ipynb
├── outputs/
│   └── figures/
├── .gitignore
├── requirements.txt
└── README.md