# Credit Score Prediction

Read the full write-up on Medium: [How I Built a Machine Learning System to Predict Credit Scores](https://medium.com/p/40b585d071d6)

---

## Project Overview

This project builds a machine learning system to predict whether a person's credit score is **Poor**, **Standard**, or **Good** based on their financial behaviour. It covers the full pipeline from raw data to deployed model, combining supervised learning, unsupervised clustering, dimensionality reduction, and ensemble methods.

The dataset was reduced to 20% of its original size for computational efficiency and processed through a comprehensive preprocessing pipeline before training.

---

## Dataset

- **Source:** Loaded directly from Google Drive via URL — no manual download needed
- **Size:** ~20% sample of the full dataset (randomly sampled with seed 42)
- **Target variable:** `Credit_Score` — Poor (0), Standard (1), Good (2)
- **Features:** 28 columns including income, loan history, payment behaviour, credit utilisation, and more

---

## Project Structure

```
credit-score-prediction/
├── Credit_Score_Prediction.ipynb   # Main notebook — all code
├── README.md                       # This file
```

---

## Full Pipeline

```
1. Problem Definition
   ├── Supervised: predict credit score class (Poor / Standard / Good)
   └── Unsupervised: discover natural groupings in financial data

2. Data Collection
   ├── Load dataset from Google Drive
   └── Reshuffle and reduce to 20% for processing efficiency

3. Exploratory Data Analysis (EDA)
   ├── Dataset shape, dtypes, memory usage
   ├── Summary statistics and boxplots
   ├── Missing value counts and heatmap
   ├── Duplicate row detection (pie chart)
   ├── Feature distribution histograms
   ├── Correlation matrix heatmap
   ├── Target variable distribution
   ├── Outlier box plots per column
   ├── High cardinality check
   ├── Scatter plot matrix
   └── Feature interaction plots (boxplot, pairplot, scatterplot)

4. Data Preprocessing
   ├── Handle missing values (median for numerical, mode for categorical)
   ├── Drop irrelevant columns (ID, Customer_ID, Name, Age, SSN)
   ├── Encode categorical columns:
   │   ├── Month → Ordinal (1–8)
   │   ├── Occupation → One-Hot Encoding
   │   ├── Credit_Mix → Ordinal (Bad=0, Standard=1, Good=2)
   │   ├── Credit_Score → Ordinal (Poor=0, Standard=1, Good=2)
   │   ├── Payment_of_Min_Amount → Binary (Yes=1, No=0)
   │   ├── Payment_Behaviour → One-Hot Encoding
   │   └── Type_of_Loan → One-Hot Encoding
   ├── Convert Credit_History_Age text → total months (regex)
   ├── Handle negative values (replace with NaN → fill with median)
   ├── Handle special characters in columns
   └── Save cleaned data to cleaned_data.csv

5. Outlier Detection & Removal
   └── IQR Method (best results vs Z-score and others)

6. Standardisation
   └── StandardScaler (required for PCA and UMAP)

7. Class Imbalance Handling
   ├── SMOTE
   ├── Undersampling
   └── Oversampling ← best results, used for all supervised models

8. Dimensionality Reduction
   ├── PCA (2 components) — scatter plot visualisation
   └── UMAP (2 components) — better cluster separation

9. Supervised Model Development (on PCA + Oversampled data)
   ├── Logistic Regression      → 66.57%
   ├── Random Forest            → 79.32% ← best supervised model
   ├── K-Nearest Neighbours     → 66.18%
   ├── Naive Bayes              → 64.51%
   ├── XGBoost                  → 70.97%
   ├── SVM (linear kernel)      → 66.47%
   └── Decision Tree            → 75.76%

10. Unsupervised Clustering
    ├── K-Means (Elbow Method → 3 clusters, Silhouette Score)
    └── Hierarchical Clustering (Normal vs Oversampled datasets)

11. Ensemble Learning
    ├── Bagging (Decision Trees) → 88.55% accuracy, AUC-ROC 0.99 ← best overall
    ├── Boosting (AdaBoost)      → 66.93% accuracy, AUC-ROC 0.87
    └── Voting Classifier        → 74.44% accuracy, AUC-ROC 0.97
```

---

## Results Summary

### Supervised Models

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Logistic Regression | 66.57% | 0.74 | 0.71 | 0.74 |
| Random Forest | **79.32%** | **0.80** | **0.85** | **0.83** |
| KNN | 66.18% | 0.63 | 0.70 | 0.66 |
| Naive Bayes | 64.51% | 0.62 | 0.74 | 0.68 |
| XGBoost | 70.97% | 0.75 | 0.72 | 0.75 |
| SVM | 66.47% | 0.64 | 0.75 | 0.69 |
| Decision Tree | 75.76% | 0.75 | 0.76 | 0.75 |

### Ensemble Methods

| Method | Accuracy | AUC-ROC |
|---|---|---|
| Bagging | **88.55%** | **0.99** |
| Voting Classifier | 74.44% | 0.97 |
| Boosting (AdaBoost) | 66.93% | 0.87 |

**Best individual model:** Random Forest — 79.32%
**Best overall:** Bagging — 88.55%

---

## Key Findings

- Oversampling on PCA-reduced data consistently outperformed undersampling and SMOTE
- IQR outlier removal produced better model performance than Z-score methods
- Ensemble methods (especially Bagging) significantly outperform individual classifiers
- Naive Bayes was the weakest model — feature independence assumption does not hold for financial data
- Dimensionality reduction via PCA enabled fast, competitive training on 2D representations

---

## How to Run

**Install dependencies:**
```bash
pip install pandas numpy seaborn matplotlib scikit-learn xgboost imbalanced-learn umap-learn plotly
```

**Run the notebook:**
```bash
jupyter notebook Credit_Score_Prediction.ipynb
```

Or open directly in Google Colab — the dataset loads automatically from Google Drive.

---

## Technologies Used

| Library | Purpose |
|---|---|
| pandas | Data loading and manipulation |
| numpy | Numerical operations |
| matplotlib / seaborn | Data visualisation |
| scikit-learn | Preprocessing, models, and evaluation |
| imbalanced-learn | SMOTE, RandomOverSampler, RandomUnderSampler |
| xgboost | XGBoost classifier |
| umap-learn | UMAP dimensionality reduction |
| plotly | Interactive scatter plots |

---

## Evaluation Metrics Used

- **Accuracy** — overall correctness
- **Precision** — of all predicted positives, how many were correct
- **Recall** — of all actual positives, how many were correctly identified
- **F1 Score** — harmonic mean of precision and recall
- **Confusion Matrix** — class-by-class breakdown of predictions
- **AUC-ROC** — area under the receiver operating characteristic curve (ensemble models)
- **Silhouette Score** — quality of clustering separation

---

## License

This project is for academic purposes. Dataset sourced from Kaggle via Google Drive.
