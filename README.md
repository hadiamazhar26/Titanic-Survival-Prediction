# Titanic Survival Prediction: Machine Learning Portfolio Project

[![Python Version](https://img.shields.io/badge/Python-3.8%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=flat&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=flat&logo=numpy&logoColor=white)](https://numpy.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-Teal.svg?style=flat)](https://seaborn.pydata.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

An end-to-end, recruiter-ready machine learning classification project using the Kaggle Titanic dataset. Rather than a basic introductory tutorial, this project showcases **production-grade engineering workflows**, **advanced subgroup imputation**, **substantive feature engineering**, and **rigorous model deconstruction** using regularized Logistic Regression.

---

## 1. Project Overview & Business Case

In predictive analytics, establishing a rigorous, explainable baseline is critical. This repository implements a complete binary classification pipeline to predict passenger survival during the RMS Titanic disaster of April 15, 1912. 

Our regularized Logistic Regression model achieves a strong **validation accuracy of 81.01%**. Crucially, the model's coefficients are fully standardized, allowing us to mathematically unpack the exact socio-demographic drivers of survival.

---

## 2. Technical Architecture & Folder Structure

This project maintains a highly clean, modular, and professional repository layout:

```
Titanic-Survival-Prediction/
│
├── data/
│   ├── train.csv                # Kaggle training dataset (891 records)
│   └── test.csv                 # Kaggle evaluation dataset (418 records)
│
├── notebooks/
│   └── titanic_analysis.ipynb   # Rich, 13-section analytical notebook
│
├── images/
│   ├── survival_by_gender.png   # Gender survival distribution plot
│   ├── survival_by_class.png    # Class-wise survival counts
│   ├── age_distribution.png     # KDE age-density analysis
│   ├── correlation_heatmap.png  # Triangular feature correlation matrix
│   ├── family_size_analysis.png  # Family size survival probability bar
│   ├── confusion_matrix.png     # Validation set confusion matrix
│   └── feature_importance.png   # Sorted model coefficient weights
│
├── requirements.txt             # Project dependencies
├── generate_assets.py           # Production automation pipeline script
├── .gitignore                   # Clean Git tracking file
└── README.md                    # Beautiful landing page (this file)
```

---

## 3. Machine Learning Pipeline Workflow

Our development workflow represents a complete production-grade machine learning cycle:

```mermaid
flowchart LR
    A[Data Ingestion] --> B[Advanced Group Imputation]
    B --> C[Feature Engineering]
    C --> D[One-Hot Encoding]
    D --> E[Standard Feature Scaling]
    E --> F[Stratified Data Split]
    F --> G[L2 Regularized Training]
    G --> H[Model Deconstruction]
    H --> I[Recruiter Evaluation]
```

1. **Ingestion**: Automated script retrieves Kaggle datasets dynamically from raw verified repositories.
2. **Preprocessing & Group Imputation**:
   * *Age Imputation*: Missing ages (177 in train, 86 in test) are imputed by grouping passengers by `Sex` and `Pclass` and calculating subgroup medians. This preserves local density distributions.
   * *Cabin Indicator*: The high-cardinality `Cabin` feature (>77% missing) is dropped for baseline interpretation, with plans to extract deck prefixes in future runs.
   * *Data Audits*: Missing fares are filled with class-based medians, and missing embarked locations are imputed with the dataset mode (`S`).
3. **Feature Engineering**:
   * **FamilySize**: Established as $\text{SibSp} + \text{Parch} + 1$, reflecting the passenger's total family unit size.
   * **IsAlone**: A binary indicator representing single-passenger travel status (1 if `FamilySize == 1` else 0).
4. **Encoding & Column Transformation**: Applying `pd.get_dummies` with `drop_first=True` to create clean, non-collinear indicator features (`Sex_male`, `Embarked_Q`, `Embarked_S`).
5. **Feature Standardization**: Continuous numeric parameters (`Age`, `Fare`, `FamilySize`) are standard-scaled ($\mu=0, \sigma=1$) using a training-fit-only `StandardScaler` to prevent information leakage.
6. **Model Training**: A $L_2$-regularized `LogisticRegression` baseline classifier is fit on the scaled training features.

---

## 4. Key Visual Results & EDA

We utilize a modern, high-contrast palette (**Teal** `#189AB4` for survivors and **Coral** `#FC766A` for non-survivors) with premium typography to deliver publication-quality visual aids.

### Demographic & Survival Distribution
Our exploratory data analysis reveals strong, structural drivers of survival.

| Survival by Gender | Feature Importance (Model Weights) |
|:---:|:---:|
| ![Survival by Gender](images/survival_by_gender.png) | ![Feature Importance](images/feature_importance.png) |

> [!NOTE]
> * **Gender Priority (Survival by Gender)**: Females had an overwhelmingly higher survival rate compared to males. This represents the core evacuation protocol followed during the Titanic disaster.
> * **Statistical Log-Odds (Feature Coefficients)**: Holding all other factors constant, being male decreases the survival log-odds by **2.62**, corresponding to a **92.7% reduction** in the odds of survival ($e^{-2.62} \approx 0.073$).

---

## 5. Model Evaluation Metrics

Basic accuracy is insufficient for serious classification audits. Below is the full evaluation performance across stratified validation samples:

### Quantitative Performance Matrix

| Metric | Deceased (Class 0) | Survived (Class 1) | Overall Model Score |
|:---|:---:|:---:|:---:|
| **Precision** | 0.82 | 0.79 | — |
| **Recall (Sensitivity)** | 0.88 | 0.70 | — |
| **F1-Score** | 0.85 | 0.74 | — |
| **Total Accuracy** | — | — | **81.01%** |

### Validation Confusion Matrix
Our confusion matrix details the distribution of our model's predictions:

```
                  Predicted Deceased   Predicted Survived
Actual Deceased          97                    13
Actual Survived          21                    48
```

### Domain Interpretation
* **Precision (78%)**: Out of all passengers predicted to survive, **78%** actually survived. This minimizes the risk of false positives.
* **Recall (70%)**: Out of all passengers who actually survived, our model successfully identified **70%** of them. In high-risk rescue logistics, maximizing recall (catching individuals who need lifeboat access) is critical.

---

## 6. Key Domain Takeaways

* **Evacuation Code**: The social expectation of prioritising women and children is mathematically verified as the strongest predictive driver of survival.
* **Socio-Economic Barriers**: Ticket pricing and class designations acted as physical barriers to survival. Moving to a lower socioeconomic class significantly decreases the survival log-odds.
* **Social Units**: Medium-sized family units (2-4 people) had the highest survival rates. Individual travelers suffered from lack of support networks, while large families faced severe coordination challenges during the chaos.

---

## 7. How to Run & Reproduce Results

### Prerequisites
Make sure you have Python 3.8+ installed on your system.

### 1. Clone the Repository
```bash
git clone https://github.com/hadiamazhar26/Titanic-Survival-Prediction.git
cd Titanic-Survival-Prediction
```

### 2. Set Up a Virtual Environment (Recommended)
```powershell
# Windows PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Execute the Automation Script
Run the automated pipeline to download the datasets, fit the models, evaluate statistics, and export all high-resolution visuals to `images/`:
```bash
python generate_assets.py
```

### 5. Open the Notebook
Explore the full, documented 13-section machine learning journey:
```bash
jupyter notebook notebooks/titanic_analysis.ipynb
```

---

## 8. Future Improvements

To elevate this model's performance to Kaggle Top 5% levels, the following advanced steps are planned for future development:
1. **Title Feature Extraction**: Scraping names for titles like *Master.* (identifying young boys with higher survival priority) or *Rev.* (representing clergymen who sacrificed themselves, possessing a 0% survival rate).
2. **Deck & Port Analytics**: Mining the first character of the Cabin feature to capture physical deck proximity to lifeboats.
3. **Advanced Tree-Ensembles**: Transitioning from a linear baseline to non-linear tree-based ensembles (such as **Random Forests**, **Gradient Boosting (GBM)**, and **XGBoost**) to capture complex, non-linear interactions automatically.
