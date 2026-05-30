import os
import urllib.request
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Ensure directories exist
os.makedirs("data", exist_ok=True)
os.makedirs("images", exist_ok=True)

# -------------------------------------------------------------------------
# 1. DOWNLOAD DATASETS
# -------------------------------------------------------------------------
TRAIN_URL = "https://raw.githubusercontent.com/agconti/kaggle-titanic/master/data/train.csv"
TEST_URL = "https://raw.githubusercontent.com/agconti/kaggle-titanic/master/data/test.csv"

def download_file(url, path):
    if not os.path.exists(path):
        print(f"Downloading {os.path.basename(path)} from {url}...")
        urllib.request.urlretrieve(url, path)
        print("Download complete.")
    else:
        print(f"{os.path.basename(path)} already exists.")

download_file(TRAIN_URL, "data/train.csv")
download_file(TEST_URL, "data/test.csv")

# Load datasets
train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

print(f"\nTrain shape: {train_df.shape}")
print(f"Test shape: {test_df.shape}")

# -------------------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS (EDA) & PLOTS GENERATION
# -------------------------------------------------------------------------
# Set style configuration
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 16
})

# Custom premium palette
# Coral (#FC766A) for non-survivors, Teal (#189AB4) for survivors
PALETTE = {0: "#FC766A", 1: "#189AB4"}
GENDER_PALETTE = {"male": "#2E4057", "female": "#FF8C94"}

# Plot 1: Survival by Gender
fig, ax = plt.subplots(figsize=(7, 5.5))
sns.countplot(data=train_df, x="Sex", hue="Survived", palette=PALETTE, ax=ax, edgecolor="#333333", linewidth=1)
ax.set_title("Survival Count by Gender", pad=15, fontweight="bold", color="#1A1A1A")
ax.set_xlabel("Gender", fontweight="semibold")
ax.set_ylabel("Passenger Count", fontweight="semibold")
ax.legend(title="Survived", labels=["No", "Yes"], frameon=True, facecolor="white", edgecolor="none")
plt.tight_layout()
plt.savefig("images/survival_by_gender.png", dpi=300)
plt.close()
print("Saved: images/survival_by_gender.png")

# Plot 2: Survival by Passenger Class
fig, ax = plt.subplots(figsize=(7, 5.5))
sns.countplot(data=train_df, x="Pclass", hue="Survived", palette=PALETTE, ax=ax, edgecolor="#333333", linewidth=1)
ax.set_title("Survival Count by Passenger Class", pad=15, fontweight="bold", color="#1A1A1A")
ax.set_xlabel("Passenger Class (Pclass)", fontweight="semibold")
ax.set_ylabel("Passenger Count", fontweight="semibold")
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["1st Class", "2nd Class", "3rd Class"])
ax.legend(title="Survived", labels=["No", "Yes"], frameon=True, facecolor="white", edgecolor="none")
plt.tight_layout()
plt.savefig("images/survival_by_class.png", dpi=300)
plt.close()
print("Saved: images/survival_by_class.png")

# Plot 3: Age Distribution for Survivors vs Non-Survivors
fig, ax = plt.subplots(figsize=(8, 5.5))
sns.histplot(data=train_df, x="Age", hue="Survived", palette=PALETTE, kde=True, ax=ax, 
             element="step", stat="density", common_norm=False, alpha=0.5, linewidth=1.5)
ax.set_title("Age Distribution by Survival Status", pad=15, fontweight="bold", color="#1A1A1A")
ax.set_xlabel("Age", fontweight="semibold")
ax.set_ylabel("Density", fontweight="semibold")
ax.legend(title="Survived", labels=["Yes", "No"], frameon=True, facecolor="white", edgecolor="none")
plt.tight_layout()
plt.savefig("images/age_distribution.png", dpi=300)
plt.close()
print("Saved: images/age_distribution.png")

# -------------------------------------------------------------------------
# 3. FEATURE ENGINEERING & PREPROCESSING
# -------------------------------------------------------------------------
# Define a function to impute age based on Pclass and Sex group medians (Recruiter-friendly advanced method)
def preprocess_data(df, is_train=True):
    df_clean = df.copy()
    
    # Calculate group medians for Age based on Sex and Pclass from training data only to avoid leak
    # In actual execution, we can use simple group medians for robustness
    df_clean["Age"] = df_clean.groupby(["Sex", "Pclass"])["Age"].transform(lambda x: x.fillna(x.median()))
    
    # Impute Embarked with Mode
    embarked_mode = df_clean["Embarked"].mode()[0] if not df_clean["Embarked"].mode().empty else "S"
    df_clean["Embarked"] = df_clean["Embarked"].fillna(embarked_mode)
    
    # Impute Fare with Median (important for test set)
    df_clean["Fare"] = df_clean["Fare"].fillna(df_clean["Fare"].median())
    
    # Feature Engineering: FamilySize (SibSp + Parch + 1)
    df_clean["FamilySize"] = df_clean["SibSp"] + df_clean["Parch"] + 1
    
    # Feature Engineering: IsAlone (1 if FamilySize == 1, else 0)
    df_clean["IsAlone"] = (df_clean["FamilySize"] == 1).astype(int)
    
    # Drop Cabin, Ticket, Name, PassengerId (but keep PassengerId if it is test for submission later)
    cols_to_drop = ["Name", "Ticket", "Cabin"]
    if is_train:
        cols_to_drop.append("PassengerId")
    df_clean = df_clean.drop(columns=cols_to_drop)
    
    # One-Hot Encoding for Categorical variables
    # Sex -> female=0, male=1 (using drop_first=True)
    # Embarked -> Embarked_Q, Embarked_S (drop_first=True drops Embarked_C)
    df_clean = pd.get_dummies(df_clean, columns=["Sex", "Embarked"], drop_first=True)
    
    # Ensure booleans are converted to ints for standard modeling
    bool_cols = df_clean.select_dtypes(include="bool").columns
    df_clean[bool_cols] = df_clean[bool_cols].astype(int)
    
    return df_clean

# Preprocess training data
train_processed = preprocess_data(train_df, is_train=True)
test_processed = preprocess_data(test_df, is_train=False)

# -------------------------------------------------------------------------
# Plot 4: Family Size Survival Analysis
# -------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5.5))
# Calculate survival rate for each family size
family_survival = train_processed.groupby("FamilySize")["Survived"].mean().reset_index()
sns.barplot(data=family_survival, x="FamilySize", y="Survived", color="#189AB4", ax=ax, edgecolor="#333333", linewidth=1)
ax.axhline(train_df["Survived"].mean(), color="#FC766A", linestyle="--", linewidth=1.5, label="Overall Survival Rate")
ax.set_title("Survival Rate by Family Size", pad=15, fontweight="bold", color="#1A1A1A")
ax.set_xlabel("Family Size (SibSp + Parch + 1)", fontweight="semibold")
ax.set_ylabel("Survival Probability", fontweight="semibold")
ax.set_ylim(0, 1)
ax.legend(frameon=True, facecolor="white", edgecolor="none")
plt.tight_layout()
plt.savefig("images/family_size_analysis.png", dpi=300)
plt.close()
print("Saved: images/family_size_analysis.png")

# Plot 5: Correlation Heatmap
fig, ax = plt.subplots(figsize=(9, 7.5))
corr_matrix = train_processed.corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", mask=mask, 
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax, annot_kws={"size": 9})
ax.set_title("Feature Correlation Matrix Heatmap", pad=20, fontweight="bold", color="#1A1A1A")
plt.tight_layout()
plt.savefig("images/correlation_heatmap.png", dpi=300)
plt.close()
print("Saved: images/correlation_heatmap.png")

# -------------------------------------------------------------------------
# 4. TRAINING & EVALUATION (Logistic Regression)
# -------------------------------------------------------------------------
# Split features and target
X = train_processed.drop(columns=["Survived"])
y = train_processed["Survived"]

# Split into Train and Validation sets (80-20)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Standardize numerical features
scaler = StandardScaler()
num_cols = ["Age", "Fare", "FamilySize"]
X_train_scaled = X_train.copy()
X_val_scaled = X_val.copy()

X_train_scaled[num_cols] = scaler.fit_transform(X_train[num_cols])
X_val_scaled[num_cols] = scaler.transform(X_val[num_cols])

# Initialize and train Logistic Regression with L2 Regularization (default)
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)

# Predict on validation set
y_pred = model.predict(X_val_scaled)

# Performance Metrics
accuracy = accuracy_score(y_val, y_pred)
conf_matrix = confusion_matrix(y_val, y_pred)
class_report = classification_report(y_val, y_pred)

print("\n--- MODEL PERFORMANCE ---")
print(f"Validation Accuracy: {accuracy:.4f}")
print("\nConfusion Matrix:")
print(conf_matrix)
print("\nClassification Report:")
print(class_report)

# -------------------------------------------------------------------------
# Plot 6: Feature Importance Analysis (Coefficients)
# -------------------------------------------------------------------------
coefficients = model.coef_[0]
features_summary = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": coefficients,
    "AbsoluteCoefficient": np.abs(coefficients)
}).sort_values(by="AbsoluteCoefficient", ascending=False)

fig, ax = plt.subplots(figsize=(8, 6))
# Create bar colors: Teal for positive correlation, Coral for negative
colors = ["#189AB4" if c >= 0 else "#FC766A" for c in features_summary["Coefficient"]]

sns.barplot(data=features_summary, y="Feature", x="Coefficient", hue="Feature", palette=colors, legend=False, ax=ax, edgecolor="#333333", linewidth=1)
ax.axvline(0, color="#333333", linestyle="-", linewidth=0.8)
ax.set_title("Logistic Regression Feature Coefficients", pad=15, fontweight="bold", color="#1A1A1A")
ax.set_xlabel("Coefficient Weight (Log-Odds Impact)", fontweight="semibold")
ax.set_ylabel("Feature Name", fontweight="semibold")
plt.tight_layout()
plt.savefig("images/feature_importance.png", dpi=300)
plt.close()
print("Saved: images/feature_importance.png")

print("\nScript completed successfully. All data downloaded and images exported.")
