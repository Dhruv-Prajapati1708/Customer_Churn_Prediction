# %% [markdown]
# # Project: Customer Churn Prediction
# **Goal:** Predict when customers are likely to cancel their subscription/service.
# **Methodology:** Preprocessing, exploratory data analysis, class imbalance handling (SMOTE), and model training using Logistic Regression & Random Forest.

# %%
# Import necessary libraries
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

# Set aesthetics for plots
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# %% [markdown]
# ## 1. Load the Dataset
# We will download the standard IBM Telco Customer Churn dataset. 
# If there are any network issues, we will fall back to generating a realistic synthetic dataset to ensure the code executes successfully.

# %%
DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

def load_data():
    try:
        print("Attempting to load Telco Churn dataset from IBM raw source...")
        df = pd.read_csv(DATA_URL)
        print(f"Successfully loaded dataset with shape: {df.shape}")
        return df
    except Exception as e:
        print(f"Could not download dataset: {e}")
        print("Generating a synthetic fallback dataset with similar structure for demonstration...")
        
        # Seed for reproducibility
        np.random.seed(42)
        n_samples = 1000
        
        synthetic_data = {
            'customerID': [f'{i:04d}-XYZ' for i in range(n_samples)],
            'gender': np.random.choice(['Female', 'Male'], n_samples),
            'SeniorCitizen': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
            'Partner': np.random.choice(['Yes', 'No'], n_samples),
            'Dependents': np.random.choice(['Yes', 'No'], n_samples, p=[0.7, 0.3]),
            'tenure': np.random.randint(1, 73, n_samples),
            'PhoneService': np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1]),
            'MultipleLines': np.random.choice(['No phone service', 'No', 'Yes'], n_samples),
            'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples),
            'OnlineSecurity': np.random.choice(['No', 'Yes', 'No internet service'], n_samples),
            'OnlineBackup': np.random.choice(['No', 'Yes', 'No internet service'], n_samples),
            'DeviceProtection': np.random.choice(['No', 'Yes', 'No internet service'], n_samples),
            'TechSupport': np.random.choice(['No', 'Yes', 'No internet service'], n_samples),
            'StreamingTV': np.random.choice(['No', 'Yes', 'No internet service'], n_samples),
            'StreamingMovies': np.random.choice(['No', 'Yes', 'No internet service'], n_samples),
            'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.5, 0.25, 0.25]),
            'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples),
            'PaymentMethod': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], n_samples),
            'MonthlyCharges': np.random.uniform(18, 120, n_samples),
            'TotalCharges': []
        }
        
        # Calculate reasonable TotalCharges based on tenure and MonthlyCharges
        for i in range(n_samples):
            tc = synthetic_data['tenure'][i] * synthetic_data['MonthlyCharges'][i] * np.random.uniform(0.95, 1.05)
            # Add some missing values (spaces) as in the real dataset
            if np.random.rand() < 0.01:
                synthetic_data['TotalCharges'].append(" ")
            else:
                synthetic_data['TotalCharges'].append(f"{tc:.2f}")
                
        # Generate target: Churn (higher probability for month-to-month and low tenure)
        churn_prob = []
        for i in range(n_samples):
            prob = 0.1
            if synthetic_data['Contract'][i] == 'Month-to-month':
                prob += 0.3
            if synthetic_data['tenure'][i] < 12:
                prob += 0.25
            if synthetic_data['InternetService'][i] == 'Fiber optic':
                prob += 0.15
            prob = min(0.9, max(0.05, prob))
            churn_prob.append(prob)
            
        synthetic_data['Churn'] = [np.random.choice(['Yes', 'No'], p=[p, 1-p]) for p in churn_prob]
        
        return pd.DataFrame(synthetic_data)

df = load_data()

# %% [markdown]
# ## 2. Data Cleaning & Preprocessing
# In this step, we:
# - Drop columns that are unique identifiers (`customerID`).
# - Convert columns with incorrect data types (like `TotalCharges` from string to numeric).
# - Handle missing values that appear as empty spaces.
# - Visualize the target distribution to check for class imbalance.

# %%
# Create a copy for preprocessing
data = df.copy()

# Drop customerID as it's not predictive
data.drop(columns=['customerID'], errors='ignore', inplace=True)

# TotalCharges contains empty string values " " for users with tenure = 0.
# We will convert it to numeric, turning spaces to NaN, and fill NaNs with 0
data['TotalCharges'] = pd.to_numeric(data['TotalCharges'].astype(str).str.strip(), errors='coerce')
data['TotalCharges'].fillna(0, inplace=True)

# Standardize binary columns to 0/1 or Map YES/NO to 1/0
binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
for col in binary_cols:
    if col in data.columns:
        data[col] = data[col].map({'Yes': 1, 'No': 0})

# For gender: Female = 1, Male = 0
if 'gender' in data.columns:
    data['gender'] = data['gender'].map({'Female': 1, 'Male': 0})

# Check target distribution
churn_counts = data['Churn'].value_counts()
print("\nTarget Class Distribution (Churn):")
print(churn_counts)
print(f"Churn rate: {churn_counts[1] / len(data) * 100:.2f}%")

# Plot Class Distribution
plt.figure()
sns.countplot(x='Churn', hue='Churn', data=data, palette='pastel', legend=False)
plt.title('Distribution of Customer Churn')
plt.xlabel('Churn (0 = No, 1 = Yes)')
plt.ylabel('Count')
plt.savefig('churn_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# %% [markdown]
# ## 3. Feature Encoding & Splitting
# - One-hot encode remaining multi-class categorical features.
# - Separate feature matrix $X$ and target vector $y$.
# - Split the data into 80% Training and 20% Testing sets.

# %%
# One-hot encode categorical features (using dtype=int to get 0/1 instead of True/False)
categorical_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 
                    'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 
                    'Contract', 'PaymentMethod']

data = pd.get_dummies(data, columns=categorical_cols, drop_first=True, dtype=int)

# Separate features and target
X = data.drop(columns=['Churn'])
y = data['Churn']

# Train-test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTraining set size: {X_train.shape}")
print(f"Testing set size: {X_test.shape}")

# %% [markdown]
# ## 4. Feature Scaling
# Scale numerical columns (`tenure`, `MonthlyCharges`, `TotalCharges`) to have zero mean and unit variance. This is crucial for models like Logistic Regression.

# %%
scaler = StandardScaler()
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])

# %% [markdown]
# ## 5. Handling Class Imbalance with SMOTE
# Since churners represent a smaller fraction of the dataset, our model could be biased towards predicting "No Churn". We will apply Synthetic Minority Over-sampling Technique (SMOTE) to balance the class representation in the training set.

# %%
print(f"\nBefore SMOTE: Class 1 count = {sum(y_train == 1)}, Class 0 count = {sum(y_train == 0)}")

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print(f"After SMOTE: Class 1 count = {sum(y_train_res == 1)}, Class 0 count = {sum(y_train_res == 0)}")

# %% [markdown]
# ## 6. Model Training & Comparison
# We will train two classifiers:
# 1. **Logistic Regression** (baseline parametric model)
# 2. **Random Forest Classifier** (non-parametric ensemble model)

# %%
# 1. Logistic Regression
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_res, y_train_res)
y_pred_lr = lr_model.predict(X_test)
y_prob_lr = lr_model.predict_proba(X_test)[:, 1]

# 2. Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_res, y_train_res)
y_pred_rf = rf_model.predict(X_test)
y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

# %% [markdown]
# ## 7. Model Evaluation
# We evaluate the performance using Accuracy, Classification Reports (Precision, Recall, F1-Score), Confusion Matrix, and ROC-AUC curve.

# %%
# Print performance metrics
print("\n" + "="*50)
print("LOGISTIC REGRESSION RESULTS:")
print("="*50)
print(classification_report(y_test, y_pred_lr))
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob_lr):.4f}")

print("\n" + "="*50)
print("RANDOM FOREST RESULTS:")
print("="*50)
print(classification_report(y_test, y_pred_rf))
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob_rf):.4f}")

# %% [markdown]
# ## 8. Visualizing Results
# We plot the Confusion Matrices and ROC Curves for both models to make it look professional.

# %%
# Plot Confusion Matrices
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Logistic Regression Confusion Matrix
cm_lr = confusion_matrix(y_test, y_pred_lr)
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', ax=axes[0])
axes[0].set_title('Logistic Regression Confusion Matrix')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')

# Random Forest Confusion Matrix
cm_rf = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', ax=axes[1])
axes[1].set_title('Random Forest Confusion Matrix')
axes[1].set_xlabel('Predicted')
axes[1].set_ylabel('Actual')

plt.tight_layout()
plt.savefig('churn_confusion_matrices.png', dpi=300)
plt.close()

# Plot ROC Curves
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)

plt.figure(figsize=(8, 6))
plt.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC = {roc_auc_score(y_test, y_prob_lr):.3f})', color='blue', lw=2)
plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC = {roc_auc_score(y_test, y_prob_rf):.3f})', color='green', lw=2)
plt.plot([0, 1], [0, 1], 'k--', lw=1.5)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curves')
plt.legend(loc="lower right")
plt.savefig('churn_roc_curves.png', dpi=300, bbox_inches='tight')
plt.close()

print("\nModel evaluation completed. Visualizations saved as 'churn_confusion_matrices.png' and 'churn_roc_curves.png'.")

# %% [markdown]
# ## 9. Feature Importance
# Let's inspect the most important features that contribute to customer churn in our Random Forest model.

# %%
importances = rf_model.feature_importances_
feature_names = X.columns
indices = np.argsort(importances)[::-1]

# Take top 10 features
top_n = 10
plt.figure(figsize=(10, 6))
sns.barplot(x=importances[indices[:top_n]], y=np.array(feature_names)[indices[:top_n]], hue=np.array(feature_names)[indices[:top_n]], palette='viridis', legend=False)
plt.title('Top 10 Most Important Features in Predicting Churn (Random Forest)')
plt.xlabel('Relative Feature Importance')
plt.ylabel('Features')
plt.savefig('churn_feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()

print("Feature importance plot saved as 'churn_feature_importance.png'.")
