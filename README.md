# 📊 Customer Churn Prediction using Machine Learning

A Machine Learning project that predicts whether a customer is likely to **leave (churn)** or **stay** with a company based on customer demographics, subscription details, and service usage.

This project performs complete data preprocessing, exploratory data analysis, feature engineering, class imbalance handling using **SMOTE**, and compares the performance of **Logistic Regression** and **Random Forest Classifier**.

---

## 🚀 Project Overview

Customer churn prediction is one of the most important applications of Machine Learning in business analytics. By identifying customers who are likely to leave, companies can take preventive actions to improve customer retention.

This project demonstrates an end-to-end Machine Learning workflow including:

- Data Loading
- Data Cleaning
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Data Preprocessing
- Handling Imbalanced Dataset (SMOTE)
- Model Training
- Model Evaluation
- Feature Importance Analysis
- Visualization

---

## 📁 Dataset

**IBM Telco Customer Churn Dataset**

If the dataset cannot be downloaded due to internet connectivity issues, the project automatically generates a **synthetic dataset** with similar characteristics so that the code executes successfully.

Dataset Source:

https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn (SMOTE)

---

## 📚 Machine Learning Workflow

### 1. Data Loading
- Load IBM Telco Customer Churn Dataset
- Automatic synthetic dataset generation if download fails

### 2. Data Cleaning
- Remove Customer ID
- Handle missing values
- Convert data types
- Encode binary variables

### 3. Feature Engineering
- One-Hot Encoding
- Feature Selection
- Train-Test Split

### 4. Feature Scaling
- StandardScaler

### 5. Handle Class Imbalance
- SMOTE (Synthetic Minority Over-sampling Technique)

### 6. Model Training

Two Machine Learning models are trained:

- Logistic Regression
- Random Forest Classifier

### 7. Model Evaluation

Evaluation Metrics:

- Classification Report
- Confusion Matrix
- ROC Curve
- ROC-AUC Score
- Precision
- Recall
- F1-Score

### 8. Feature Importance

Top important features are extracted using the Random Forest model.

---

## 📊 Visualizations

The project generates the following visualizations:

- Customer Churn Distribution
- Confusion Matrix
- ROC Curve
- Feature Importance Graph

Generated Images:

```
churn_distribution.png
churn_confusion_matrices.png
churn_roc_curves.png
churn_feature_importance.png
```

---

## 📂 Project Structure

```
Customer-Churn-Prediction/
│
├── customer_churn_prediction.py
├── churn_distribution.png
├── churn_confusion_matrices.png
├── churn_roc_curves.png
├── churn_feature_importance.png
├── README.md
└── requirements.txt
```

---

## ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/customer-churn-prediction.git
```

Move into the project directory

```bash
cd customer-churn-prediction
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the project

```bash
python customer_churn_prediction.py
```

---

## 📦 Required Libraries

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn
```

Or install manually

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
```

---

## 📈 Models Used

### Logistic Regression
- Linear Classification Model
- Fast and Interpretable
- Good baseline performance

### Random Forest Classifier
- Ensemble Learning
- Handles nonlinear relationships
- Provides Feature Importance
- Higher predictive performance

---

## 🎯 Features

- End-to-End Machine Learning Pipeline
- Automatic Dataset Backup Generation
- Professional Data Visualization
- Class Imbalance Handling using SMOTE
- Model Comparison
- ROC-AUC Evaluation
- Feature Importance Visualization
- Clean and Well-Documented Code

---

## 📸 Sample Output

- Customer Churn Distribution
- ROC Curve Comparison
- Confusion Matrix
- Feature Importance Chart
- Classification Report
- ROC-AUC Score

---

## 🔮 Future Improvements

- Hyperparameter Tuning
- XGBoost Classifier
- LightGBM
- CatBoost
- Streamlit Web Application
- Flask API Deployment
- Docker Deployment
- Model Explainability using SHAP

---

## 👨‍💻 Author

**Dhruv Prajapati**

GitHub: https://github.com/Dhruv-Prajapati1708

LinkedIn: https://www.linkedin.com/in/dhruv-prajapati-73939b272/

---

## ⭐ If you found this project useful

Give this repository a ⭐ on GitHub to support the project.
