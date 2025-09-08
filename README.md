# ML Medical Classification

Performed EDA, feature encoding, and applied SMOTE to handle class imbalance.  
Built ML classification models with AdaBoost and XGBoost to predict patient outcomes.  

## Steps
- Data Cleaning & EDA  
- Feature Encoding (categorical → numerical)  
- Imbalanced Data Handling using SMOTE  
- Model Training (AdaBoost, XGBoost)  
- Model Evaluation (Classification Report, Accuracy, Recall)  

## Tech Stack
Python, Pandas, Scikit-learn, XGBoost, Imbalanced-learn  

## Results
- Improved performance on imbalanced dataset after applying SMOTE.  
- Achieved better classification metrics using XGBoost compared to AdaBoost.  
## Data
linkedin.csv: Contains medical features such as age, sex, disease group (dzgroup), lab measurements (e.g., crea, sod, ph), and other patient attributes (49 columns total).

target.csv: Contains the target variable (hospdead, 0 or 1) indicating whether the patient died in the hospital.

The dataset has 9105 entries. Preprocessing includes handling NaN values, encoding categorical features, and applying StandardScaler and PCA.

## Models

The project evaluates and tunes two classification models:

AdaBoostClassifier: Tuned with GridSearchCV (best: learning_rate=1, n_estimators=70). Achieves ~0.86 accuracy on training and ~0.83 on test data.

XGBoostClassifier: Achieves ~1.00 accuracy on training (overfitting potential) and ~0.85 on test data.

Performance is measured using classification reports for precision, recall, F1-score, and accuracy.
