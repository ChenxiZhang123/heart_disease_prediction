# Heart Disease Risk Prediction

## Project Overview
This project uses the UCI Heart Disease dataset (Cleveland) to predict the presence of heart disease based on clinical parameters. An end-to-end machine learning pipeline is implemented, including data cleaning, feature engineering, model comparison (Logistic Regression, Random Forest, XGBoost, SVM), hyperparameter tuning, and SHAP-based model interpretability.

## Data Source
[UCI Machine Learning Repository - Heart Disease](https://archive.ics.uci.edu/ml/datasets/Heart+Disease)

## Methods
- Data cleaning: handled missing values (ca and thal columns)
- Feature engineering: created age groups and blood pressure grades, applied one-hot encoding
- Scaling: StandardScaler
- Models: Logistic Regression, Random Forest, XGBoost, SVM
- Hyperparameter tuning: GridSearchCV with 5-fold cross-validation
- Evaluation metrics: Accuracy, Precision, Recall, F1, AUC-ROC
- Interpretability: SHAP values for the best model

## Results
Best model: **Logistic Regression**  
Accuracy: 0.8852  
AUC: 0.9578

Top 5 features from the best model:
1. thal
2. ca
3. cp
4. exang
5. sex

## Clinical Discussion
The identified top features align with established cardiology literature. For example, `thalach` (maximum heart rate) and `oldpeak` (ST depression) are well-known indicators of cardiac risk. The model's interpretability via SHAP provides insights into how each feature contributes to the prediction, which is crucial for clinical adoption.

## Limitations and Future Work
- Small sample size (303 patients) from a single center → need external validation on larger datasets.
- Binary classification only → could extend to multi-class risk stratification.
- Future work: include time-to-event analysis (survival models) for dynamic risk prediction.

## Files
- `heart_disease_prediction.ipynb`: complete analysis and modeling code
- `heart_best_model.pkl`: saved best model
- `heart_scaler.pkl`: saved standard scaler

## How to Run
1. Install required packages: `pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap joblib`
2. Run the Jupyter notebook step by step.

## Author
Chenxi Zhang – Applied Mathematics, Xi'an Jiaotong-Liverpool University
