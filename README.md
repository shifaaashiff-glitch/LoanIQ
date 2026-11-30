# LoanIQ – Machine Learning-Based Loan Approval Prediction

LoanIQ is a machine learning-based loan approval prediction system that analyzes applicant information and predicts whether a loan application is likely to be approved or rejected.

The project uses Random Forest and XGBoost classification algorithms and provides an interactive dashboard built with Streamlit.

## Project Objectives

- Predict loan approval outcomes using machine learning.
- Compare the performance of different classification models.
- Identify important factors influencing loan approval predictions.
- Explore gender-based differences in model predictions.
- Provide an interactive dashboard for loan prediction and model analysis.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Imbalanced-learn
- Streamlit
- Plotly
- SHAP
- Matplotlib

## Dataset

The project uses a loan prediction dataset containing 614 records and 13 columns.

The dataset includes applicant information such as:

- Gender
- Marital status
- Dependents
- Education
- Self-employment status
- Applicant income
- Co-applicant income
- Loan amount
- Loan term
- Credit history
- Property area
- Loan approval status

## Machine Learning Models

The project experiments with:

1. Random Forest Classifier
2. XGBoost Classifier
3. Soft Voting Ensemble

The final evaluation focuses on Random Forest and XGBoost.

## Model Performance

Test-set results:

| Metric | Random Forest | XGBoost |
|---|---:|---:|
| Accuracy | 80.49% | 83.74% |
| Approved Recall | 87.06% | 94.12% |
| Rejected Recall | 65.79% | 60.53% |
| F1-Score | 86.05% | 88.89% |
| ROC-AUC | 0.7782 | 0.7712 |

These results are from the project's current test split and should not be interpreted as a guarantee of real-world loan approval performance.

## Key Features

- Interactive loan approval prediction dashboard.
- Applicant information input form.
- Random Forest and XGBoost model selection.
- Model performance comparison.
- Feature importance analysis.
- Gender-based model evaluation.
- Explainability-related analysis.

## Project Structure

```text
LoanIQ/
│
├── app.py
├── final_pipeline.py
├── train_model.py
├── baseline_model.py
├── augmentation_model.py
├── controlled_comparison.py
├── feature_importance.py
├── feature_weighting.py
├── weighted_ensemble.py
│
├── dataset/
│   └── train_u6lujuX_CVtuZ9i.csv
│
├── final_model_results.csv
├── cross_validation_results.csv
├── gender_fairness_results.csv
├── permutation_importance_results.csv
├── feature_importance.png
├── feature_importance_comparison.png
├── model_performance_comparison.png
│
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/shifaaashiff-glitch/LoanIQ.git
cd LoanIQ
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost streamlit plotly shap matplotlib
```

### 5. Run the application

```bash
streamlit run app.py
```

## Disclaimer

LoanIQ is an academic machine learning project developed for educational and research purposes. Its predictions should not be used as the sole basis for actual financial or lending decisions.

## Author

**Shifa KN**

B.Tech – Computer Science and Engineering (Artificial Intelligence and Machine Learning)
