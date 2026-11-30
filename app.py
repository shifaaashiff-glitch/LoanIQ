import streamlit as st
import pandas as pd
import plotly.express as px
import streamlit as st
import pandas as pd
import plotly.express as px
import shap

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    balanced_accuracy_score
)

from final_pipeline import (
    load_dataset,
    build_random_forest,
    build_xgboost
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="LoanIQ | Loan Intelligence",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# PREMIUM DASHBOARD CSS
# ==========================================

st.markdown(
    """
    <style>

    /* MAIN BACKGROUND */

    .stApp {
        background: linear-gradient(
            135deg,
            #0B1020,
            #11182B,
            #1A1533
        );
        color: #F8FAFC;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    /* SIDEBAR */

    [data-testid="stSidebar"] {
        background-color: #090E1B;
        border-right: 1px solid #29334D;
    }

    [data-testid="stSidebar"] * {
        color: #E2E8F0;
    }

    /* HERO SECTION */

    .hero {
        padding: 35px;
        border-radius: 22px;
        background: linear-gradient(
            120deg,
            #202B4A,
            #34245F,
            #492766
        );
        border: 1px solid #50437C;
        margin-bottom: 25px;
    }

    .hero-label {
        color: #C4B5FD;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 3px;
    }

    .hero h1 {
        color: #FFFFFF;
        font-size: 36px;
        font-weight: 800;
        margin: 12px 0;
    }

    .hero p {
        color: #D1D5DB;
        font-size: 15px;
        line-height: 1.8;
    }

    /* METRIC CARDS */

    .metric-card {
        background: linear-gradient(
            145deg,
            #19243D,
            #151D32
        );
        border: 1px solid #354365;
        border-radius: 17px;
        padding: 24px;
        min-height: 120px;
        margin-bottom: 12px;
        box-shadow: 0 5px 18px rgba(0, 0, 0, 0.15);
    }

    .metric-label {
        color: #A5B4CC;
        font-size: 12px;
        margin-bottom: 12px;
        letter-spacing: 1px;
        font-weight: 600;
    }

    .metric-value {
        color: #C4B5FD;
        font-size: 28px;
        font-weight: 800;
    }

    /* INFORMATION CARDS */

    .info-card {
        background: #151D32;
        border: 1px solid #293550;
        border-radius: 16px;
        padding: 22px;
        margin-bottom: 15px;
    }

    .info-card h3 {
        color: #C4B5FD;
        font-size: 18px;
    }

    .info-card p {
        color: #CBD5E1;
        line-height: 1.7;
        font-size: 14px;
    }

    /* FORM CONTAINER */

    div[data-testid="stForm"] {
        background: linear-gradient(
            145deg,
            #151F36,
            #111A2E
        );
        border: 1px solid #354365;
        border-radius: 22px;
        padding: 28px;
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.2);
    }

    /* FORM SECTION HEADINGS */

    .form-section {
        background: linear-gradient(
            90deg,
            rgba(124, 58, 237, 0.16),
            rgba(99, 102, 241, 0.05)
        );
        border-left: 4px solid #8B5CF6;
        border-radius: 10px;
        padding: 15px 18px;
        margin: 18px 0 20px 0;
    }

    .form-section h3 {
        color: #DDD6FE;
        font-size: 17px;
        margin: 0;
        font-weight: 700;
    }

    .form-section p {
        color: #9CA3AF;
        font-size: 12px;
        margin: 5px 0 0 0;
    }

    /* INPUT LABELS */

    .stTextInput label,
    .stNumberInput label,
    .stSelectbox label {
        color: #CBD5E1 !important;
        font-size: 13px !important;
        font-weight: 600 !important;
    }

    /* TEXT AND NUMBER INPUTS */

    div[data-baseweb="input"] {
        background-color: #202B43 !important;
        border: 1px solid #425273 !important;
        border-radius: 10px !important;
    }

    div[data-baseweb="input"]:focus-within {
        border: 1px solid #A78BFA !important;
        box-shadow: 0 0 0 2px rgba(167, 139, 250, 0.15);
    }

    div[data-baseweb="input"] input {
        color: #F8FAFC !important;
        background: transparent !important;
    }

    /* DROPDOWN BOXES */

    div[data-baseweb="select"] > div {
        background-color: #202B43 !important;
        border: 1px solid #425273 !important;
        border-radius: 10px !important;
        color: #F8FAFC !important;
    }

    div[data-baseweb="select"] span {
        color: #F8FAFC !important;
    }

    div[data-baseweb="select"]:focus-within > div {
        border-color: #A78BFA !important;
    }

    /* DROPDOWN MENU */

    ul[data-testid="stVirtualDropdown"] {
        background-color: #151D32 !important;
    }

    /* BUTTONS */

    .stButton > button,
    .stFormSubmitButton > button {
        background: linear-gradient(
            90deg,
            #7C3AED,
            #6366F1
        );
        color: white !important;
        border: none;
        border-radius: 12px;
        padding: 13px 22px;
        font-weight: 700;
        min-height: 48px;
        transition: all 0.2s ease;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background: linear-gradient(
            90deg,
            #6D28D9,
            #4F46E5
        );
        box-shadow: 0 5px 18px rgba(124, 58, 237, 0.35);
        transform: translateY(-2px);
    }

    /* GENERAL HEADINGS */

    h1, h2, h3 {
        color: #F8FAFC;
    }

    /* DATAFRAME */

    [data-testid="stDataFrame"] {
        border: 1px solid #354365;
        border-radius: 12px;
        overflow: hidden;
    }

    /* RESULT CARDS */

    .result-card {
        background: linear-gradient(
            145deg,
            #19243D,
            #151D32
        );
        border: 1px solid #465477;
        border-radius: 18px;
        padding: 25px;
        text-align: center;
        margin-top: 15px;
    }

    .result-label {
        color: #A5B4CC;
        font-size: 12px;
        letter-spacing: 1px;
        font-weight: 700;
    }

    .result-value {
        color: #C4B5FD;
        font-size: 32px;
        font-weight: 800;
        margin-top: 12px;
    }

    /* DIVIDERS */

    hr {
        border-color: #293550 !important;
    }

    /* FOOTER */

    footer {
        visibility: hidden;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================
# FILE PATHS
# ==========================================

DATA_PATH = "dataset/train_u6lujuX_CVtuZ9i.csv"

IMPORTANCE_PATH = "permutation_importance_results.csv"

CV_PATH = "cross_validation_results.csv"


# ==========================================
# LOAD DATASET
# ==========================================

@st.cache_data
def load_data():

    df = pd.read_csv(DATA_PATH)

    df = df.drop(
        columns=["Loan_ID"],
        errors="ignore"
    )

    df = df.dropna(
        subset=["Loan_Status"]
    )

    return df


# ==========================================
# TRAIN FINAL MACHINE LEARNING MODELS
# ==========================================

def explain_loan_prediction(model, applicant, prediction):

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    transformed_applicant = preprocessor.transform(applicant)

    if hasattr(transformed_applicant, "toarray"):
        transformed_applicant = transformed_applicant.toarray()

    explainer = shap.TreeExplainer(classifier)

    shap_values = explainer.shap_values(
        transformed_applicant
    )

    if isinstance(shap_values, list):

        approval_values = shap_values[1][0]

    elif getattr(shap_values, "ndim", 0) == 3:

        approval_values = shap_values[0, :, 1]

    else:

        approval_values = shap_values[0]

    feature_names = preprocessor.get_feature_names_out()

    explanation_df = pd.DataFrame({
        "Feature": feature_names,
        "Approval Contribution": approval_values
    })

    explanation_df["Feature"] = (
        explanation_df["Feature"]
        .str.replace(
            "numerical__",
            "",
            regex=False
        )
        .str.replace(
            "categorical__",
            "",
            regex=False
        )
        .str.replace(
            "_",
            " ",
            regex=False
        )
    )

    explanation_df["Effect"] = explanation_df[
        "Approval Contribution"
    ].apply(
        lambda value:
        "Supports Approval"
        if value > 0
        else "Supports Rejection"
    )

    if prediction == 1:

        explanation_df["Prediction Contribution"] = (
            explanation_df["Approval Contribution"]
        )

        explanation_df["Direction"] = (
            explanation_df["Prediction Contribution"]
            .apply(
                lambda value:
                "Supports Approval"
                if value > 0
                else "Works Against Approval"
            )
        )

    else:

        explanation_df["Prediction Contribution"] = (
            -explanation_df["Approval Contribution"]
        )

        explanation_df["Direction"] = (
            explanation_df["Prediction Contribution"]
            .apply(
                lambda value:
                "Supports Rejection"
                if value > 0
                else "Works Against Rejection"
            )
        )

    explanation_df["Absolute Contribution"] = (
        explanation_df["Prediction Contribution"]
        .abs()
    )

    explanation_df = explanation_df.sort_values(
        "Absolute Contribution",
        ascending=False
    ).reset_index(drop=True)

    return explanation_df
@st.cache_resource
def train_models():

    X, y = load_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    rf_model = build_random_forest()

    xgb_model = build_xgboost()

    rf_model.fit(X_train, y_train)

    xgb_model.fit(X_train, y_train)

    models = {
        "Random Forest": rf_model,
        "XGBoost": xgb_model
    }

    results = {}

    for model_name, model in models.items():

        predictions = model.predict(X_test)

        probabilities = model.predict_proba(X_test)[:, 1]

        results[model_name] = {

            "Accuracy": accuracy_score(
                y_test,
                predictions
            ),

            "Precision": precision_score(
                y_test,
                predictions,
                zero_division=0
            ),

            "Approved Recall": recall_score(
                y_test,
                predictions,
                pos_label=1,
                zero_division=0
            ),

            "Rejected Recall": recall_score(
                y_test,
                predictions,
                pos_label=0,
                zero_division=0
            ),

            "F1 Score": f1_score(
                y_test,
                predictions,
                zero_division=0
            ),

            "Balanced Accuracy": balanced_accuracy_score(
                y_test,
                predictions
            ),

            "ROC-AUC": roc_auc_score(
                y_test,
                probabilities
            ),

            "Confusion Matrix": confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1]
            )
        }

    return (
        rf_model,
        xgb_model,
        results,
        X_test,
        y_test
    )


# ==========================================
# HTML COMPONENTS
# ==========================================

def metric_card(label, value):

    st.html(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """
    )


def hero(label, title, description):

    st.html(
        f"""
        <div class="hero">
            <div class="hero-label">{label}</div>
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """
    )


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.html(
        """
        <div style="padding: 20px 0;">

            <div style="
                color: #A78BFA;
                font-size: 12px;
                letter-spacing: 3px;
                font-weight: 800;
            ">
                LoanIQ
            </div>

            <div style="
                font-size: 23px;
                font-weight: 800;
                margin-top: 10px;
                color: #F8FAFC;
            ">
                Loan Intelligence
            </div>

            <div style="
                color: #9CA3AF;
                font-size: 11px;
                margin-top: 8px;
            ">
                MACHINE LEARNING DASHBOARD
            </div>

        </div>
        """
    )

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Loan Prediction",
            "Model Comparison",
            "Feature Importance"
        ]
    )

    st.markdown("---")

    st.caption("Loan Approval ML Project")


# ==========================================
# LOAD MODELS
# ==========================================

try:

    (
        rf_model,
        xgb_model,
        model_results,
        X_test,
        y_test
    ) = train_models()

    data = load_data()

except Exception as error:

    st.error(
        f"Unable to load the dashboard: {error}"
    )

    st.info(
        "Check the dataset path, final_pipeline.py "
        "and required Python packages."
    )

    st.stop()


# ==========================================
# OVERVIEW PAGE
# ==========================================

if page == "Overview":

    hero(
        "INTELLIGENT CREDIT ANALYTICS",
        "Loan Approval Intelligence",
        "Explore machine learning predictions, compare "
        "classification models, and examine features "
        "associated with loan approval."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        metric_card(
            "DATASET RECORDS",
            f"{len(data):,}"
        )

    with col2:

        metric_card(
            "INPUT FEATURES",
            str(len(X_test.columns))
        )

    with col3:

        metric_card(
            "MODELS EVALUATED",
            "02"
        )

    st.markdown("## Project Modules")

    col1, col2 = st.columns(2)

    with col1:

        st.html(
            """
            <div class="info-card">
                <h3>01 · Loan Prediction</h3>
                <p>
                    Enter applicant details and generate
                    a model-based loan prediction.
                </p>
            </div>

            <div class="info-card">
                <h3>02 · Model Comparison</h3>
                <p>
                    Compare Random Forest and XGBoost
                    using seven evaluation metrics.
                </p>
            </div>
            """
        )

    with col2:

        st.html(
            """
            <div class="info-card">
                <h3>03 · Cross Validation</h3>
                <p>
                    Examine five-fold stratified
                    cross-validation results.
                </p>
            </div>

            <div class="info-card">
                <h3>04 · Feature Importance</h3>
                <p>
                    Explore permutation feature importance
                    for both finalized models.
                </p>
            </div>
            """
        )

    st.markdown("## Dataset Preview")

    st.dataframe(
        data,
        use_container_width=True,
        hide_index=True,
        height=400
    )

    st.warning(
        "Educational prototype only. Do not use these "
        "predictions to make actual lending decisions."
    )


# ==========================================
# LOAN PREDICTION PAGE
# ==========================================

elif page == "Loan Prediction":

    hero(
        "PREDICTIVE ANALYTICS",
        "Loan Application",
        "Complete the applicant profile below to generate "
        "a machine learning prediction."
    )

    st.markdown(
        """
        <div class="form-section">
            <h3>✦ Applicant Information</h3>
            <p>Personal and demographic details</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    with st.form("loan_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

            married = st.selectbox(
                "Marital Status",
                ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Number of Dependents",
                ["0", "1", "2", "3+"]
            )

        with col2:

            education = st.selectbox(
                "Education",
                ["Graduate", "Not Graduate"]
            )

            self_employed = st.selectbox(
                "Self Employed",
                ["No", "Yes"]
            )

            property_area = st.selectbox(
                "Property Area",
                ["Urban", "Semiurban", "Rural"]
            )

        st.markdown(
            """
            <div class="form-section">
                <h3>✦ Financial Information</h3>
                <p>Applicant and co-applicant income details</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        col3, col4 = st.columns(2)

        with col3:

            applicant_income = st.number_input(
                "Applicant Income",
                min_value=0,
                value=5000,
                step=500
            )

        with col4:

            coapplicant_income = st.number_input(
                "Co-applicant Income",
                min_value=0,
                value=0,
                step=500
            )

        st.markdown(
            """
            <div class="form-section">
                <h3>✦ Loan Information</h3>
                <p>Requested loan and credit history details</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        col5, col6 = st.columns(2)

        with col5:

            loan_amount = st.number_input(
                "Loan Amount (dataset units)",
                min_value=0.0,
                value=120.0,
                step=10.0
            )

            loan_term = st.number_input(
                "Loan Term (months)",
                min_value=1,
                value=360,
                step=12
            )

        with col6:

            credit_history = st.selectbox(
                "Credit History",
                [1.0, 0.0],
                format_func=lambda x: (
                    "Good Credit History (1)"
                    if x == 1.0
                    else "No Credit History (0)"
                )
            )

            selected_model = st.selectbox(
                "Prediction Model",
                [
                    "Random Forest",
                    "XGBoost"
                ]
            )

        st.markdown("<br>", unsafe_allow_html=True)

        submitted = st.form_submit_button(
            "✦  Generate Loan Prediction",
            use_container_width=True
        )

    if submitted:

        applicant = pd.DataFrame(
            [{
                "Gender": gender,
                "Married": married,
                "Dependents": dependents,
                "Education": education,
                "Self_Employed": self_employed,
                "ApplicantIncome": applicant_income,
                "CoapplicantIncome": coapplicant_income,
                "LoanAmount": loan_amount,
                "Loan_Amount_Term": loan_term,
                "Credit_History": credit_history,
                "Property_Area": property_area
            }]
        )

        model_lookup = {
            "Random Forest": rf_model,
            "XGBoost": xgb_model
        }

        prediction_model = model_lookup[selected_model]

        prediction = int(
            prediction_model.predict(applicant)[0]
        )

        probabilities = (
            prediction_model.predict_proba(applicant)[0]
        )

        st.markdown("## Prediction Result")

        if prediction == 1:

            st.success(
                "Predicted Status: APPROVED"
            )

        else:

            st.error(
                "Predicted Status: REJECTED"
            )

        col1, col2 = st.columns(2)

        with col1:

            metric_card(
                "ESTIMATED APPROVAL PROBABILITY",
                f"{probabilities[1] * 100:.2f}%"
            )

        with col2:

            metric_card(
                "ESTIMATED REJECTION PROBABILITY",
                f"{probabilities[0] * 100:.2f}%"
            )

        st.caption(
            "These probabilities are model estimates, not "
            "guarantees of actual loan approval."
        )
        st.markdown("---")

        st.markdown(
            "## 🔍 Explainable AI (SHAP)"
        )

        if prediction == 1:

            st.markdown(
                "### 🟢 Why was this loan approved?"
            )

            st.write(
                "The following factors contributed most "
                "to the model's approval prediction."
            )

        else:

            st.markdown(
                "### 🔴 Why was this loan rejected?"
            )

            st.write(
                "The following factors contributed most "
                "to the model's rejection prediction."
            )

        try:

            explanation_df = explain_loan_prediction(
                prediction_model,
                applicant,
                prediction
            )

            # ------------------------------------------
            # TOP REASONS FOR THE ACTUAL PREDICTION
            # ------------------------------------------

            top_reasons = explanation_df.head(5).copy()

            st.markdown(
                "### Main Factors Behind This Prediction"
            )

            for index, row in top_reasons.iterrows():

                feature = row["Feature"]

                contribution = row[
                    "Prediction Contribution"
                ]

                direction = row["Direction"]

                if contribution > 0:

                    if prediction == 1:

                        st.success(
                            f"**{feature}** → "
                            f"Supports Approval "
                            f"({contribution:+.4f})"
                        )

                    else:

                        st.error(
                            f"**{feature}** → "
                            f"Supports Rejection "
                            f"({contribution:+.4f})"
                        )

                else:

                    if prediction == 1:

                        st.error(
                            f"**{feature}** → "
                            f"Works Against Approval "
                            f"({contribution:+.4f})"
                        )

                    else:

                        st.success(
                            f"**{feature}** → "
                            f"Works Against Rejection "
                            f"({contribution:+.4f})"
                        )

            # ------------------------------------------
            # SHAP BAR CHART
            # ------------------------------------------

            chart_data = explanation_df.head(10).copy()

            chart_data["Effect"] = chart_data[
                "Prediction Contribution"
            ].apply(
                lambda value:
                "Supports Prediction"
                if value > 0
                else "Works Against Prediction"
            )

            fig = px.bar(
                chart_data,
                x="Prediction Contribution",
                y="Feature",
                color="Effect",
                orientation="h",
                title=(
                    "Why the Model Made This Prediction"
                ),
                color_discrete_map={
                    "Supports Prediction": "#ef4444"
                    if prediction == 0
                    else "#22c55e",
                    "Works Against Prediction": "#22c55e"
                    if prediction == 0
                    else "#ef4444"
                }
            )

            fig.update_layout(
                yaxis={
                    "categoryorder":
                    "total ascending"
                },
                template="plotly_dark",
                height=500,
                xaxis_title=(
                    "SHAP Contribution to "
                    "Predicted Class"
                ),
                yaxis_title="Applicant Feature",
                showlegend=True
            )

            fig.add_vline(
                x=0,
                line_width=1,
                line_dash="dash"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # ------------------------------------------
            # DETAILED TABLE
            # ------------------------------------------

            st.markdown(
                "### Detailed XAI Analysis"
            )

            detailed_data = explanation_df.head(10).copy()

            detailed_data[
                "Contribution"
            ] = detailed_data[
                "Prediction Contribution"
            ].round(4)

            detailed_data = detailed_data[
                [
                    "Feature",
                    "Contribution",
                    "Direction"
                ]
            ]

            st.dataframe(
                detailed_data,
                use_container_width=True,
                hide_index=True
            )

            # ------------------------------------------
            # INTERPRETATION
            # ------------------------------------------

            if prediction == 0:

                st.info(
                    "The red factors are features that "
                    "pushed the model toward rejection. "
                    "Green factors worked against rejection "
                    "and therefore pushed the prediction "
                    "toward approval."
                )

            else:

                st.info(
                    "The green factors are features that "
                    "pushed the model toward approval. "
                    "Red factors worked against approval "
                    "and therefore pushed the prediction "
                    "toward rejection."
                )

            st.caption(
                "SHAP explains how the machine-learning "
                "model used the applicant's features. "
                "It does not represent a bank's actual "
                "decision process and does not prove "
                "causation."
            )

        except Exception as e:

            st.warning(
                "SHAP explanation could not be generated."
            )

            st.caption(
                f"Technical details: {e}"
            )


# ==========================================
# MODEL COMPARISON PAGE
# ==========================================

elif page == "Model Comparison":

    hero(
        "MODEL EVALUATION",
        "Performance Comparison",
        "Compare Random Forest and XGBoost using "
        "seven classification evaluation metrics."
    )

    comparison_data = []

    for model_name, metrics in model_results.items():

        comparison_data.append({
            "Model": model_name,
            "Accuracy": metrics["Accuracy"],
            "Precision": metrics["Precision"],
            "Approved Recall": metrics["Approved Recall"],
            "Rejected Recall": metrics["Rejected Recall"],
            "F1 Score": metrics["F1 Score"],
            "Balanced Accuracy": metrics["Balanced Accuracy"],
            "ROC-AUC": metrics["ROC-AUC"]
        })

    comparison = pd.DataFrame(comparison_data)

    metric_columns = [
        "Accuracy",
        "Precision",
        "Approved Recall",
        "Rejected Recall",
        "F1 Score",
        "Balanced Accuracy",
        "ROC-AUC"
    ]

    st.subheader("Model Performance Metrics")

    display_comparison = comparison.copy()

    for column in metric_columns:

        display_comparison[column] = (
            display_comparison[column] * 100
        ).round(2).astype(str) + "%"

    st.dataframe(
        display_comparison,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Compare Evaluation Metrics")

    selected_metrics = st.multiselect(
        "Select metrics to compare",
        metric_columns,
        default=metric_columns
    )

    if selected_metrics:

        chart_data = comparison.melt(
            id_vars="Model",
            value_vars=selected_metrics,
            var_name="Metric",
            value_name="Score"
        )

        chart_data["Score (%)"] = (
            chart_data["Score"] * 100
        )

        fig = px.bar(
            chart_data,
            x="Model",
            y="Score (%)",
            color="Metric",
            barmode="group",
            text="Score (%)",
            template="plotly_dark",
            title="Model Performance Comparison"
        )

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis_range=[0, 105],
            yaxis_title="Score (%)",
            xaxis_title="Model"
        )

        fig.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info(
            "Select at least one metric to display the chart."
        )

    st.markdown("### Five-Fold Cross-Validation")

    try:

        cv_data = pd.read_csv(CV_PATH)

        st.dataframe(
            cv_data,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Cross-validation was performed on the training "
            "portion only. Values show mean scores across "
            "five folds; accuracy also includes standard deviation."
        )

    except FileNotFoundError:

        st.warning(
            "Cross-validation results file was not found."
        )

    st.markdown("### Confusion Matrix")

    selected_confusion_model = st.selectbox(
        "Choose a model",
        list(model_results.keys()),
        key="confusion_matrix_model"
    )

    cm = model_results[
        selected_confusion_model
    ]["Confusion Matrix"]

    confusion_df = pd.DataFrame(
        cm,
        index=[
            "Actual Rejected",
            "Actual Approved"
        ],
        columns=[
            "Predicted Rejected",
            "Predicted Approved"
        ]
    )

    fig_cm = px.imshow(
        confusion_df,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="Purples",
        labels={
            "x": "Predicted Class",
            "y": "Actual Class",
            "color": "Applications"
        },
        title=f"Confusion Matrix — {selected_confusion_model}"
    )

    fig_cm.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        template="plotly_dark"
    )

    st.plotly_chart(
        fig_cm,
        use_container_width=True
    )

    st.markdown("### Understanding the Metrics")

    st.markdown(
        """
        - **Accuracy:** Percentage of all predictions that are correct.
        - **Precision:** Of the applications predicted as approved,
          the percentage that were actually approved.
        - **Approved Recall:** Percentage of actual approved
          applications correctly identified.
        - **Rejected Recall:** Percentage of actual rejected
          applications correctly identified.
        - **F1 Score:** Harmonic mean of precision and recall
          for the approved class.
        - **Balanced Accuracy:** Average recall across both classes.
        - **ROC-AUC:** Measures how well the model distinguishes
          approved applications from rejected applications.
        """
    )

    st.warning(
        "Neither model should be declared universally superior "
        "based on one metric. These are holdout results from "
        "one 80:20 split, not proof of real-world reliability."
    )


# ==========================================
# FEATURE IMPORTANCE PAGE
# ==========================================

elif page == "Feature Importance":

    hero(
        "MODEL INTERPRETATION",
        "Feature Importance",
        "Explore permutation feature importance for "
        "Random Forest and XGBoost."
    )

    try:

        importance = pd.read_csv(
            IMPORTANCE_PATH
        )

        required_columns = {
            "Model",
            "Feature",
            "Mean Importance",
            "Std Importance"
        }

        if required_columns.issubset(importance.columns):

            selected_importance_model = st.selectbox(
                "Select Model",
                [
                    "Random Forest",
                    "XGBoost"
                ]
            )

            model_importance = importance[
                importance["Model"] == selected_importance_model
            ].copy()

            model_importance["Mean Importance"] = pd.to_numeric(
                model_importance["Mean Importance"],
                errors="coerce"
            )

            model_importance["Std Importance"] = pd.to_numeric(
                model_importance["Std Importance"],
                errors="coerce"
            )

            model_importance = model_importance.dropna(
                subset=["Mean Importance", "Std Importance"]
            )

            if model_importance.empty:

                st.warning(
                    "No feature importance results were found."
                )

            else:

                model_importance = model_importance.sort_values(
                    "Mean Importance",
                    ascending=True
                )

                st.subheader(
                    f"{selected_importance_model} Feature Importance"
                )

                fig = px.bar(
                    model_importance,
                    x="Mean Importance",
                    y="Feature",
                    orientation="h",
                    error_x="Std Importance",
                    color="Mean Importance",
                    color_continuous_scale=[
                        "#312E81",
                        "#7C3AED",
                        "#22D3EE"
                    ],
                    template="plotly_dark",
                    title="Permutation Feature Importance"
                )

                fig.add_vline(
                    x=0,
                    line_dash="dash",
                    line_color="white"
                )

                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    xaxis_title="Mean Decrease in Balanced Accuracy",
                    yaxis_title="Feature",
                    coloraxis_showscale=False
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.subheader(
                    "Feature Importance Results"
                )

                display_importance = model_importance[
                    [
                        "Feature",
                        "Mean Importance",
                        "Std Importance"
                    ]
                ].sort_values(
                    "Mean Importance",
                    ascending=False
                )

                st.dataframe(
                    display_importance.style.format({
                        "Mean Importance": "{:.6f}",
                        "Std Importance": "{:.6f}"
                    }),
                    use_container_width=True,
                    hide_index=True
                )

                st.markdown(
                    "### Understanding Permutation Importance"
                )

                st.markdown(
                    """
                    - **Mean Importance:** Average change in
                      balanced accuracy when a feature is shuffled.
                    - **Standard Deviation:** Variation in importance
                      across repeated shuffling experiments.
                    - **Positive Importance:** Shuffling the feature
                      reduced model performance.
                    - **Negative Importance:** Shuffling the feature
                      slightly improved performance on this test sample.
                    - **Near-Zero Importance:** Shuffling the feature
                      had little measurable effect.
                    """
                )

                st.info(
                    "Credit_History is the dominant feature in both "
                    "finalized models. Permutation importance measures "
                    "model reliance, not causation. Low gender importance "
                    "does not establish that a model is fair."
                )

        else:

            st.error(
                "The permutation importance CSV does not contain "
                "the expected columns: Model, Feature, "
                "Mean Importance and Std Importance."
            )

    except FileNotFoundError:

        st.warning(
            f"{IMPORTANCE_PATH} was not found. "
            "Run final_pipeline.py first."
        )


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.html(
    """
    <div style="
        text-align: center;
        color: #9CA3AF;
        padding: 15px;
        font-size: 12px;
    ">
        LOANIQ · LOAN APPROVAL ML PROJECT
        <br>
        Educational prototype · Not for actual lending decisions
    </div>
    """
)