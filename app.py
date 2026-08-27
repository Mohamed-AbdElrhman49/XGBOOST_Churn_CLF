import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

# ------------------------------------------------------------------
# IMPORTANT: this transformer class must exist in this file (with the
# exact same name) because it was used inside the scikit-learn Pipeline
# that got pickled in the notebook. Unpickling needs to find the class
# definition, otherwise you'll get an AttributeError.
# ------------------------------------------------------------------
from sklearn.base import BaseEstimator, TransformerMixin


class Remove_No_internet_service(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_copy = X.copy()
        for col in X_copy.columns:
            X_copy[col] = X_copy[col].replace({"No internet service": "No"})
        return X_copy


st.set_page_config(page_title="Telecom Churn Predictor", page_icon="📉", layout="centered")

MODELS_DIR = Path(__file__).parent / "models"
THRESHOLD = 0.4  # نفس الـ threshold اللي تم اختياره في النوت بوك


@st.cache_resource
def load_pickle(filename):
    path = MODELS_DIR / filename
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


xgb_model = load_pickle("xgb_model.pkl")
label_encoder = load_pickle("label_encoder.pkl")

st.title("📉 Telecom Customer Churn Predictor")
st.caption("XGBoost — Pipeline (Preprocessor + Model), threshold = 0.4")

if xgb_model is None or label_encoder is None:
    st.error(
        "لم أجد ملفات الموديل داخل مجلد `models/`.\n\n"
        "ضع الملفين التاليين داخل مجلد `models/` بجانب `app.py`:\n"
        "- `xgb_model.pkl`\n"
        "- `label_encoder.pkl`\n\n"
        "الملفين دول بيتحفظوا من نفس النوت بوك اللي رفعتها (خلية "
        "\"Saving the trained model and label encoder\")."
    )
    st.stop()

st.subheader("بيانات العميل")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=16, max_value=80, value=35)
    gender = st.selectbox("Gender", ["Male", "Female"])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure_months = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
    contract_type = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    payment_method = st.selectbox(
        "Payment Method",
        ["Electronic check", "Credit card", "Bank transfer", "Mailed check"],
    )
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    num_support_calls = st.number_input("Number of Support Calls", min_value=0, max_value=20, value=1)

with col2:
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    if phone_service == "No":
        multiple_lines = "No phone service"
        st.selectbox("Multiple Lines", ["No phone service"], disabled=True)
    else:
        multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No"])

    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    no_internet = internet_service == "No"

    def internet_dependent_select(label):
        if no_internet:
            st.selectbox(label, ["No internet service"], disabled=True, key=f"{label}_disabled")
            return "No internet service"
        return st.selectbox(label, ["Yes", "No"], key=label)

    online_security = internet_dependent_select("Online Security")
    tech_support = internet_dependent_select("Tech Support")
    streaming_tv = internet_dependent_select("Streaming TV")
    streaming_movies = internet_dependent_select("Streaming Movies")

    avg_monthly_gb_usage = st.number_input(
        "Avg Monthly GB Usage", min_value=0.0, max_value=1000.0, value=50.0, step=1.0
    )
    monthly_charges = st.number_input(
        "Monthly Charges ($)", min_value=0.0, max_value=1000.0, value=70.0, step=1.0
    )
    estimated_monthly_bill = st.number_input(
        "Estimated Monthly Bill ($)",
        min_value=0.0,
        max_value=1000.0,
        value=75.0,
        step=1.0,
        help="نفس الحقل اللي اتحسب منه Benefits داخل النوت بوك (Estimated - Monthly Charges).",
    )

benefits = estimated_monthly_bill - monthly_charges

input_df = pd.DataFrame(
    [
        {
            "Age": age,
            "Gender": gender,
            "Partner": partner,
            "Dependents": dependents,
            "Tenure_Months": tenure_months,
            "Contract_Type": contract_type,
            "Payment_Method": payment_method,
            "Paperless_Billing": paperless_billing,
            "Phone_Service": phone_service,
            "Multiple_Lines": multiple_lines,
            "Internet_Service": internet_service,
            "Online_Security": online_security,
            "Tech_Support": tech_support,
            "Streaming_TV": streaming_tv,
            "Streaming_Movies": streaming_movies,
            "Avg_Monthly_GB_Usage": avg_monthly_gb_usage,
            "Num_Support_Calls": num_support_calls,
            "Monthly_Charges": monthly_charges,
            "Benefits": benefits,
        }
    ]
)

with st.expander("عرض البيانات المُدخلة (Feature row)"):
    st.dataframe(input_df, use_container_width=True)

st.markdown("---")

if st.button("🔮 Predict Churn", type="primary", use_container_width=True):
    try:
        proba = xgb_model.predict_proba(input_df)[0]
        classes = list(label_encoder.classes_)
        yes_idx = classes.index("Yes") if "Yes" in classes else 1
        churn_prob = float(proba[yes_idx])  # cast from numpy.float32 -> Python float

        pred_label = "Yes" if churn_prob >= THRESHOLD else "No"

        st.subheader("النتيجة")
        c1, c2 = st.columns(2)
        with c1:
            st.metric("احتمالية Churn", f"{churn_prob:.1%}")
        with c2:
            st.metric(f"القرار (threshold = {THRESHOLD})", pred_label)

        if pred_label == "Yes":
            st.error("⚠️ العميل مُعرّض لخطر الـ Churn.")
        else:
            st.success("✅ العميل غير مُعرّض للـ Churn على الأرجح.")

        st.progress(min(max(churn_prob, 0.0), 1.0))

    except Exception as e:
        st.error(f"حصل خطأ أثناء التنبؤ: {e}")

st.markdown("---")
st.caption(
    "الموديل محفوظ كـ scikit-learn Pipeline يحتوي بالفعل على كل خطوات الـ "
    "preprocessing (Imputation, Encoding, Scaling)، لذلك يكفي تمرير البيانات "
    "الخام كما هي."
)