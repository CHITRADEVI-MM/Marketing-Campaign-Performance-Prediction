import os
from datetime import date
import joblib
import pandas as pd
import streamlit as st

# ==========================================
# 1. PAGE SETUP & CONSTANTS
# ==========================================
st.set_page_config(
    page_title="Marketing Campaign Predictor",
    page_icon="📊",
    layout="wide"
)

# Reusable dropdown & channel options (matches training data)
BRANDS = ["Nykaa", "Purplle", "Tira"]
CAMPAIGN_TYPES = ["Email", "Influencer", "Paid Ads", "SEO", "Social Media"]
AUDIENCES = ["College Students", "Premium Shoppers", "Tier 2 City Customers", "Working Women", "Youth"]
LANGUAGES = ["Bengali", "English", "Hindi", "Tamil"]
CHANNELS = ["Email", "Facebook", "Google", "Instagram", "WhatsApp", "YouTube"]


# ==========================================
# 2. LOAD SAVED MODELS SAFELY
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_artifacts():
    """Load saved ML models and their exact feature column lists."""
    reg_model = joblib.load(os.path.join(BASE_DIR, "revenue_regression_model.pkl"))
    reg_cols = joblib.load(os.path.join(BASE_DIR, "regression_features.pkl"))
    clf_model = joblib.load(os.path.join(BASE_DIR, "profit_loss_classification_model.pkl"))
    clf_cols = joblib.load(os.path.join(BASE_DIR, "classification_features.pkl"))
    return reg_model, reg_cols, clf_model, clf_cols

try:
    reg_model, reg_features, clf_model, clf_features = load_artifacts()
except FileNotFoundError as e:
    st.error(f"Missing model file: {e.filename}. Make sure all 4 .pkl files are in the same folder as app.py.")
    st.stop()


# ==========================================
# 3. REUSABLE HELPER FUNCTIONS
# ==========================================
def get_campaign_inputs(prefix, mode):
    """
    Reusable UI function to collect campaign details.
    - prefix: unique key prefix ('reg' or 'clf') so Streamlit widgets don't clash.
    - mode: 'regression' (includes ROI input) or 'classification' (includes Revenue input).
    """
    col1, col2 = st.columns(2)

    with col1:
        duration = st.slider("Campaign Duration (days)", 5, 30, 17, key=f"{prefix}_dur")
        impressions = st.number_input("Impressions", min_value=0, value=55000, step=1000, key=f"{prefix}_imp")
        clicks = st.number_input("Clicks", min_value=0, value=4600, step=100, key=f"{prefix}_clk")
        leads = st.number_input("Leads", min_value=0, value=1800, step=50, key=f"{prefix}_lds")
        conversions = st.number_input("Conversions", min_value=1, value=1000, step=50, key=f"{prefix}_conv")
        acq_cost = st.number_input("Acquisition Cost per Conversion (₹)", min_value=1.0, value=210.0, step=10.0, key=f"{prefix}_cost")
        engagement = st.slider("Engagement Score", 0.0, 35.0, 14.0, step=0.5, key=f"{prefix}_eng")

        # Mode-specific input
        if mode == "regression":
            roi = st.number_input("Expected ROI (ratio, e.g. 1.25)", value=1.25, step=0.1, key=f"{prefix}_roi")
            revenue = None
        else:
            revenue = st.number_input("Campaign Revenue (₹)", min_value=0.0, value=480000.0, step=10000.0, key=f"{prefix}_rev")
            roi = None

    with col2:
        camp_date = st.date_input("Campaign Date", value=date.today(), key=f"{prefix}_date")
        brand = st.selectbox("Brand", BRANDS, key=f"{prefix}_brand")
        camp_type = st.selectbox("Campaign Type", CAMPAIGN_TYPES, key=f"{prefix}_type")
        audience = st.selectbox("Target Audience", AUDIENCES, key=f"{prefix}_aud")
        language = st.selectbox("Language", LANGUAGES, key=f"{prefix}_lang")
        segment = st.selectbox("Customer Segment", AUDIENCES, key=f"{prefix}_seg")

        st.markdown("**Marketing Channels Used**")
        selected_channels = st.multiselect(
            "Select one or more channels",
            options=CHANNELS,
            default=["Instagram", "Email"],
            key=f"{prefix}_channels"
        )

    # Build dictionary matching the encoded feature names
    input_dict = {
        "Duration": duration,
        "Impressions": impressions,
        "Clicks": clicks,
        "Leads": leads,
        "Conversions": conversions,
        "Acquisition_Cost": acq_cost,
        "Engagement_Score": engagement,
        "Date_Year": camp_date.year,
        "Date_Month": camp_date.month,
        "Date_Day": camp_date.day,
        f"Brand_{brand}": 1,
        f"Campaign_Type_{camp_type}": 1,
        f"Target_Audience_{audience}": 1,
        f"Language_{language}": 1,
        f"Customer_Segment_{segment}": 1,
    }

    # Add multi-label channel flags
    for ch in CHANNELS:
        input_dict[f"Channel_Used_{ch}"] = 1 if ch in selected_channels else 0

    # Add mode-specific feature
    if mode == "regression":
        input_dict["ROI"] = roi
    else:
        input_dict["Revenue"] = revenue

    return input_dict


def prepare_model_dataframe(input_dict, expected_columns):
    """Convert user inputs into a 1-row DataFrame aligned with the model's training columns."""
    df = pd.DataFrame([input_dict])
    return df.reindex(columns=expected_columns, fill_value=0)


# ==========================================
# 4. SIDEBAR (PROJECT OVERVIEW)
# ==========================================
with st.sidebar:
    st.header("About This App")
    st.write(
        "Predict **Campaign Revenue** and **Profitability (Profit vs. Loss)** "
        "for Nykaa, Purplle, and Tira marketing campaigns."
    )
    st.divider()
    st.subheader("Model Benchmarks")
    st.metric("Regression Model (Random Forest)", "R² = 0.9974")
    st.metric("Classification Model (Decision Tree)", "Accuracy = 98.81%")
    st.caption("Note: Classification strictly excludes ROI to prevent data leakage.")


# ==========================================
# 5. MAIN APP TABS
# ==========================================
st.title("📊 Marketing Campaign Performance Predictor")
tab1, tab2 = st.tabs(["💰 Revenue Prediction", "📈 Profit / Loss Prediction"])

# --- TAB 1: REGRESSION ---
with tab1:
    st.subheader("Estimate Expected Campaign Revenue")
    reg_inputs = get_campaign_inputs(prefix="reg", mode="regression")

    if st.button("Predict Revenue", type="primary", key="btn_reg"):
        X_reg = prepare_model_dataframe(reg_inputs, reg_features)
        pred_revenue = reg_model.predict(X_reg)[0]

        total_spend = reg_inputs["Acquisition_Cost"] * reg_inputs["Conversions"]
        net_profit = pred_revenue - total_spend

        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Revenue", f"₹{pred_revenue:,.2f}")
        c2.metric("Total Campaign Spend", f"₹{total_spend:,.2f}")
        c3.metric("Estimated Net Profit", f"₹{net_profit:,.2f}")

        # Visual Comparison
        st.markdown("#### Financial Breakdown")
        chart_df = pd.DataFrame(
            {"Amount (₹)": [total_spend, pred_revenue]},
            index=["Total Spend", "Predicted Revenue"]
        )
        st.bar_chart(chart_df)

# --- TAB 2: CLASSIFICATION ---
with tab2:
    st.subheader("Predict Campaign Profitability (Profit vs. Loss)")
    clf_inputs = get_campaign_inputs(prefix="clf", mode="classification")

    if st.button("Predict Profit / Loss", type="primary", key="btn_clf"):
        X_clf = prepare_model_dataframe(clf_inputs, clf_features)
        pred_flag = clf_model.predict(X_clf)[0]
        pred_prob = clf_model.predict_proba(X_clf)[0][pred_flag] * 100

        total_spend = clf_inputs["Acquisition_Cost"] * clf_inputs["Conversions"]
        true_roi = (clf_inputs["Revenue"] - total_spend) / total_spend if total_spend > 0 else 0.0

        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Outcome", "Profit ✅" if pred_flag == 1 else "Loss ❌")
        c2.metric("Model Confidence", f"{pred_prob:.1f}%")
        c3.metric("Calculated ROI", f"{true_roi:.2f}x ({true_roi * 100:.1f}%)")

        # Visual Comparison: Marketing Funnel
        st.markdown("#### Campaign Engagement Funnel")
        funnel_df = pd.DataFrame(
            {"Users": [
                clf_inputs["Impressions"],
                clf_inputs["Clicks"],
                clf_inputs["Leads"],
                clf_inputs["Conversions"]
            ]},
            index=["1. Impressions", "2. Clicks", "3. Leads", "4. Conversions"]
        )
        st.bar_chart(funnel_df)