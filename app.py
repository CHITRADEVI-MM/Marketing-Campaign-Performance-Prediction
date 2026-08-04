import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import date

st.title("Marketing Campaign Performance Predictor")

# Load the saved models
regression_model = joblib.load(r"C:\Users\user\Downloads\revenue_regression_model.pkl")
classification_model = joblib.load(r"C:\Users\user\Downloads\profit_loss_classification_model.pkl")

st.success("Models loaded successfully!")

tab1, tab2 = st.tabs(["Revenue Prediction", "Profit/Loss Prediction"])

# REVENUE PREDICTION (Regression)

with tab1:
    st.header("Predict Campaign Revenue")

    col1, col2 = st.columns(2)

    with col1:
        r_duration = st.number_input("Duration (days)", min_value=1, max_value=60, value=17, key="r_duration")
        r_impressions = st.number_input("Impressions", min_value=0, value=55000, key="r_impressions")
        r_clicks = st.number_input("Clicks", min_value=0, value=4600, key="r_clicks")
        r_leads = st.number_input("Leads", min_value=0, value=1800, key="r_leads")
        r_conversions = st.number_input("Conversions", min_value=0, value=1000, key="r_conversions")
        r_acquisition_cost = st.number_input("Acquisition Cost (₹)", min_value=0.0, value=300.0, key="r_cost")
        r_roi = st.number_input("ROI (%)", value=5929.98, key="r_roi")
        r_engagement_score = st.number_input("Engagement Score", min_value=0.0, max_value=50.0, value=14.0, key="r_engagement")

    with col2:
        r_campaign_date = st.date_input("Campaign Date", value=date.today(), key="r_date")
        r_brand = st.selectbox("Brand", ["Nykaa", "Purplle", "Tira"], key="r_brand")
        r_campaign_type = st.selectbox("Campaign Type", ["Email", "Influencer", "Paid Ads", "SEO", "Social Media"], key="r_ctype")
        r_target_audience = st.selectbox("Target Audience", ["College Students", "Premium Shoppers", "Tier 2 City Customers", "Working Women", "Youth"], key="r_audience")
        r_language = st.selectbox("Language", ["Bengali", "English", "Hindi", "Tamil"], key="r_language")
        r_customer_segment = st.selectbox("Customer Segment", ["College Students", "Premium Shoppers", "Tier 2 City Customers", "Working Women", "Youth"], key="r_segment")

    st.subheader("Channels Used")
    r_channel_email = st.checkbox("Email", key="r_ch_email")
    r_channel_facebook = st.checkbox("Facebook", key="r_ch_fb")
    r_channel_google = st.checkbox("Google", key="r_ch_google")
    r_channel_instagram = st.checkbox("Instagram", key="r_ch_insta")
    r_channel_whatsapp = st.checkbox("WhatsApp", key="r_ch_wa")
    r_channel_youtube = st.checkbox("YouTube", key="r_ch_yt")

    if st.button("Predict Revenue", key="btn_revenue"):

        reg_input_dict = {
            'Campaign_ID': 0,
            'Duration': r_duration,
            'Impressions': r_impressions,
            'Clicks': r_clicks,
            'Leads': r_leads,
            'Conversions': r_conversions,
            'Acquisition_Cost': r_acquisition_cost,
            'ROI': r_roi,
            'Engagement_Score': r_engagement_score,
            'Date': r_campaign_date.toordinal(),
            'Channel_Used_Email': int(r_channel_email),
            'Channel_Used_Facebook': int(r_channel_facebook),
            'Channel_Used_Google': int(r_channel_google),
            'Channel_Used_Instagram': int(r_channel_instagram),
            'Channel_Used_WhatsApp': int(r_channel_whatsapp),
            'Channel_Used_YouTube': int(r_channel_youtube),
            'Campaign_Type_Email': 1 if r_campaign_type == "Email" else 0,
            'Campaign_Type_Influencer': 1 if r_campaign_type == "Influencer" else 0,
            'Campaign_Type_Paid Ads': 1 if r_campaign_type == "Paid Ads" else 0,
            'Campaign_Type_SEO': 1 if r_campaign_type == "SEO" else 0,
            'Campaign_Type_Social Media': 1 if r_campaign_type == "Social Media" else 0,
            'Target_Audience_College Students': 1 if r_target_audience == "College Students" else 0,
            'Target_Audience_Premium Shoppers': 1 if r_target_audience == "Premium Shoppers" else 0,
            'Target_Audience_Tier 2 City Customers': 1 if r_target_audience == "Tier 2 City Customers" else 0,
            'Target_Audience_Working Women': 1 if r_target_audience == "Working Women" else 0,
            'Target_Audience_Youth': 1 if r_target_audience == "Youth" else 0,
            'Language_Bengali': 1 if r_language == "Bengali" else 0,
            'Language_English': 1 if r_language == "English" else 0,
            'Language_Hindi': 1 if r_language == "Hindi" else 0,
            'Language_Tamil': 1 if r_language == "Tamil" else 0,
            'Customer_Segment_College Students': 1 if r_customer_segment == "College Students" else 0,
            'Customer_Segment_Premium Shoppers': 1 if r_customer_segment == "Premium Shoppers" else 0,
            'Customer_Segment_Tier 2 City Customers': 1 if r_customer_segment == "Tier 2 City Customers" else 0,
            'Customer_Segment_Working Women': 1 if r_customer_segment == "Working Women" else 0,
            'Customer_Segment_Youth': 1 if r_customer_segment == "Youth" else 0,
            'Brand_Nykaa': 1 if r_brand == "Nykaa" else 0,
            'Brand_Purplle': 1 if r_brand == "Purplle" else 0,
            'Brand_Tira': 1 if r_brand == "Tira" else 0,
            'Brand_Name': 0 if r_brand == "Nykaa" else (1 if r_brand == "Purplle" else 2),
            'Date_Year': r_campaign_date.year,
            'Date_Month': r_campaign_date.month,
            'Date_Day': r_campaign_date.day,
        }

        regression_feature_order = [
            'Campaign_ID', 'Duration', 'Impressions', 'Clicks', 'Leads', 'Conversions',
            'Acquisition_Cost', 'ROI', 'Engagement_Score', 'Date',
            'Channel_Used_Email', 'Channel_Used_Facebook', 'Channel_Used_Google',
            'Channel_Used_Instagram', 'Channel_Used_WhatsApp', 'Channel_Used_YouTube',
            'Campaign_Type_Email', 'Campaign_Type_Influencer', 'Campaign_Type_Paid Ads',
            'Campaign_Type_SEO', 'Campaign_Type_Social Media',
            'Target_Audience_College Students', 'Target_Audience_Premium Shoppers',
            'Target_Audience_Tier 2 City Customers', 'Target_Audience_Working Women',
            'Target_Audience_Youth', 'Language_Bengali', 'Language_English',
            'Language_Hindi', 'Language_Tamil', 'Customer_Segment_College Students',
            'Customer_Segment_Premium Shoppers', 'Customer_Segment_Tier 2 City Customers',
            'Customer_Segment_Working Women', 'Customer_Segment_Youth',
            'Brand_Nykaa', 'Brand_Purplle', 'Brand_Tira', 'Brand_Name',
            'Date_Year', 'Date_Month', 'Date_Day'
        ]

        X_reg_input = pd.DataFrame([reg_input_dict])[regression_feature_order]
        predicted_revenue = regression_model.predict(X_reg_input)[0]

        st.metric("Predicted Revenue", f"₹{predicted_revenue:,.2f}")


# PROFIT/LOSS PREDICTION (Classification)

with tab2:
    st.header("Predict Profit or Loss")

    col1, col2 = st.columns(2)

    with col1:
        c_duration = st.number_input("Duration (days)", min_value=1, max_value=60, value=17, key="c_duration")
        c_impressions = st.number_input("Impressions", min_value=0, value=55000, key="c_impressions")
        c_clicks = st.number_input("Clicks", min_value=0, value=4600, key="c_clicks")
        c_leads = st.number_input("Leads", min_value=0, value=1800, key="c_leads")
        c_conversions = st.number_input("Conversions", min_value=0, value=1000, key="c_conversions")
        c_revenue = st.number_input("Revenue (₹)", min_value=0.0, value=488225.0, key="c_revenue")
        c_acquisition_cost = st.number_input("Acquisition Cost (₹)", min_value=0.0, value=300.0, key="c_cost")
        c_engagement_score = st.number_input("Engagement Score", min_value=0.0, max_value=50.0, value=14.0, key="c_engagement")

    with col2:
        c_campaign_date = st.date_input("Campaign Date", value=date.today(), key="c_date")
        c_brand = st.selectbox("Brand", ["Nykaa", "Purplle", "Tira"], key="c_brand")
        c_campaign_type = st.selectbox("Campaign Type", ["Email", "Influencer", "Paid Ads", "SEO", "Social Media"], key="c_ctype")
        c_target_audience = st.selectbox("Target Audience", ["College Students", "Premium Shoppers", "Tier 2 City Customers", "Working Women", "Youth"], key="c_audience")
        c_language = st.selectbox("Language", ["Bengali", "English", "Hindi", "Tamil"], key="c_language")
        c_customer_segment = st.selectbox("Customer Segment", ["College Students", "Premium Shoppers", "Tier 2 City Customers", "Working Women", "Youth"], key="c_segment")

    st.subheader("Channels Used")
    c_channel_email = st.checkbox("Email", key="c_ch_email")
    c_channel_facebook = st.checkbox("Facebook", key="c_ch_fb")
    c_channel_google = st.checkbox("Google", key="c_ch_google")
    c_channel_instagram = st.checkbox("Instagram", key="c_ch_insta")
    c_channel_whatsapp = st.checkbox("WhatsApp", key="c_ch_wa")
    c_channel_youtube = st.checkbox("YouTube", key="c_ch_yt")

    if st.button("Predict Profit/Loss", key="btn_profit"):

        if c_acquisition_cost > 0:
            c_roi_calculated = ((c_revenue - c_acquisition_cost) / c_acquisition_cost) * 100
        else:
            c_roi_calculated = 0

        clf_input_dict = {
            'Campaign_ID': 0,
            'Duration': c_duration,
            'Impressions': c_impressions,
            'Clicks': c_clicks,
            'Leads': c_leads,
            'Conversions': c_conversions,
            'Revenue': c_revenue,
            'Acquisition_Cost': c_acquisition_cost,
            'ROI': c_roi_calculated,
            'Engagement_Score': c_engagement_score,
            'Date': c_campaign_date.toordinal(),
            'Channel_Used_Email': int(c_channel_email),
            'Channel_Used_Facebook': int(c_channel_facebook),
            'Channel_Used_Google': int(c_channel_google),
            'Channel_Used_Instagram': int(c_channel_instagram),
            'Channel_Used_WhatsApp': int(c_channel_whatsapp),
            'Channel_Used_YouTube': int(c_channel_youtube),
            'Campaign_Type_Email': 1 if c_campaign_type == "Email" else 0,
            'Campaign_Type_Influencer': 1 if c_campaign_type == "Influencer" else 0,
            'Campaign_Type_Paid Ads': 1 if c_campaign_type == "Paid Ads" else 0,
            'Campaign_Type_SEO': 1 if c_campaign_type == "SEO" else 0,
            'Campaign_Type_Social Media': 1 if c_campaign_type == "Social Media" else 0,
            'Target_Audience_College Students': 1 if c_target_audience == "College Students" else 0,
            'Target_Audience_Premium Shoppers': 1 if c_target_audience == "Premium Shoppers" else 0,
            'Target_Audience_Tier 2 City Customers': 1 if c_target_audience == "Tier 2 City Customers" else 0,
            'Target_Audience_Working Women': 1 if c_target_audience == "Working Women" else 0,
            'Target_Audience_Youth': 1 if c_target_audience == "Youth" else 0,
            'Language_Bengali': 1 if c_language == "Bengali" else 0,
            'Language_English': 1 if c_language == "English" else 0,
            'Language_Hindi': 1 if c_language == "Hindi" else 0,
            'Language_Tamil': 1 if c_language == "Tamil" else 0,
            'Customer_Segment_College Students': 1 if c_customer_segment == "College Students" else 0,
            'Customer_Segment_Premium Shoppers': 1 if c_customer_segment == "Premium Shoppers" else 0,
            'Customer_Segment_Tier 2 City Customers': 1 if c_customer_segment == "Tier 2 City Customers" else 0,
            'Customer_Segment_Working Women': 1 if c_customer_segment == "Working Women" else 0,
            'Customer_Segment_Youth': 1 if c_customer_segment == "Youth" else 0,
            'Brand_Nykaa': 1 if c_brand == "Nykaa" else 0,
            'Brand_Purplle': 1 if c_brand == "Purplle" else 0,
            'Brand_Tira': 1 if c_brand == "Tira" else 0,
            'Brand_Name': 0 if c_brand == "Nykaa" else (1 if c_brand == "Purplle" else 2),
            'Date_Year': c_campaign_date.year,
            'Date_Month': c_campaign_date.month,
            'Date_Day': c_campaign_date.day,
        }

        classification_feature_order = [
            'Campaign_ID', 'Duration', 'Impressions', 'Clicks', 'Leads', 'Conversions',
            'Revenue', 'Acquisition_Cost', 'ROI', 'Engagement_Score', 'Date',
            'Channel_Used_Email', 'Channel_Used_Facebook', 'Channel_Used_Google',
            'Channel_Used_Instagram', 'Channel_Used_WhatsApp', 'Channel_Used_YouTube',
            'Campaign_Type_Email', 'Campaign_Type_Influencer', 'Campaign_Type_Paid Ads',
            'Campaign_Type_SEO', 'Campaign_Type_Social Media',
            'Target_Audience_College Students', 'Target_Audience_Premium Shoppers',
            'Target_Audience_Tier 2 City Customers', 'Target_Audience_Working Women',
            'Target_Audience_Youth', 'Language_Bengali', 'Language_English',
            'Language_Hindi', 'Language_Tamil', 'Customer_Segment_College Students',
            'Customer_Segment_Premium Shoppers', 'Customer_Segment_Tier 2 City Customers',
            'Customer_Segment_Working Women', 'Customer_Segment_Youth',
            'Brand_Nykaa', 'Brand_Purplle', 'Brand_Tira', 'Brand_Name',
            'Date_Year', 'Date_Month', 'Date_Day'
        ]

        X_clf_input = pd.DataFrame([clf_input_dict])[classification_feature_order]
        predicted_profit_flag = classification_model.predict(X_clf_input)[0]

        label = "Profit ✅" if predicted_profit_flag == 1 else "Loss ❌"
        st.metric("Predicted Outcome", label)
        st.write(f"Calculated ROI: {c_roi_calculated:,.2f}%")