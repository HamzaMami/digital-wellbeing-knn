"""
Digital Well-Being Predictor - Streamlit Web Application
Uses KNN classifier to predict well-being based on social media usage and lifestyle.
"""

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Digital Well-Being Predictor",
    page_icon="🧠",
    layout="centered"
)

# Load saved model artifacts
@st.cache_resource
def load_model():
    """Load the trained model, scaler, and feature columns."""
    models_dir = Path(__file__).parent.parent / "models"
    knn_model = joblib.load(models_dir / "knn_model.pkl")
    scaler = joblib.load(models_dir / "scaler.pkl")
    feature_columns = joblib.load(models_dir / "feature_columns.pkl")
    return knn_model, scaler, feature_columns

knn_model, scaler, feature_columns = load_model()

# Categorical options
GENDERS = ["Female", "Male"]
PLATFORMS = ["Facebook", "Instagram", "LinkedIn", "TikTok", "X (Twitter)", "YouTube"]

# Header
st.title("🧠 Digital Well-Being Predictor")
st.markdown("""
This tool uses **K-Nearest Neighbors (KNN)** machine learning to predict your digital well-being level 
based on your social media habits and lifestyle patterns.
""")

st.info("⚠️ **Disclaimer:** This is an educational tool and not a medical diagnosis system.")

st.markdown("---")

# User Input Section
st.header("📋 Enter Your Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("👤 Age", min_value=10, max_value=100, value=25, help="Your age in years")
    daily_screen_time = st.number_input("📱 Daily Screen Time (hours)", min_value=0.0, max_value=24.0, value=5.0, step=0.1)
    sleep_quality = st.slider("😴 Sleep Quality", 1, 10, 7, help="Rate your sleep quality (1=Poor, 10=Excellent)")
    stress_level = st.slider("😰 Stress Level", 1, 10, 5, help="Rate your stress level (1=Low, 10=High)")

with col2:
    days_without_social = st.slider("📵 Days Without Social Media", 0, 30, 2, help="Days per month without social media")
    exercise_freq = st.slider("🏃 Exercise Frequency (per week)", 0, 14, 3, help="Number of exercise sessions per week")
    gender = st.radio("👥 Gender", GENDERS, horizontal=True)
    platform = st.radio("📲 Most Used Platform", PLATFORMS, help="Your primary social media platform")

st.markdown("---")

# Prediction Section
st.header("🔮 Prediction")

if st.button("🚀 Predict My Well-Being", type="primary", use_container_width=True):
    with st.spinner("Analyzing your data..."):
        # Build input DataFrame with numeric features
        input_dict = {
            "Age": [age],
            "Daily_Screen_Time(hrs)": [daily_screen_time],
            "Sleep_Quality(1-10)": [sleep_quality],
            "Stress_Level(1-10)": [stress_level],
            "Days_Without_Social_Media": [days_without_social],
            "Exercise_Frequency(week)": [exercise_freq],
        }

        # Add one-hot encoded categorical features
        # Include all genders that model was trained on (even if not in UI)
        all_genders = ["Female", "Male", "Other"]
        for g in all_genders:
            input_dict[f"Gender_{g}"] = [1 if g == gender else 0]
        
        for p in PLATFORMS:
            input_dict[f"Social_Media_Platform_{p}"] = [1 if p == platform else 0]

        # Convert to DataFrame and prepare for prediction
        input_df = pd.DataFrame(input_dict)
        input_df = input_df[feature_columns]  # Reorder columns to match training
        input_scaled = scaler.transform(input_df)  # Scale features

        # Make prediction
        prediction = knn_model.predict(input_scaled)[0]
        probabilities = knn_model.predict_proba(input_scaled)[0]
        classes = knn_model.classes_

    # Display results
    st.markdown("---")
    st.subheader("📊 Results")
    
    # Main prediction with color coding
    if prediction == "Balanced":
        st.success(f"### 🟢 Your Digital Well-Being: **{prediction}**")
        st.markdown("""
        **Great news!** Your digital habits appear healthy and balanced. Keep up the good work!
        - Continue maintaining good sleep quality
        - Keep balancing screen time with other activities
        - Maintain your exercise routine
        """)
    elif prediction == "Moderate":
        st.warning(f"### 🟡 Your Digital Well-Being: **{prediction}**")
        st.markdown("""
        **Heads up!** Your digital habits could use some improvement.
        - Consider reducing daily screen time
        - Try taking more breaks from social media
        - Focus on improving sleep quality and reducing stress
        - Increase physical activity if possible
        """)
    else:  # At Risk
        st.error(f"### 🔴 Your Digital Well-Being: **{prediction}**")
        st.markdown("""
        **Attention needed!** Your digital habits may be affecting your well-being.
        - Significantly reduce screen time
        - Take regular breaks from social media
        - Prioritize sleep and stress management
        - Increase physical activity
        - Consider speaking with a healthcare professional
        """)
    
    # Show confidence levels
    st.markdown("---")
    st.subheader("🎯 Model Confidence Levels")
    st.caption("How certain is the model about this prediction? (Based on 5 nearest neighbors)")
    for cls, prob in zip(classes, probabilities):
        percentage = prob * 100
        st.progress(prob, text=f"{cls}: {percentage:.1f}%")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; padding: 20px;'>
    <p><strong>About This Tool</strong></p>
    <p>This predictor uses a K-Nearest Neighbors (KNN) machine learning model trained on 500 samples.</p>
    <p>The model was improved using SMOTE to handle class imbalance and achieves 68% accuracy.</p>
    <p><em>Educational project - Not for medical diagnosis</em></p>
</div>
""", unsafe_allow_html=True)
