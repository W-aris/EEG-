# EEG Disorder Prediction App
# Streamlit application for predicting EEG disorders using trained ML model

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="EEG Disorder Prediction",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
        border-bottom: 3px solid #1f77b4;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f8ff;
        border: 2px solid #1f77b4;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #2e260c;
        border: 2px solid #ffc107;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #06290e;
        border: 2px solid #28a745;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🧠 EEG Disorder Prediction System</h1>', unsafe_allow_html=True)

# Load model function
@st.cache_resource
def load_model():
    """Load the trained model and associated components"""
    try:
        # Try multiple possible paths for the model
        possible_paths = [
            "best_model_XGBoost.pkl",
            "EEG_Augmentation_Results/best_model_XGBoost.pkl",
            os.path.join(os.path.dirname(__file__), "best_model_XGBoost.pkl")
        ]
        
        model_path = None
        for path in possible_paths:
            if os.path.exists(path):
                model_path = path
                break
        
        if model_path:
            model_data = joblib.load(model_path)
            st.success(f"✅ Model loaded successfully from {model_path}")
            return model_data
        else:
            st.error(f"❌ Model file not found. Searched paths: {possible_paths}")
            return None
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        return None

# Feature engineering function
def engineer_features(age, delta, theta, alpha, beta, gamma, sleep_state):
    """Engineer features from basic EEG inputs"""
    
    # Basic features
    features = {
        'Age': age,
        'Delta': delta,
        'Theta': theta,
        'Alpha': alpha,
        'Beta': beta,
        'Gamma': gamma
    }
    
    # Band ratio features
    features['ThetaBetaRatio'] = theta / (beta + 1e-6)
    features['AlphaTheta_Ratio'] = alpha / (theta + 1e-6)
    features['BetaAlpha_Ratio'] = beta / (alpha + 1e-6)
    features['DeltaTheta_Ratio'] = delta / (theta + 1e-6)
    features['GammaBeta_Ratio'] = gamma / (beta + 1e-6)
    
    # Power metrics
    total_power = delta + theta + alpha + beta + gamma
    features['Total_Power'] = total_power
    features['Delta_RelativePower'] = delta / (total_power + 1e-6)
    features['Theta_RelativePower'] = theta / (total_power + 1e-6)
    features['Alpha_RelativePower'] = alpha / (total_power + 1e-6)
    features['Beta_RelativePower'] = beta / (total_power + 1e-6)
    features['Gamma_RelativePower'] = gamma / (total_power + 1e-6)
    
    # Slow/Fast wave ratio
    slow_waves = delta + theta
    fast_waves = beta + gamma
    features['SlowFast_Ratio'] = slow_waves / (fast_waves + 1e-6)
    
    # Clinical indices
    features['DAR'] = delta / (alpha + 1e-6)  # Delta/Alpha Ratio
    features['DTABR'] = (delta + theta) / (alpha + beta + 1e-6)  # Clinical ratio
    
    # Statistical features
    band_values = [delta, theta, alpha, beta, gamma]
    features['Band_CoV'] = np.std(band_values) / (np.mean(band_values) + 1e-6)
    
    # Spectral entropy (simplified)
    normalized_powers = np.array(band_values) / (np.sum(band_values) + 1e-6)
    spectral_entropy = -np.sum(normalized_powers * np.log(normalized_powers + 1e-6))
    features['Spectral_Entropy'] = spectral_entropy
    
    # Age-related features
    age_factor = (age - 40) / 25
    features['ThetaBeta_AgeCorreted'] = features['ThetaBetaRatio'] * (1 + 0.1 * age_factor)
    features['Delta_AgeFactor'] = delta * (1 + 0.05 * age_factor)
    
    # Sleep state encoding
    sleep_states = ['Awake', 'Stage1', 'Stage2', 'Stage3', 'REM']
    for state in sleep_states:
        features[f'SleepState_{state}'] = 1 if sleep_state == state else 0
    
    # Sleep-adjusted features
    awake_factor = 1 if sleep_state == 'Awake' else 0.5
    for band in ['Delta', 'Theta', 'Alpha', 'Beta', 'Gamma']:
        features[f'{band}_AwakeAdjusted'] = features[band] * (0.9 + 0.2 * awake_factor)
    
    # Simulated asymmetry features (since we don't have electrode positions)
    np.random.seed(42)  # For reproducibility
    for band in ['Delta', 'Theta', 'Alpha', 'Beta', 'Gamma']:
        features[f'{band}_Asymmetry'] = np.random.normal(0, 0.1)
    
    # Hjorth parameters (simplified)
    for band in ['Delta', 'Theta', 'Alpha', 'Beta', 'Gamma']:
        band_val = features[band]
        features[f'{band}_Activity'] = band_val ** 2
        features[f'{band}_Mobility'] = abs(band_val / (np.mean(band_values) + 1e-6) - 1)
        features[f'{band}_Complexity'] = features[f'{band}_Mobility'] / (features[f'{band}_Activity'] + 1e-6)
    
    # Additional clinical features
    features['Alpha_Peak_Freq'] = 10 + np.random.normal(0, 1)  # Simulated alpha peak
    features['Global_Asymmetry'] = np.mean([abs(features[f'{band}_Asymmetry']) for band in ['Delta', 'Theta', 'Alpha', 'Beta', 'Gamma']])
    
    # Age group (categorical to numerical)
    if age < 30:
        age_group = 0  # Young
    elif age < 50:
        age_group = 1  # Adult
    elif age < 70:
        age_group = 2  # Middle
    else:
        age_group = 3  # Senior
    features['Age_Group'] = age_group
    
    return features

# Main application
def main():
    # Load model
    model_data = load_model()
    
    if model_data is None:
        st.error("❌ Unable to load the trained model. Please ensure the model file exists.")
        return
    
    model = model_data['model']
    scaler = model_data.get('scaler')
    target_encoder = model_data['target_encoder']
    feature_columns = model_data['feature_columns']
    performance = model_data['performance']
    
    # Sidebar for model information
    with st.sidebar:
        st.header("📊 Model Information")
        st.markdown(f"""
        <div class="success-box">
        <h4>🤖 XGBoost Model</h4>
        <p><strong>Test Accuracy:</strong> {performance['test_accuracy']:.2%}</p>
        <p><strong>F1-Score:</strong> {performance['test_f1']:.3f}</p>
        <p><strong>Features:</strong> {len(feature_columns)}</p>
        <p><strong>Disorders:</strong> {len(target_encoder.classes_)}</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.header("⚠️ Medical Disclaimer")
        st.markdown("""
        <div class="warning-box">
        <p><strong>Important:</strong> This tool is for research and educational purposes only. 
        It should not be used for actual medical diagnosis. Always consult with qualified 
        healthcare professionals for medical decisions.</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📝 Input EEG Parameters")
        
        # Input form
        with st.form("eeg_input_form"):
            # Demographic information
            st.subheader("👤 Demographic Information")
            age = st.slider("Age (years)", min_value=18, max_value=100, value=45, step=1)
            sleep_state = st.selectbox("Sleep State", 
                                     options=['Awake', 'Stage1', 'Stage2', 'Stage3', 'REM'],
                                     help="Current sleep/wake state during EEG recording")
            
            st.subheader("🧠 EEG Band Powers")
            st.caption("Enter the power values for each frequency band (in µV²)")
            
            # EEG band inputs with typical ranges
            col_a, col_b = st.columns(2)
            
            with col_a:
                delta = st.number_input("Delta (0.5-4 Hz)", 
                                      min_value=0.0, max_value=1000.0, value=50.0, step=1.0,
                                      help="Slow waves, prominent in deep sleep")
                theta = st.number_input("Theta (4-8 Hz)", 
                                      min_value=0.0, max_value=1000.0, value=30.0, step=1.0,
                                      help="Drowsiness and light sleep")
                alpha = st.number_input("Alpha (8-13 Hz)", 
                                      min_value=0.0, max_value=1000.0, value=40.0, step=1.0,
                                      help="Relaxed wakefulness, eyes closed")
            
            with col_b:
                beta = st.number_input("Beta (13-30 Hz)", 
                                     min_value=0.0, max_value=1000.0, value=25.0, step=1.0,
                                     help="Active concentration and alertness")
                gamma = st.number_input("Gamma (30-100 Hz)", 
                                      min_value=0.0, max_value=1000.0, value=15.0, step=1.0,
                                      help="High-level cognitive processing")
            
            # Submit button
            submitted = st.form_submit_button("🔮 Predict Disorder", 
                                            help="Click to analyze the EEG parameters")
        
        # Prediction results
        if submitted:
            try:
                # Engineer features
                feature_dict = engineer_features(age, delta, theta, alpha, beta, gamma, sleep_state)
                
                # Create feature vector matching training data
                feature_vector = []
                for col in feature_columns:
                    if col in feature_dict:
                        feature_vector.append(feature_dict[col])
                    else:
                        feature_vector.append(0)  # Default value for missing features
                
                feature_vector = np.array(feature_vector).reshape(1, -1)
                
                # Apply scaling if needed
                if scaler is not None:
                    feature_vector = scaler.transform(feature_vector)
                
                # Make prediction
                prediction = model.predict(feature_vector)[0]
                prediction_proba = model.predict_proba(feature_vector)[0]
                
                # Get disorder name
                predicted_disorder = target_encoder.inverse_transform([prediction])[0]
                confidence = prediction_proba[prediction]
                
                # Display results
                st.markdown("---")
                st.header("🎯 Prediction Results")
                
                # Main prediction
                st.markdown(f"""
                <div class="prediction-box">
                <h3>🔮 Predicted Disorder</h3>
                <h2 style="color: #1f77b4;">{predicted_disorder}</h2>
                <p><strong>Confidence:</strong> {confidence:.1%}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Top 5 predictions
                st.subheader("📈 Top 5 Predictions")
                
                # Sort predictions by probability
                top_indices = np.argsort(prediction_proba)[::-1][:5]
                top_disorders = target_encoder.inverse_transform(top_indices)
                top_probabilities = prediction_proba[top_indices]
                
                # Create probability chart
                fig = go.Figure(data=[
                    go.Bar(x=top_probabilities, y=top_disorders, orientation='h',
                          marker_color=['#1f77b4' if i == 0 else '#ff7f0e' for i in range(5)])
                ])
                fig.update_layout(
                    title="Top 5 Disorder Predictions",
                    xaxis_title="Probability",
                    yaxis_title="Disorder",
                    height=300
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Detailed probability table
                prob_df = pd.DataFrame({
                    'Disorder': top_disorders,
                    'Probability': top_probabilities,
                    'Percentage': [f"{p:.1%}" for p in top_probabilities]
                })
                st.dataframe(prob_df, use_container_width=True)
                
            except Exception as e:
                st.error(f"❌ Error making prediction: {str(e)}")
    
    with col2:
        st.header("📊 EEG Visualization")
        
        # Current input visualization
        if 'delta' in locals():
            # EEG band powers chart
            bands = ['Delta', 'Theta', 'Alpha', 'Beta', 'Gamma']
            powers = [delta, theta, alpha, beta, gamma]
            
            fig = go.Figure(data=[
                go.Bar(x=bands, y=powers, 
                      marker_color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
            ])
            fig.update_layout(
                title="Current EEG Band Powers",
                xaxis_title="Frequency Band",
                yaxis_title="Power (µV²)",
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Relative power pie chart
            total_power = sum(powers)
            if total_power > 0:
                relative_powers = [p/total_power for p in powers]
                
                fig_pie = go.Figure(data=[
                    go.Pie(labels=bands, values=relative_powers,
                          marker_colors=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
                ])
                fig_pie.update_layout(
                    title="Relative Power Distribution",
                    height=300
                )
                st.plotly_chart(fig_pie, use_container_width=True)
        
        # Reference ranges
        st.subheader("📋 Reference Ranges")
        reference_df = pd.DataFrame({
            'Band': ['Delta', 'Theta', 'Alpha', 'Beta', 'Gamma'],
            'Frequency': ['0.5-4 Hz', '4-8 Hz', '8-13 Hz', '13-30 Hz', '30-100 Hz'],
            'Typical Range': ['20-80 µV²', '15-50 µV²', '20-60 µV²', '10-40 µV²', '5-25 µV²'],
            'Associated State': ['Deep sleep', 'Light sleep', 'Relaxed awake', 'Active thinking', 'High cognition']
        })
        st.dataframe(reference_df, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 1rem;">
    <p>🧠 EEG Disorder Prediction System | Built with Streamlit & XGBoost</p>
    <p>⚠️ For research and educational purposes only - Not for medical diagnosis</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
