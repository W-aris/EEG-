#!/usr/bin/env python3
"""
Simple test script to verify that our Streamlit app can load the model and basic functions work
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd

def test_model_loading():
    """Test if the model can be loaded successfully"""
    print("Testing model loading...")
    
    try:
        # Try to load the model
        model_path = "best_model_XGBoost.pkl"
        if os.path.exists(model_path):
            model_data = joblib.load(model_path)
            print(f"✅ Model loaded successfully from {model_path}")
            
            # Check model components
            if 'model' in model_data:
                print(f"✅ Model component found: {type(model_data['model'])}")
            if 'scaler' in model_data:
                print(f"✅ Scaler found: {type(model_data['scaler'])}")
            if 'target_encoder' in model_data:
                print(f"✅ Target encoder found: {type(model_data['target_encoder'])}")
                print(f"   Classes: {list(model_data['target_encoder'].classes_)}")
            if 'feature_columns' in model_data:
                print(f"✅ Feature columns found: {len(model_data['feature_columns'])} features")
            if 'performance' in model_data:
                print(f"✅ Performance metrics found: {model_data['performance']}")
            
            return model_data
        else:
            print(f"❌ Model file not found at {model_path}")
            return None
    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")
        return None

def test_feature_engineering():
    """Test the feature engineering function"""
    print("\nTesting feature engineering...")
    
    try:
        # Import the feature engineering function from streamlit_app
        sys.path.append(os.path.dirname(__file__))
        from streamlit_app import engineer_features
        
        # Test with sample data
        features = engineer_features(
            age=45,
            delta=50.0,
            theta=30.0,
            alpha=40.0,
            beta=25.0,
            gamma=15.0,
            sleep_state='Awake'
        )
        
        print(f"✅ Feature engineering successful: {len(features)} features generated")
        print("Sample features:")
        for i, (key, value) in enumerate(list(features.items())[:10]):
            print(f"  {key}: {value:.3f}")
        if len(features) > 10:
            print(f"  ... and {len(features) - 10} more features")
        
        return features
    except Exception as e:
        print(f"❌ Error in feature engineering: {str(e)}")
        return None

def test_prediction():
    """Test a complete prediction workflow"""
    print("\nTesting prediction workflow...")
    
    try:
        # Load model
        model_data = test_model_loading()
        if model_data is None:
            return False
        
        # Generate features
        features = test_feature_engineering()
        if features is None:
            return False
        
        # Prepare feature vector
        feature_columns = model_data['feature_columns']
        feature_vector = []
        for col in feature_columns:
            if col in features:
                feature_vector.append(features[col])
            else:
                feature_vector.append(0)  # Default value for missing features
        
        feature_vector = np.array(feature_vector).reshape(1, -1)
        print(f"✅ Feature vector created: shape {feature_vector.shape}")
        
        # Apply scaling if available
        if 'scaler' in model_data and model_data['scaler'] is not None:
            feature_vector = model_data['scaler'].transform(feature_vector)
            print("✅ Feature scaling applied")
        
        # Make prediction
        model = model_data['model']
        prediction = model.predict(feature_vector)[0]
        prediction_proba = model.predict_proba(feature_vector)[0]
        
        # Get disorder name
        target_encoder = model_data['target_encoder']
        predicted_disorder = target_encoder.inverse_transform([prediction])[0]
        confidence = prediction_proba[prediction]
        
        print(f"✅ Prediction successful!")
        print(f"   Predicted disorder: {predicted_disorder}")
        print(f"   Confidence: {confidence:.1%}")
        
        # Show top 3 predictions
        top_indices = np.argsort(prediction_proba)[::-1][:3]
        top_disorders = target_encoder.inverse_transform(top_indices)
        top_probabilities = prediction_proba[top_indices]
        
        print("   Top 3 predictions:")
        for i, (disorder, prob) in enumerate(zip(top_disorders, top_probabilities)):
            print(f"     {i+1}. {disorder}: {prob:.1%}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in prediction workflow: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests"""
    print("🧠 EEG Disorder Prediction App - Component Tests")
    print("=" * 60)
    
    # Change to the correct directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    print(f"Working directory: {os.getcwd()}")
    
    # Run tests
    success = test_prediction()
    
    if success:
        print("\n" + "=" * 60)
        print("🎉 All tests passed! The Streamlit app should work correctly.")
        print("\nTo run the app, use:")
        print("   streamlit run streamlit_app.py")
        print("\nOr use the launcher:")
        print("   python launch_app.py")
    else:
        print("\n" + "=" * 60)
        print("❌ Some tests failed. Please check the errors above.")

if __name__ == "__main__":
    main()
