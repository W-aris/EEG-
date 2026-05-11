#!/usr/bin/env python3
"""
EEG Disorder Prediction App Launcher
Simple script to launch the Streamlit application
"""

import subprocess
import sys
import os

def main():
    print("🧠 EEG Disorder Prediction App Launcher")
    print("="*40)
    print()
    
    # Check if streamlit is installed
    try:
        import streamlit
        print("✅ Streamlit is installed")
    except ImportError:
        print("❌ Streamlit not found. Installing requirements...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
            print("✅ Requirements installed successfully")
        except subprocess.CalledProcessError:
            print("❌ Failed to install requirements. Please run: pip install -r requirements.txt")
            return
    
    # Check if model file exists
    if os.path.exists("best_model_XGBoost.pkl"):
        print("✅ Model file found")
    else:
        print("❌ Model file not found. Please ensure best_model_XGBoost.pkl is in the current directory")
        return
    
    print()
    print("🚀 Starting Streamlit application...")
    print("📱 The app will open in your browser at http://localhost:8501")
    print("⏹️  Press Ctrl+C to stop the application")
    print()
    
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "streamlit_app.py"])
    except KeyboardInterrupt:
        print("\n👋 Application stopped by user")
    except FileNotFoundError:
        print("❌ Streamlit not found. Please install it with: pip install streamlit")
    except Exception as e:
        print(f"❌ Error starting application: {e}")

if __name__ == "__main__":
    main()
