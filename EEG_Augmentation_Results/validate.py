"""
Quick validation script to check if all components are working
"""
import os
import sys

def check_files():
    """Check if all required files exist"""
    required_files = [
        'streamlit_app.py',
        'best_model_XGBoost.pkl',
        'requirements.txt',
        'launch_app.py',
        'run_app.bat'
    ]
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ Missing files: {missing_files}")
        return False
    else:
        print("✅ All required files present")
        return True

def check_imports():
    """Check if all required packages can be imported"""
    packages = [
        'streamlit',
        'pandas',
        'numpy', 
        'joblib',
        'plotly',
        'sklearn'
    ]
    
    missing_packages = []
    for package in packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ Missing packages: {missing_packages}")
        return False
    else:
        print("✅ All required packages available")
        return True

if __name__ == "__main__":
    print("🔍 EEG App Validation")
    print("=" * 30)
    
    files_ok = check_files()
    imports_ok = check_imports()
    
    if files_ok and imports_ok:
        print("\n🎉 Everything looks good!")
        print("\nTo start the app:")
        print("  1. Double-click run_app.bat")
        print("  2. Or run: python launch_app.py")
        print("  3. Or run: streamlit run streamlit_app.py")
        print("\n📱 The app will be available at: http://localhost:8501")
    else:
        print("\n❌ Some issues found. Please resolve them first.")
