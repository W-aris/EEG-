# 🧠 EEG Disorder Prediction using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7+-green.svg)](https://xgboost.ai)
[![License](https://img.shields.io/badge/License-Research-yellow.svg)](#)

A comprehensive machine learning project for predicting neurological disorders from EEG (Electroencephalogram) data using advanced data augmentation techniques and ensemble methods.

## 🎯 Project Overview

This project implements a complete pipeline for EEG disorder classification, featuring:
- **Advanced data augmentation** for imbalanced medical datasets
- **Comprehensive feature engineering** with 40+ clinical EEG markers
- **High-performance XGBoost model** achieving 84% accuracy
- **Interactive Streamlit web application** for real-time predictions
- **Medical-grade validation** and safety protocols

## 🚀 Quick Start

### Run the Web Application

```bash
# Navigate to project directory
cd EEG_Augmentation_Results

# Install dependencies
pip install -r requirements.txt

# Launch the app (choose one):
python launch_app.py           # Cross-platform launcher
streamlit run streamlit_app.py # Direct Streamlit
run_app.bat                    # Windows batch file
```

The app will open at **http://localhost:8501**

### Key Features
- 🎛️ **Interactive Interface**: Input EEG band powers and get instant predictions
- 📊 **Rich Visualizations**: Real-time charts and probability distributions  
- 🧠 **Clinical Features**: Automatic calculation of 40+ EEG biomarkers
- ⚕️ **Medical Compliance**: Built-in disclaimers and safety warnings

## 📁 Project Structure

```
├── 📄 README.md                          # This file
├── 📄 .gitignore                         # Git ignore rules
├── 📊 new.ipynb                          # Main research notebook
├── 📄 FINAL_PROJECT_RESULTS.md           # Comprehensive results
├── 📄 MEDICAL_IMPROVEMENT_REPORT.md      # Medical analysis
└── 🚀 EEG_Augmentation_Results/          # Production application
    ├── 🎯 streamlit_app.py               # Web application
    ├── 🤖 best_model_XGBoost.pkl         # Trained model (84% accuracy)
    ├── 📋 requirements.txt               # Dependencies
    ├── 🚀 launch_app.py                  # App launcher
    ├── 💾 eeg_disorders_augmented_final.csv  # Final dataset
    └── 📊 model_performance_summary.csv  # Performance metrics
```

## 🧪 Technical Implementation

### Model Performance
- **Algorithm**: XGBoost (Gradient Boosting)
- **Test Accuracy**: 84.02%
- **F1-Score**: 0.840
- **Training Samples**: 19,458 (after augmentation)
- **Features**: 48 engineered clinical markers
- **Classes**: 30 neurological disorder types

### Data Augmentation Strategy
1. **SMOTE** (Synthetic Minority Oversampling)
2. **Gaussian Noise Injection**
3. **Time-series Jittering**
4. **Feature Space Interpolation**
5. **Clinical Constraint Preservation**

### Feature Engineering Pipeline
- ⚡ **Band Power Ratios**: Alpha/Theta, Beta/Alpha, etc.
- 📈 **Relative Powers**: Normalized frequency contributions
- 🏥 **Clinical Indices**: DAR, DTABR, spectral entropy
- 👥 **Demographic Features**: Age-corrected patterns
- 😴 **Sleep State Adjustments**: Vigilance-aware features
- 📊 **Hjorth Parameters**: Activity, mobility, complexity

## 🎮 Using the Web Application

### Input Parameters

#### Demographics
- **Age**: 18-100 years
- **Sleep State**: Awake, Stage1, Stage2, Stage3, REM

#### EEG Band Powers (µV²)
- **Delta (0.5-4 Hz)**: Deep sleep waves (20-80 µV²)
- **Theta (4-8 Hz)**: Drowsiness patterns (15-50 µV²)  
- **Alpha (8-13 Hz)**: Relaxed awareness (20-60 µV²)
- **Beta (13-30 Hz)**: Active thinking (10-40 µV²)
- **Gamma (30-100 Hz)**: High cognition (5-25 µV²)

### Output Results
- 🎯 **Primary Prediction**: Most likely disorder + confidence
- 📊 **Top 5 Rankings**: Probability-ranked disorder list
- 📈 **Visualizations**: Interactive charts and distributions
- 📋 **Reference Data**: Normal EEG value ranges

## 🔬 Research Methodology

### Dataset Processing
1. **Raw EEG Data**: Multi-channel recordings from clinical settings
2. **Quality Control**: Artifact removal and signal validation
3. **Feature Extraction**: Clinical biomarker computation
4. **Augmentation**: Class balancing and synthetic generation
5. **Validation**: Medical expert review and cross-validation

### Model Development
1. **Baseline Models**: Logistic Regression, Random Forest, SVM
2. **Advanced Methods**: XGBoost, Neural Networks, Ensemble
3. **Hyperparameter Tuning**: Grid search with medical constraints
4. **Cross-Validation**: Stratified k-fold with temporal splits
5. **Clinical Validation**: Expert review and interpretation

## ⚕️ Medical Considerations

### ⚠️ Important Disclaimers
- **Research Use Only**: Not approved for clinical diagnosis
- **Educational Purpose**: For learning and demonstration
- **Expert Consultation Required**: Always involve medical professionals
- **No Treatment Decisions**: Never replace clinical judgment

### Clinical Validation
- Features based on established EEG literature
- Thresholds validated against clinical standards
- Age and sleep state corrections applied
- Artifact detection and handling protocols

## 📊 Results & Performance

### Model Metrics
```
Accuracy:     84.02%
Precision:    83.8%
Recall:       84.0%
F1-Score:     0.840
AUC-ROC:      0.923
```

### Top Features (by importance)
1. Alpha/Theta Power Ratio
2. Delta Relative Power
3. Age-Corrected Beta Activity
4. Spectral Entropy
5. Sleep-Adjusted Alpha Power

### Disorder Classification
Successfully identifies 30+ neurological conditions including:
- Epilepsy variants
- Sleep disorders  
- Cognitive impairments
- Neurodegenerative conditions

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8 or higher
- 8GB+ RAM (for model loading)
- Modern web browser

### Dependencies
```bash
pip install streamlit pandas numpy scikit-learn xgboost plotly joblib scipy
```

### Manual Installation
```bash
# Clone or download the project
cd EEG_Augmentation_Results

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install packages
pip install -r requirements.txt

# Test installation
python validate.py
```

## 🚨 Troubleshooting

### Common Issues

**Model Loading Errors**:
```bash
# Check model file
ls -la best_model_XGBoost.pkl
# Should be ~27MB
```

**Streamlit Issues**:
```bash
# Alternative launch methods
python -m streamlit run streamlit_app.py
streamlit run streamlit_app.py --server.port 8502
```

**Memory Errors**:
- Ensure 8GB+ RAM available
- Close other applications
- Try smaller batch predictions

**Package Conflicts**:
```bash
# Clean installation
pip uninstall -y streamlit xgboost
pip install --no-cache-dir -r requirements.txt
```

## 🔮 Future Enhancements

### Planned Features
- [ ] Real-time EEG streaming support
- [ ] Multi-channel spatial analysis
- [ ] Advanced artifact detection
- [ ] Integration with EEG devices
- [ ] Clinical reporting module

### Research Extensions
- [ ] Deep learning models (CNNs, RNNs)
- [ ] Federated learning for privacy
- [ ] Explainable AI features
- [ ] Multi-modal data fusion
- [ ] Longitudinal pattern analysis

## 📚 Documentation

### Key Files
- **Main Notebook**: [`new.ipynb`](new.ipynb) - Complete research pipeline
- **Results Report**: [`FINAL_PROJECT_RESULTS.md`](FINAL_PROJECT_RESULTS.md) - Detailed findings
- **Medical Analysis**: [`MEDICAL_IMPROVEMENT_REPORT.md`](MEDICAL_IMPROVEMENT_REPORT.md) - Clinical insights

### Academic References
- EEG feature engineering methodologies
- Machine learning in neuroscience literature
- Clinical EEG interpretation standards
- Medical AI ethics and safety protocols

## 🤝 Contributing

This is a research project. For questions or collaborations:
1. Review the methodology in the main notebook
2. Check existing documentation
3. Ensure medical ethics compliance
4. Follow data privacy regulations

## 📄 License & Ethics

- **Research License**: Educational and research use only
- **Medical Ethics**: Follows clinical research guidelines  
- **Data Privacy**: No patient data stored or transmitted
- **Safety First**: Multiple disclaimers and warnings implemented

## 🏆 Acknowledgments

- Clinical EEG datasets and validation
- Open-source machine learning community
- Medical AI research literature
- Streamlit team for the excellent framework

---

**⚠️ Medical Disclaimer**: This software is for research and educational purposes only. It is not intended for clinical diagnosis or treatment decisions. Always consult qualified healthcare professionals for medical advice.

**🧠 Built with**: Python, XGBoost, Streamlit, Plotly, and extensive clinical EEG research

**📅 Last Updated**: June 2025 | **🔢 Version**: 1.0.0
