# 🧠 Digital Well-Being Classifier (KNN)

## 📋 Project Overview

A machine learning project that predicts digital well-being levels (**Balanced**, **Moderate**, **At Risk**) based on social media usage and lifestyle patterns using a **K-Nearest Neighbors (KNN)** classifier with **SMOTE** for handling class imbalance.

**Model Performance:** 68% accuracy on test data with balanced training using SMOTE oversampling.

> ⚠️ **Disclaimer**: This is an educational tool and not a medical diagnosis system.

---

## 🎯 Features

### Input Features (15 total):
- **Age**
- **Daily Screen Time** (hours)
- **Sleep Quality** (1-10 scale)
- **Stress Level** (1-10 scale)
- **Days Without Social Media**
- **Exercise Frequency** (per week)
- **Gender** (Female, Male, Other - One-Hot Encoded)
- **Social Media Platform** (Facebook, Instagram, LinkedIn, TikTok, X, YouTube - One-Hot Encoded)

### Target Classification:
| Happiness Index | Well-Being Category | Description |
|----------------|---------------------|-------------|
| 1–4            | **At Risk** 🔴       | Poor digital well-being, needs attention |
| 5–7            | **Moderate** 🟡      | Average well-being, room for improvement |
| 8–10           | **Balanced** 🟢      | Healthy digital habits |

### Key Improvements:
- ✅ **SMOTE Oversampling** - Handles severe class imbalance (1.4% At Risk samples)
- ✅ **Stratified Splitting** - Maintains class distribution in train/test sets
- ✅ **Feature Scaling** - StandardScaler for optimal KNN performance
- ✅ **Visualization** - Confusion matrix and evaluation charts
- ✅ **Interactive Web App** - Clean Streamlit interface with recommendations

---

## 📁 Project Structure

```
digital_wellbeing_knn/
├── data/
│   └── Mental_Health_and_Social_Media_Balance_Dataset_For_Ml_Project.csv
├── src/
│   ├── preprocessing.py          # Data loading, cleaning, SMOTE oversampling
│   ├── train_model.py            # KNN training with evaluation metrics
│   ├── evaluate_model.py         # Comprehensive model evaluation
│   ├── test_predictions.py       # Test different scenarios
│   ├── test_app_logic.py         # Unit tests for prediction logic
│   └── app.py                    # Streamlit web application
├── models/
│   ├── knn_model.pkl             # Trained KNN classifier
│   ├── scaler.pkl                # Feature scaler
│   ├── feature_columns.pkl       # Feature column names
│   ├── confusion_matrix.png      # Training confusion matrix
│   └── evaluation_report.png     # Evaluation visualizations
├── requirements.txt              # Python dependencies
├── README.md
└── venv/                         # Virtual environment
```

---

## 🚀 Setup

### 1. Create Virtual Environment

**For Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**For macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

**Required packages:**
- `pandas` - Data manipulation
- `scikit-learn==1.5.3` - Machine learning (KNN classifier)
- `imbalanced-learn` - SMOTE oversampling
- `streamlit` - Web application framework
- `joblib` - Model serialization
- `matplotlib` - Plotting
- `seaborn` - Statistical visualizations

---

## 💻 Usage

### 1️⃣ Train the Model

```bash
python src/train_model.py
```

**What it does:**
- Loads and preprocesses data (500 samples)
- Applies SMOTE to balance classes (6 → 289 "At Risk" samples)
- Trains KNN classifier with k=5 neighbors
- Evaluates on test set (100 samples)
- Saves model artifacts to `models/` folder
- Generates confusion matrix visualization

**Output:**
```
KNN Accuracy: 68.00%
✓ Confusion matrix saved to: models/confusion_matrix.png
✓ KNN model saved to: models/knn_model.pkl
```

---

### 2️⃣ Evaluate the Model

```bash
python src/evaluate_model.py
```

**What it does:**
- Comprehensive model evaluation
- Generates classification report
- Creates evaluation visualizations
- Shows class distribution analysis

**Output:**
- Detailed metrics (precision, recall, f1-score)
- Evaluation charts saved to `models/evaluation_report.png`

---

### 3️⃣ Test Predictions

```bash
python src/test_predictions.py
```

**What it does:**
- Tests model on 6 different scenarios
- Shows predictions for healthy, moderate, and at-risk profiles
- Useful for understanding model behavior

---

### 4️⃣ Run the Web Application

```bash
python -m streamlit run src/app.py
```

**Features:**
- 🎨 Clean, professional interface
- 📊 Input your lifestyle data
- 🔮 Get instant predictions with confidence levels
- 💡 Personalized recommendations based on results
- 📱 Responsive design

**Interface Inputs:**  
Age, Gender, Daily Screen Time, Sleep Quality, Stress Level, Days Without Social Media, Exercise Frequency, Social Media Platform

**Output:**  
- Predicted category: **Balanced** 🟢, **Moderate** 🟡, or **At Risk** 🔴
- Confidence levels for each category
- Personalized health recommendations

---

---

## 📊 Model Performance

### Dataset Statistics:
- **Total Samples:** 500 (after cleaning)
- **Training Set:** 400 samples (80%)
- **Test Set:** 100 samples (20%)

### Class Distribution (Original):
| Category | Count | Percentage |
|----------|-------|------------|
| Balanced | 362   | 72.4%      |
| Moderate | 131   | 26.2%      |
| At Risk  | 7     | 1.4%       |

### After SMOTE (Training Only):
| Category | Count |
|----------|-------|
| Balanced | 289   |
| Moderate | 289   |
| At Risk  | 289   |

### Results:
- **Overall Accuracy:** 68%
- **Balanced Class:** 84% precision, 70% recall
- **Moderate Class:** 44% precision, 65% recall
- **At Risk Class:** Limited performance (only 1 test sample)

---

## 🔬 Technical Details

### Why SMOTE?
The original dataset had severe class imbalance (only 1.4% "At Risk" samples). SMOTE (Synthetic Minority Over-sampling Technique) creates synthetic samples of the minority class, allowing the model to learn patterns from all categories equally.

### Why KNN?
K-Nearest Neighbors is ideal for this problem because:
- ✅ No complex training required
- ✅ Works well with balanced data
- ✅ Interpretable (finds similar user profiles)
- ✅ Good for small-to-medium datasets

### Model Pipeline:
1. **Data Cleaning** - Remove missing values, clean column names
2. **Feature Engineering** - One-hot encode categorical variables
3. **Train/Test Split** - Stratified 80/20 split
4. **Feature Scaling** - StandardScaler normalization
5. **SMOTE Oversampling** - Balance training data
6. **KNN Training** - k=5 neighbors
7. **Evaluation** - Comprehensive metrics and visualizations

---

## 📝 Key Learnings

### Challenges:
- **Class Imbalance:** Only 7 "At Risk" samples in 500 total
- **Limited Test Data:** Only 1 "At Risk" sample in test set
- **Real-world Distribution:** Test set kept imbalanced to reflect reality

### Solutions Implemented:
- ✅ SMOTE for balanced training
- ✅ Stratified splitting to preserve class ratios
- ✅ Comprehensive evaluation metrics
- ✅ Visualization for better understanding

### For Future Improvement:
- 📈 Collect more "At Risk" samples
- 🔄 Try ensemble methods (Random Forest, XGBoost)
- 🎯 Experiment with different k values
- 📊 Feature importance analysis
- 🧪 Cross-validation for robust evaluation

---

## 🎓 Educational Value

This project demonstrates:
- Machine learning classification workflow
- Handling imbalanced datasets with SMOTE
- Feature engineering and preprocessing
- Model evaluation and interpretation
- Building interactive ML applications
- Data visualization for presentations
- Real-world ML challenges and solutions

Perfect for:
- Computer Science students
- Data Science beginners
- ML project portfolios
- Academic presentations

---

## ⚖️ Ethics & Disclaimer

This project is for **educational purposes only** and does not replace professional mental health advice. 

**Important Notes:**
- Not a medical diagnosis tool
- Results should not be used for clinical decisions
- If you're struggling with mental health, consult qualified professionals
- Digital well-being is complex and multifaceted
- This model captures correlation, not causation

---

## 👨‍💻 Author

Created as an educational machine learning project demonstrating KNN classification with imbalanced data handling.

**Technologies:** Python, scikit-learn, imbalanced-learn, Streamlit, Pandas, Matplotlib, Seaborn

---

## 📄 License

This project is for educational purposes. Feel free to use and modify for learning.
