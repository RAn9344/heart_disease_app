# ❤️ HeartCare AI - Heart Disease Prediction App

## 🚀 How to Run

### Step 1: Install Dependencies
```bash
pip install flask scikit-learn pandas numpy
```

### Step 2: Train the Model (Run once)
```bash
python train_model.py
```
This creates `model/` folder with saved model files.

### Step 3: Run the Flask App
```bash
python app.py
```

### Step 4: Open in Browser
```
http://localhost:5000
```

---

## 📁 Project Structure
```
heart_disease_app/
├── app.py                  ← Main Flask application
├── train_model.py          ← Train & save ML model
├── heart.csv               ← Dataset
├── requirements.txt        ← Dependencies
├── model/
│   ├── logistic_model.pkl  ← Trained model
│   ├── scaler.pkl          ← Feature scaler
│   └── label_encoders.pkl  ← Encoders
└── templates/
    ├── base.html           ← Base layout
    ├── home.html           ← Landing page
    ├── index.html          ← Project info
    ├── about.html          ← About page
    ├── register.html       ← Sign up
    ├── login.html          ← Sign in
    └── predict.html        ← Prediction form
```

## 🤖 Model Info
- **Algorithm:** Logistic Regression
- **Dataset:** 1025 records, 13 features
- **Accuracy:** ~79.51%
- **Train/Test Split:** 80% / 20%

## ⚠️ Disclaimer
For educational purposes only. Always consult a qualified doctor.
