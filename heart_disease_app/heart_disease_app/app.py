from flask import Flask, render_template, request, redirect, url_for, session, flash
import pickle
import numpy as np

app = Flask(__name__)
app.secret_key = 'heart_disease_secret_key_2024'

with open('model/logistic_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('model/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

users = {}

def encode_input(data):
    sex_map = {'Male': 0, 'Female': 1}
    chest_map = {'Asymptomatic': 0, 'Atypical angina': 1, 'Non-anginal pain': 2, 'Typical angina': 3}
    fbs_map = {'Greater than 120 mg/ml': 0, 'Lower than 120 mg/ml': 1}
    ecg_map = {'Left ventricular hypertrophy': 0, 'Normal': 1, 'ST-T wave abnormality': 2}
    angina_map = {'No': 0, 'Yes': 1}
    slope_map = {'Downsloping': 0, 'Flat': 1, 'Upsloping': 2}
    vessels_map = {'Four': 0, 'One': 1, 'Three': 2, 'Two': 3, 'Zero': 4}
    thal_map = {'Fixed Defect': 0, 'No': 1, 'Normal': 2, 'Reversable Defect': 3}

    features = [
        int(data['age']),
        sex_map[data['sex']],
        chest_map[data['chest_pain_type']],
        int(data['resting_blood_pressure']),
        int(data['cholestoral']),
        fbs_map[data['fasting_blood_sugar']],
        ecg_map[data['rest_ecg']],
        int(data['Max_heart_rate']),
        angina_map[data['exercise_induced_angina']],
        float(data['oldpeak']),
        slope_map[data['slope']],
        vessels_map[data['vessels_colored_by_flourosopy']],
        thal_map[data['thalassemia']],
    ]
    return features

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/index')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        confirm = request.form['confirm_password']
        email = request.form['email']
        if username in users:
            flash('Username already exists!', 'danger')
        elif password != confirm:
            flash('Passwords do not match!', 'danger')
        else:
            users[username] = {'password': password, 'email': email}
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username in users and users[username]['password'] == password:
            session['user'] = username
            flash(f'Welcome back, {username}!', 'success')
            return redirect(url_for('predict'))
        else:
            flash('Invalid username or password!', 'danger')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('user', None)
    flash('Logged out successfully!', 'info')
    return redirect(url_for('home'))

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if 'user' not in session:
        flash('Please login to use the prediction tool!', 'warning')
        return redirect(url_for('login'))
    result = None
    probability = None
    risk_level = None
    if request.method == 'POST':
        try:
            data = request.form.to_dict()
            features = encode_input(data)
            features_scaled = scaler.transform([features])
            prediction = model.predict(features_scaled)[0]
            prob = model.predict_proba(features_scaled)[0]
            probability = round(prob[1] * 100, 2)
            if prediction == 1:
                result = 'Heart Disease Detected'
                risk_level = 'High Risk' if probability >= 75 else 'Moderate Risk'
            else:
                result = 'No Heart Disease'
                risk_level = 'Low Risk'
        except Exception as e:
            flash(f'Error: {str(e)}', 'danger')
    return render_template('predict.html', result=result, probability=probability, risk_level=risk_level)

if __name__ == '__main__':
    app.run(debug=True)
