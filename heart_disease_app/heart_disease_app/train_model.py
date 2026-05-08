import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import os

# Load dataset
df = pd.read_csv('heart.csv')
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# Encode categorical columns
label_encoders = {}
categorical_cols = ['sex', 'chest_pain_type', 'fasting_blood_sugar', 'rest_ecg',
                    'exercise_induced_angina', 'slope', 'vessels_colored_by_flourosopy', 'thalassemia']

df_encoded = df.copy()
for col in categorical_cols:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# Features and target
feature_cols = ['age', 'sex', 'chest_pain_type', 'resting_blood_pressure', 'cholestoral',
                'fasting_blood_sugar', 'rest_ecg', 'Max_heart_rate', 'exercise_induced_angina',
                'oldpeak', 'slope', 'vessels_colored_by_flourosopy', 'thalassemia']

X = df_encoded[feature_cols]
y = df_encoded['target']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Logistic Regression
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model, scaler, encoders
os.makedirs('model', exist_ok=True)
with open('model/logistic_model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('model/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open('model/label_encoders.pkl', 'wb') as f:
    pickle.dump(label_encoders, f)

print("\n✅ Model, Scaler, and Encoders saved to model/ folder!")
print(f"Model Accuracy: {accuracy * 100:.2f}%")
