# -*- coding: utf-8 -*-
"""
Created on Fri Nov 28 18:35:38 2025

@author: WINDOWS 11
"""


"""
Created on Wed Nov 19 16:12:13 2025

@author: WINDOWS 11

"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error, r2_score


# 1. Charger le dataset
data = pd.read_csv("dataset.csv")
data.info()

# 2. Vérifier les premières lignes
print(data.head())

# 3. Préparer les features (X)
X = data[["note_cc", "note_tpe", "note_travaux_pratique", "note_examen"]]

# Cible classification (VA/NV)
y_class = data["resultat"].apply(lambda x: 1 if x == "VA" else 0)

# Cible régression (note finale)
y_reg = data["note_finale"]

# 4. Séparer en jeu d'entraînement et de test
X_train, X_test, y_class_train, y_class_test = train_test_split(
    X, y_class, test_size=0.3, random_state=42
)

X_train_reg, X_test_reg, y_reg_train, y_reg_test = train_test_split(
    X, y_reg, test_size=0.3, random_state=42
)

# -------------------------------
# 5. Modèle classification (Logistic Regression)
# -------------------------------
log_model = LogisticRegression()
log_model.fit(X_train, y_class_train)


# Évaluation classification
y_class_pred = log_model.predict(X_test)
print("=== Classification (VA/NV) ===")
print("Matrice de confusion :")
print(confusion_matrix(y_class_test, y_class_pred))
print("\nRapport de classification :")
print(classification_report(y_class_test, y_class_pred))

# Exemple de prédiction classification
exemple = np.array([[12, 0, 17, 18]])
prediction_class = log_model.predict(exemple)[0]
print("Résultat prédiction (1=VA, 0=NV) :", prediction_class)

# --------------k-----------------
# 6. Modèle régression (Linear Regression)
# -------------------------------
lin_model = LinearRegression()
lin_model.fit(X_train_reg, y_reg_train)

# Évaluation régression
y_reg_pred = lin_model.predict(X_test_reg)
print("\n=== Régression (Note finale) ===")
print("Erreur quadratique moyenne (MSE) :", mean_squared_error(y_reg_test, y_reg_pred))
print("Coefficient de détermination (R²) :", r2_score(y_reg_test, y_reg_pred))

# Exemple de prédiction régression
prediction_reg = lin_model.predict(exemple)[0]
print("Note finale prédite :", round(prediction_reg, 2))

app = Flask(__name__)

# Chargez vos modèles
with open('modele_classification.pkl', 'rb') as f:
    log_model = pickle.load(f)

with open('modele_regression.pkl', 'rb') as f:
    lin_model = pickle.load(f)

@app.route('/predict/classification', methods=['POST'])
def predict_classification():
    data = request.get_json(force=True)
    features = data['features']
    prediction = log_model.predict([features])[0]
    return jsonify({'prediction': prediction})

@app.route('/predict/regression', methods=['POST'])
def predict_regression():
    data = request.get_json(force=True)
    features = data['features']
    prediction = lin_model.predict([features])[0]
    return jsonify({'prediction': prediction})

if __name__ == '__main__':
    app.run(debug=True)