import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression

# Charger le dataset
data = pd.read_csv("dataset.csv")

X = data[["note_cc", "note_tpe", "note_travaux_pratique", "note_examen"]]
y_class = data["resultat"].apply(lambda x: 1 if x == "VA" else 0)
y_reg = data["note_finale"]

# Split
X_train, _, y_class_train, _ = train_test_split(X, y_class, test_size=0.3, random_state=42)
X_train_reg, _, y_reg_train, _ = train_test_split(X, y_reg, test_size=0.3, random_state=42)

# Entraînement
model_class = LogisticRegression(max_iter=1000)
model_class.fit(X_train, y_class_train)

model_reg = LinearRegression()
model_reg.fit(X_train_reg, y_reg_train)

# Sauvegarde
with open("modele_classification.pkl", "wb") as f:
    pickle.dump(model_class, f)

with open("modele_regression.pkl", "wb") as f:
    pickle.dump(model_reg, f)

print("✅ Modèles sauvegardés avec succès")
