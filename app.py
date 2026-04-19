from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Charger les modèles
with open("modele_classification.pkl", "rb") as f:
    model_class = pickle.load(f)

with open("modele_regression.pkl", "rb") as f:
    model_reg = pickle.load(f)

@app.route("/")
def home():
    return render_template("Home.html")

@app.route("/form")
def form():
    return render_template("FormPredict.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Récupérer les valeurs du formulaire
    note_cc = float(request.form["note_cc"])
    note_tpe = float(request.form["note_tpe"])
    note_tp = float(request.form["note_tp"])
    note_exam = float(request.form["note_exam"])
    
    # Créer le tableau dans le même ordre que lors de l'entraînement
    # L'ordre doit être: note_cc, note_tpe, note_travaux_pratique, note_examen
    X = np.array([[note_cc, note_tpe, note_tp, note_exam]])
    
    # Faire les prédictions
    pred_class = model_class.predict(X)[0]
    pred_reg = model_reg.predict(X)[0]
    
    # Formater le résultat
    resultat_class = "VA" if pred_class == 1 else "NV"
    resultat_reg = round(pred_reg, 2)
    resultat = f"{resultat_class} | Note finale estimée : {resultat_reg}"
    
    return render_template("FormPredict.html", resultat=resultat)

if __name__ == "__main__":
    app.run(debug=True)