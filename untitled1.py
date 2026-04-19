# -*- coding: utf-8 -*-
"""
Created on Wed Dec 17 19:43:35 2025

@author: Kazes
"""

import pandas as pd
import numpy as np

# Fixer une graine aléatoire pour reproductibilité
np.random.seed(42)

# Nombre d'éléments
n = 1500

# Générer des notes aléatoires entre 0 et 20
note_cc = np.random.uniform(0, 20, n).round(2)
note_tpe = np.random.uniform(0, 20, n).round(2)
note_travaux_pratique = np.random.uniform(0, 20, n).round(2)
note_examen = np.random.uniform(0, 20, n).round(2)

# Calculer la note finale selon la formule donnée
note_finale = (note_cc * 0.2 +
               note_travaux_pratique * 0.1 +
               note_tpe * 0.1 +
               note_examen * 0.6).round(2)

# Ajouter la colonne résultat (VA si >=10, NV sinon)
resultat = np.where(note_finale >= 10, "VA", "NV")

# Créer le DataFrame
df = pd.DataFrame({
    "note_cc": note_cc,
    "note_tpe": note_tpe,
    "note_travaux_pratique": note_travaux_pratique,
    "note_examen": note_examen,
    "note_finale": note_finale,
    "resultat": resultat
})

# Sauvegarder en CSV
df.to_csv("dataset.csv", index=False)

print("Dataset généré et sauvegardé sous 'dataset.csv'")
print(df.head())