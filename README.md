# Prédiction du risque d'AVC — Projet d'apprentissage automatique

**Ikram EL HAMI · Khadija IDRISSI · Hatim EL MOUJAREB** — ING3, EPISEN (UPEC)
Module Apprentissage Automatique — Fatima MASLOUHI

Démarche complète de data science sur le *Stroke Prediction Dataset* (5 110 patients) :
analyse exploratoire, régression logistique de référence, implémentations from scratch
(moindres carrés, maximum de vraisemblance par descente de gradient et Newton-Raphson),
sélection de variables et régularisation, modèles avancés (Random Forest, LightGBM, SVM, k-NN),
évaluation sur un jeu de test indépendant et analyse critique.

## Organisation

```
data/stroke.csv              jeu de données (source : Kaggle, fedesoriano)
src/prep.py                  chargement, nettoyage, découpage train/test, prétraitement
src/scratch.py               régression linéaire et logistique from scratch (NumPy uniquement)
src/selection.py             sélection forward / backward / stepwise (AIC, BIC)
src/evaluation.py            métriques, choix du seuil, intervalles de confiance bootstrap
notebook_src.py              code complet du projet (cellules « # %% »)
projet_avc.ipynb             le même code en notebook, déjà exécuté
figures/                     figures du rapport (régénérées à chaque exécution)
results/                     tableaux et chiffres clés (results.json)
tools/build_notebook.py      convertit notebook_src.py en notebook
```

## Reproduire les résultats

```bash
pip install -r requirements.txt
python notebook_src.py            # ~20 min sur un portable : régénère figures/ et results/
# ou bien
jupyter notebook projet_avc.ipynb # puis « Run All »
```

Sur **Google Colab** : `!git clone <lien du dépôt>`, `%cd <dossier>`, `!pip install -r requirements.txt`,
puis ouvrir `projet_avc.ipynb` et lancer toutes les cellules.

Toutes les étapes aléatoires utilisent la graine `SEED = 42` : deux exécutions donnent les mêmes chiffres.
Le jeu de test (20 %, stratifié) est séparé au début et n'est utilisé qu'à la partie 7.

## Données

Variables : `gender`, `age`, `hypertension`, `heart_disease`, `ever_married`, `work_type`,
`Residence_type`, `avg_glucose_level`, `bmi`, `smoking_status` ; cible `stroke` (≈ 4,9 % de positifs).
Source : https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset
(copie utilisée : https://raw.githubusercontent.com/reinpmomz/Data_sets/main/Data/healthcare-dataset-stroke-data.csv,
SHA-256 `644d473b05d2797006bd94865e4f8bb057f0c721617911613c82c8fcfc707420`).
