"""Chargement, nettoyage et prétraitement du jeu de données Stroke.

Toutes les étapes qui « apprennent » quelque chose sur les données (médiane pour
l'imputation, moyenne/écart-type pour la standardisation, modalités pour l'encodage)
sont faites dans un Pipeline scikit-learn ajusté uniquement sur le jeu
d'entraînement, pour éviter toute fuite d'information vers le jeu de test.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "stroke.csv"

TARGET = "stroke"
NUM = ["age", "avg_glucose_level", "bmi"]
BIN = ["hypertension", "heart_disease", "bmi_missing"]
CAT = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]


def load_raw(path=DATA):
    """Lit le CSV brut (les 'N/A' de bmi deviennent NaN)."""
    return pd.read_csv(path, na_values=["N/A"])


def clean(df):
    """Nettoyage indépendant du découpage train/test (pas de statistique apprise).

    - suppression de l'identifiant (aucune information prédictive) ;
    - suppression de l'unique patient de genre 'Other' (modalité impossible à
      apprendre ni à évaluer avec un seul exemple) ;
    - regroupement de 'Never_worked' et 'children' (voir ci-dessous) ;
    - indicateur de valeur manquante pour bmi (le fait que l'IMC n'ait pas été
      mesuré est lui-même lié à la cible, voir l'analyse exploratoire).
    """
    d = df.drop(columns=["id"]).copy()
    d = d[d["gender"] != "Other"].reset_index(drop=True)
    # 'Never_worked' : 22 adolescents (13-23 ans) et aucun AVC -> séparation
    # quasi complète dans la logistique (coefficient -> -inf, l'EMV n'existe pas).
    # On les regroupe avec 'children' dans une modalité « ne travaille pas ».
    d["work_type"] = d["work_type"].replace({"Never_worked": "not_working",
                                             "children": "not_working"})
    d["bmi_missing"] = d["bmi"].isna().astype(int)
    return d


def split(d, test_size=0.2, seed=SEED):
    """Découpage stratifié (même proportion d'AVC dans train et test)."""
    X = d.drop(columns=[TARGET])
    y = d[TARGET].astype(int)
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def make_preprocessor(scale=True, drop_first=False):
    """ColumnTransformer : imputation médiane + standardisation des variables
    numériques, passage tel quel des binaires, one-hot des catégorielles.

    drop_first=True est utilisé pour les modèles statistiques non régularisés
    (sinon les indicatrices sont parfaitement colinéaires avec la constante).
    """
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    ohe = OneHotEncoder(drop="first" if drop_first else None,
                        handle_unknown="ignore" if not drop_first else "error",
                        sparse_output=False)
    return ColumnTransformer(
        [("num", Pipeline(num_steps), NUM),
         ("bin", "passthrough", BIN),
         ("cat", ohe, CAT)],
        verbose_feature_names_out=False,
    )


def design_matrix(X_train, X_other=None, drop_first=True):
    """Matrice de conception (DataFrame) pour statsmodels / implémentations
    from scratch : préprocesseur ajusté sur X_train seulement."""
    pre = make_preprocessor(scale=True, drop_first=drop_first).fit(X_train)
    cols = list(pre.get_feature_names_out())
    Xt = pd.DataFrame(pre.transform(X_train), columns=cols, index=X_train.index)
    if X_other is None:
        return Xt, pre
    Xo = pd.DataFrame(pre.transform(X_other), columns=cols, index=X_other.index)
    return Xt, Xo, pre
