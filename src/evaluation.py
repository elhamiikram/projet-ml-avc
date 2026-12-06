"""Fonctions d'évaluation communes : métriques, choix du seuil, bootstrap."""
import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

SEED = 42


def best_f1_threshold(y, p):
    """Seuil qui maximise le F1 (choisi sur des prédictions hors échantillon
    du jeu d'entraînement, jamais sur le test)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = np.nanargmax(f1[:-1])
    return float(thr[i])


def metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    return {
        "ROC-AUC": roc_auc_score(y, p),
        "PR-AUC": average_precision_score(y, p),
        "F1": f1_score(y, yhat, zero_division=0),
        "Rappel": recall_score(y, yhat, zero_division=0),
        "Précision": precision_score(y, yhat, zero_division=0),
        "Bal. acc.": balanced_accuracy_score(y, yhat),
        "Brier": brier_score_loss(y, p),
        "Seuil": thr,
    }


def bootstrap_ci(y, p, fn, n_boot=1000, seed=SEED, alpha=0.05):
    """Intervalle de confiance percentile par bootstrap stratifié du jeu de test."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    p = np.asarray(p)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(n_boot):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        vals.append(fn(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)
