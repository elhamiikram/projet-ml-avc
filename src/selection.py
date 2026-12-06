"""Sélection de variables pas à pas (forward, backward, stepwise) pour la
régression logistique, guidée par un critère d'information (AIC ou BIC).

Les variables catégorielles sont traitées par blocs : toutes les indicatrices
d'une même variable d'origine entrent ou sortent ensemble.
"""
import warnings

import numpy as np
import statsmodels.api as sm


def _fit(X, y, cols):
    Xc = sm.add_constant(X[cols], has_constant="add") if cols else np.ones((len(y), 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sm.Logit(y, Xc).fit(disp=0, maxiter=200)


def _crit(res, criterion):
    return res.aic if criterion == "aic" else res.bic


def _cols(groups, chosen):
    return [c for g in chosen for c in groups[g]]


def stepwise(X, y, groups, direction="forward", criterion="bic", verbose=False):
    """groups : dict {nom de variable d'origine: [colonnes de X]}.

    direction : "forward"  (part du modèle vide, ajoute),
                "backward" (part du modèle complet, retire),
                "both"     (forward avec possibilité de retirer à chaque pas).
    Retourne (variables retenues, historique [(étape, variable, critère)]).
    """
    names = list(groups)
    chosen = [] if direction in ("forward", "both") else names.copy()
    best = _crit(_fit(X, y, _cols(groups, chosen)), criterion)
    history = [("départ", "-", best)]
    improved = True
    while improved:
        improved = False
        moves = []
        if direction in ("forward", "both"):
            for g in names:
                if g not in chosen:
                    c = _crit(_fit(X, y, _cols(groups, chosen + [g])), criterion)
                    moves.append((c, "+", g))
        if direction in ("backward", "both"):
            for g in chosen:
                rest = [h for h in chosen if h != g]
                c = _crit(_fit(X, y, _cols(groups, rest)), criterion)
                moves.append((c, "-", g))
        if not moves:
            break
        c, sign, g = min(moves)
        if c < best - 1e-9:
            best = c
            chosen = chosen + [g] if sign == "+" else [h for h in chosen if h != g]
            history.append((sign, g, c))
            improved = True
            if verbose:
                print(sign, g, round(c, 2))
    return chosen, history
