"""Implémentations « from scratch » (NumPy uniquement, aucune librairie de ML).

- Régression linéaire par moindres carrés :
    * solution analytique (équations normales résolues par décomposition QR) ;
    * descente de gradient sur l'erreur quadratique moyenne.
- Régression logistique par maximum de vraisemblance :
    * descente de gradient (taux d'apprentissage fixe) ;
    * Newton-Raphson (IRLS), avec option de pénalité L2.

Chaque solveur renvoie l'historique de la fonction de coût pour étudier la
convergence.
"""
import time

import numpy as np


def add_intercept(X):
    X = np.asarray(X, dtype=float)
    return np.hstack([np.ones((X.shape[0], 1)), X])


# ----------------------------------------------------------------------------
# Régression linéaire
# ----------------------------------------------------------------------------
class LinearRegressionScratch:
    """Moindres carrés ordinaires.

    method="qr" : on résout X^T X b = X^T y via X = QR, soit R b = Q^T y.
                  Plus stable numériquement que d'inverser X^T X (le
                  conditionnement de X^T X est le carré de celui de X).
    method="gd" : descente de gradient sur J(b) = 1/(2n) ||y - Xb||^2,
                  gradient = -1/n X^T (y - Xb).
    """

    def __init__(self, method="qr", lr=0.1, n_iter=5000, tol=1e-10):
        self.method, self.lr, self.n_iter, self.tol = method, lr, n_iter, tol

    def fit(self, X, y):
        Xb = add_intercept(X)
        y = np.asarray(y, dtype=float)
        n, p = Xb.shape
        t0 = time.perf_counter()
        self.history_ = []
        if self.method == "qr":
            Q, R = np.linalg.qr(Xb)                     # O(n p^2)
            self.coef_ = np.linalg.solve(R, Q.T @ y)    # triangulaire, O(p^2)
            self.history_.append(self._cost(Xb, y))
            self.n_iter_ = 1
        else:
            b = np.zeros(p)
            for it in range(self.n_iter):              # O(n p) par itération
                r = y - Xb @ b
                grad = -(Xb.T @ r) / n
                b -= self.lr * grad
                self.history_.append(0.5 * np.mean(r ** 2))
                if it > 0 and abs(self.history_[-2] - self.history_[-1]) < self.tol:
                    break
            self.coef_ = b
            self.n_iter_ = it + 1
        self.time_ = time.perf_counter() - t0
        resid = y - Xb @ self.coef_
        self.sigma2_ = resid @ resid / (n - p)
        # erreurs standard : sigma^2 (X^T X)^{-1} = sigma^2 R^{-1} R^{-T}
        _, R = np.linalg.qr(Xb)
        Rinv = np.linalg.inv(R)
        self.se_ = np.sqrt(np.diag(self.sigma2_ * Rinv @ Rinv.T))
        return self

    @staticmethod
    def _cost(Xb, y):
        b = np.linalg.lstsq(Xb, y, rcond=None)[0]
        return 0.5 * np.mean((y - Xb @ b) ** 2)

    def predict(self, X):
        return add_intercept(X) @ self.coef_


# ----------------------------------------------------------------------------
# Régression logistique
# ----------------------------------------------------------------------------
def sigmoid(z):
    # version numériquement stable (évite exp d'un grand nombre positif)
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def neg_log_likelihood(b, Xb, y, l2=0.0):
    """-log L(b) / n, calculée avec log(1+exp(z)) stable (logaddexp)."""
    z = Xb @ b
    nll = np.mean(np.logaddexp(0.0, z) - y * z)
    return nll + 0.5 * l2 * np.sum(b[1:] ** 2) / len(y)


class LogisticRegressionScratch:
    """Maximum de vraisemblance pour P(Y=1|x) = sigmoid(x^T b).

    solver="gd"     : b <- b - lr * grad,  grad = X^T (p - y) / n
    solver="newton" : b <- b - H^{-1} grad, H = X^T W X / n, W = diag(p(1-p))
                      (équivalent à IRLS ; convergence quadratique)
    l2              : pénalité ridge sur les coefficients (pas sur la constante)
    sample_weight   : poids par observation (pour compenser le déséquilibre)
    """

    def __init__(self, solver="newton", lr=0.5, n_iter=10000, tol=1e-8, l2=0.0):
        self.solver, self.lr, self.n_iter, self.tol, self.l2 = solver, lr, n_iter, tol, l2

    def fit(self, X, y, sample_weight=None):
        Xb = add_intercept(X)
        y = np.asarray(y, dtype=float)
        n, p = Xb.shape
        w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, float)
        w = w * n / w.sum()
        b = np.zeros(p)
        pen = np.r_[0.0, np.ones(p - 1)] * self.l2
        self.history_ = []
        self.grad_norm_ = []
        t0 = time.perf_counter()
        for it in range(self.n_iter):
            z = Xb @ b
            pr = sigmoid(z)
            grad = (Xb.T @ (w * (pr - y)) + pen * b) / n
            loss = np.mean(w * (np.logaddexp(0.0, z) - y * z)) + 0.5 * np.sum(pen * b ** 2) / n
            self.history_.append(loss)
            self.grad_norm_.append(np.linalg.norm(grad))
            if self.grad_norm_[-1] < self.tol:
                break
            if self.solver == "newton":
                W = w * pr * (1 - pr)
                H = (Xb.T * W) @ Xb / n + np.diag(pen) / n   # O(n p^2)
                step = np.linalg.solve(H, grad)               # O(p^3)
                b -= step
            else:
                b -= self.lr * grad                           # O(n p)
            if not np.all(np.isfinite(b)):
                self.diverged_ = True
                break
        self.coef_ = b
        self.n_iter_ = it + 1
        self.time_ = time.perf_counter() - t0
        # matrice de covariance asymptotique = inverse de l'information de Fisher
        pr = sigmoid(Xb @ b)
        H = (Xb.T * (pr * (1 - pr))) @ Xb + np.diag(pen)
        try:
            self.cov_ = np.linalg.inv(H)
            self.se_ = np.sqrt(np.diag(self.cov_))
        except np.linalg.LinAlgError:
            self.se_ = np.full(p, np.nan)
        self.cond_ = np.linalg.cond(H)
        return self

    def predict_proba(self, X):
        return sigmoid(add_intercept(X) @ self.coef_)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


# ----------------------------------------------------------------------------
# Métriques recodées (pour vérifier sans librairie)
# ----------------------------------------------------------------------------
def roc_auc_scratch(y, s):
    """AUC = probabilité qu'un positif ait un score > un négatif (Mann-Whitney),
    calculée par les rangs moyens (gestion des ex aequo)."""
    y = np.asarray(y)
    s = np.asarray(s)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1 = y.sum()
    n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
