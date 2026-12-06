# %% [markdown]
# # Projet d'apprentissage automatique — Prédiction du risque d'AVC
#
# **Ikram EL HAMI · Khadija IDRISSI · Hatim EL MOUJAREB** — ING3, EPISEN
#
# Ce notebook reproduit **tous** les résultats du rapport : il lit `data/stroke.csv`,
# enregistre les figures dans `figures/` et les chiffres clés dans `results/`.
# Graine aléatoire fixée (`SEED = 42`) : deux exécutions donnent les mêmes résultats.
#
# Plan (identique au sujet) :
# 1. Données · 2. Analyse exploratoire · 3. Modèle statistique de référence ·
# 4. Implémentation from scratch · 5. Sélection de modèle et régularisation ·
# 6. Modèles de ML avancés · 7. Évaluation expérimentale · 8. Interprétabilité et limites

# %%
import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib
try:
    get_ipython  # dans Jupyter / Colab : affichage des figures dans le notebook
    IN_NB = True
except NameError:
    matplotlib.use("Agg")  # en script : figures seulement enregistrées
    IN_NB = False
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy import stats

ROOT = Path.cwd()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from src import prep, scratch, selection, evaluation as ev

SEED = 42
np.random.seed(SEED)
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
RES = ROOT / "results"; RES.mkdir(exist_ok=True)
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=0.95)
R = {}          # tous les chiffres clés, sauvegardés à la fin dans results/results.json

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.show() if IN_NB else plt.close()

# %% [markdown]
# ## 1. Collecte et compréhension des données
#
# *Stroke Prediction Dataset* (Kaggle, fedesoriano) : 5 110 patients, une ligne par patient.
# Cible **Y = `stroke`** (1 = a déjà eu un AVC). 10 variables explicatives dont 5 non numériques.

# %%
raw = prep.load_raw()
print(raw.shape)
display_cols = raw.dtypes.to_frame("type")
display_cols["manquants"] = raw.isna().sum()
display_cols["modalités / valeurs distinctes"] = raw.nunique()
print(display_cols)
print(raw["stroke"].value_counts())
R["n_raw"] = int(len(raw))
R["n_pos_raw"] = int(raw.stroke.sum())
R["bmi_missing"] = int(raw.bmi.isna().sum())
R["gender_other"] = int((raw.gender == "Other").sum())
wt = raw.groupby("work_type")["stroke"].agg(["sum", "size"])
print(wt)
R["never_worked"] = [int(wt.loc["Never_worked", "size"]), int(wt.loc["Never_worked", "sum"])]
R["children"] = [int(wt.loc["children", "size"]), int(wt.loc["children", "sum"])]

# %%
# Pourquoi regrouper 'Never_worked' avec 'children' : sans regroupement, la logistique
# ne converge pas (aucun AVC dans cette modalité -> séparation quasi complète)
d_nogroup = raw.drop(columns=["id"]).query("gender != 'Other'").copy()
d_nogroup["bmi_missing"] = d_nogroup.bmi.isna().astype(int)
Xa, Xb_, ya, yb_ = prep.split(d_nogroup)
Xa_m, _ = prep.design_matrix(Xa, drop_first=True)
r_sep = sm.Logit(ya.values, sm.add_constant(Xa_m)).fit(disp=0, maxiter=100)
R["sep_converged"] = bool(r_sep.mle_retvals["converged"])
R["sep_coef"] = float(r_sep.params["work_type_Never_worked"]); R["sep_se"] = float(r_sep.bse["work_type_Never_worked"])
print("convergé :", R["sep_converged"], " coef Never_worked :", R["sep_coef"], " erreur standard :", R["sep_se"])

# %% [markdown]
# Problèmes identifiés dès maintenant :
# * **valeurs manquantes** : `bmi` (201 « N/A ») ; `smoking_status = Unknown` est une
#   valeur manquante déguisée (1 544 patients) ;
# * **déséquilibre de classes** : 4,9 % d'AVC seulement ;
# * **modalités rares** : un seul patient `gender = Other` (supprimé), 22 `Never_worked`
#   sans aucun AVC (regroupés avec `children`, voir la cellule suivante) ;
# * colinéarité probable entre `age`, `ever_married` et `work_type = children`.

# %%
d = prep.clean(raw)
rate_missing = d.groupby("bmi_missing")["stroke"].mean()
print("Taux d'AVC selon que bmi est manquant ou non :\n", rate_missing)
R["stroke_rate_bmi_missing"] = float(rate_missing[1])
R["stroke_rate_bmi_present"] = float(rate_missing[0])
ct = pd.crosstab(d.bmi_missing, d.stroke)
chi2, p_mnar, *_ = stats.chi2_contingency(ct)
R["p_bmi_missing"] = float(p_mnar)
print("Test du chi2 manquant / AVC : p =", p_mnar)
X_train, X_test, y_train, y_test = prep.split(d)
R["n_clean"] = int(len(d)); R["n_train"] = int(len(X_train)); R["n_test"] = int(len(X_test))
R["pos_train"] = int(y_train.sum()); R["pos_test"] = int(y_test.sum())
R["prevalence"] = float(d.stroke.mean())
print(len(X_train), len(X_test), y_train.sum(), y_test.sum())

# %% [markdown]
# Les patients dont l'IMC n'a pas été mesuré ont un taux d'AVC environ 4 fois plus élevé :
# la donnée n'est **pas manquante au hasard** (MNAR/MAR). On impute donc par la médiane
# (calculée sur le train uniquement) **et** on garde un indicateur `bmi_missing`.
#
# Découpage **train 80 % / test 20 % stratifié** fait ici une fois pour toutes ;
# le test n'est utilisé qu'à la partie 7.

# %% [markdown]
# ## 2. Analyse exploratoire avancée (sur le jeu d'entraînement)

# %%
tr = X_train.copy(); tr["stroke"] = y_train.values
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for a, c in zip(ax, prep.NUM):
    sns.histplot(data=tr, x=c, hue="stroke", stat="density", common_norm=False,
                 bins=40, ax=a, palette=["#4C72B0", "#C44E52"])
    a.set_title(c)
savefig("eda_num_hist")

skew = tr[prep.NUM].skew()
R["skew"] = {k: float(v) for k, v in skew.items()}
print(tr[prep.NUM].describe().T)
print("asymétrie :", skew.round(2).to_dict())

# %%
cats = prep.CAT + ["hypertension", "heart_disease", "bmi_missing"]
fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
for a, c in zip(axes.ravel(), cats):
    g = tr.groupby(c)["stroke"].agg(["mean", "size"]).reset_index()
    sns.barplot(data=g, x=c, y="mean", ax=a, color="#4C72B0")
    a.set_ylabel("taux d'AVC"); a.set_title(c)
    a.tick_params(axis="x", rotation=30)
    for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
        a.text(i, m, f"n={n}", ha="center", va="bottom", fontsize=7)
savefig("eda_cat_rates")

# %%
# Âge : courbe de risque (relation fortement non linéaire)
bins = pd.cut(tr.age, bins=[0, 20, 30, 40, 50, 60, 70, 82])
age_rate = tr.groupby(bins, observed=True)["stroke"].mean()
print(age_rate)
R["age_rate"] = {str(k): float(v) for k, v in age_rate.items()}
plt.figure(figsize=(5.5, 3.4))
age_rate.plot(marker="o"); plt.ylabel("taux d'AVC"); plt.xlabel("tranche d'âge")
plt.xticks(rotation=30)
savefig("eda_age_rate")

# %% [markdown]
# ### Corrélations linéaires et non linéaires

# %%
num_bin = tr[prep.NUM + ["hypertension", "heart_disease", "bmi_missing", "stroke"]].copy()
num_bin["bmi"] = num_bin["bmi"].fillna(X_train["bmi"].median())
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
pear = num_bin.corr(method="pearson"); spear = num_bin.corr(method="spearman")
sns.heatmap(pear, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax[0]); ax[0].set_title("Pearson (linéaire)")
sns.heatmap(spear, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax[1]); ax[1].set_title("Spearman (monotone)")
savefig("eda_corr")
R["pearson_age_stroke"] = float(pear.loc["age", "stroke"])
R["spearman_age_stroke"] = float(spear.loc["age", "stroke"])

# %%
def cramers_v(x, y):
    ct = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(ct, correction=False)[0]
    n = ct.values.sum(); r, k = ct.shape
    return np.sqrt(chi2 / (n * (min(r, k) - 1)))

cat_all = prep.CAT + ["hypertension", "heart_disease", "stroke"]
cv = pd.DataFrame([[cramers_v(tr[a], tr[b]) for b in cat_all] for a in cat_all],
                  index=cat_all, columns=cat_all)
plt.figure(figsize=(7, 5.6))
sns.heatmap(cv, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1)
plt.title("V de Cramér (variables qualitatives)")
savefig("eda_cramer")
R["cramer_married_work"] = float(cv.loc["ever_married", "work_type"])

# %%
from sklearn.feature_selection import mutual_info_classif
Xd, pre_full = prep.design_matrix(X_train, drop_first=False)
mi = pd.Series(mutual_info_classif(Xd, y_train, random_state=SEED,
               discrete_features=[c not in prep.NUM for c in Xd.columns]), index=Xd.columns).sort_values()
plt.figure(figsize=(6, 5)); mi.plot.barh(color="#55A868")
plt.title("Information mutuelle avec la cible (dépendance non linéaire)")
savefig("eda_mi")
R["mi_top"] = {k: float(v) for k, v in mi.sort_values(ascending=False).head(6).items()}
print(mi.sort_values(ascending=False).head(8))

# %%
from statsmodels.stats.outliers_influence import variance_inflation_factor
Xv, _ = prep.design_matrix(X_train, drop_first=True)
Xv_c = sm.add_constant(Xv)
vif = pd.Series([variance_inflation_factor(Xv_c.values, i) for i in range(1, Xv_c.shape[1])],
                index=Xv.columns).sort_values(ascending=False)
print(vif.round(2))
R["vif"] = {k: float(v) for k, v in vif.items()}

# %% [markdown]
# ### ACP

# %%
from sklearn.decomposition import PCA
pca = PCA(random_state=SEED).fit(Xd)
Z = pca.transform(Xd)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
ax[0].plot(np.arange(1, len(pca.explained_variance_ratio_) + 1),
           np.cumsum(pca.explained_variance_ratio_), marker="o")
ax[0].set_xlabel("nombre de composantes"); ax[0].set_ylabel("variance expliquée cumulée")
ax[0].axhline(0.8, ls="--", c="gray")
idx0 = np.where(y_train.values == 0)[0]; idx1 = np.where(y_train.values == 1)[0]
ax[1].scatter(Z[idx0, 0], Z[idx0, 1], s=4, alpha=0.3, label="pas d'AVC")
ax[1].scatter(Z[idx1, 0], Z[idx1, 1], s=10, alpha=0.8, c="#C44E52", label="AVC")
ax[1].set_xlabel("CP1"); ax[1].set_ylabel("CP2"); ax[1].legend()
savefig("eda_pca")
R["pca_var_2"] = float(pca.explained_variance_ratio_[:2].sum())
R["pca_n80"] = int(np.argmax(np.cumsum(pca.explained_variance_ratio_) >= 0.8) + 1)
load = pd.DataFrame(pca.components_[:2].T, index=Xd.columns, columns=["CP1", "CP2"])
R["pca_cp1_top"] = load["CP1"].abs().sort_values(ascending=False).head(4).index.tolist()
print(load.round(2).sort_values("CP1"))

# %% [markdown]
# ### Anomalies

# %%
q1, q3 = X_train[["avg_glucose_level", "bmi"]].quantile([0.25, 0.75]).values
iqr = q3 - q1
out = ((X_train[["avg_glucose_level", "bmi"]] < q1 - 1.5 * iqr) |
       (X_train[["avg_glucose_level", "bmi"]] > q3 + 1.5 * iqr)).sum()
print("valeurs hors [Q1-1.5IQR, Q3+1.5IQR] :", out.to_dict())
R["iqr_out"] = {k: int(v) for k, v in out.items()}
R["bmi_gt60"] = int((X_train.bmi > 60).sum())
from sklearn.ensemble import IsolationForest
iso = IsolationForest(contamination=0.02, random_state=SEED).fit(Xd)
flag = iso.predict(Xd) == -1
R["iso_flag"] = int(flag.sum())
R["iso_flag_stroke_rate"] = float(y_train.values[flag].mean())
print("IsolationForest : ", flag.sum(), "points atypiques, taux d'AVC parmi eux :", y_train.values[flag].mean())
R["children_working"] = int(((X_train.age < 16) & (~X_train.work_type.isin(["children", "Never_worked"]))).sum())

# %% [markdown]
# Les glycémies élevées (> 170 mg/dL) sont nombreuses mais **plausibles** (patients diabétiques) et
# fortement liées à la cible : on les garde. Les IMC > 60 sont rares et extrêmes mais possibles :
# on les garde aussi (les modèles à arbres y sont insensibles, et la standardisation limite leur poids).
# Les points signalés par l'Isolation Forest ont un taux d'AVC bien supérieur à la moyenne :
# ce sont des patients âgés et malades, pas des erreurs de saisie.

# %% [markdown]
# ## 3. Modélisation statistique de référence
# ### 3.a Régression logistique (statsmodels) sur le jeu d'entraînement

# %%
Xs_tr, Xs_te, pre_sm = prep.design_matrix(X_train, X_test, drop_first=True)
logit = sm.Logit(y_train.values, sm.add_constant(Xs_tr)).fit(disp=0)
print(logit.summary2())
tab = pd.DataFrame({"coef": logit.params, "se": logit.bse, "p": logit.pvalues,
                    "OR": np.exp(logit.params),
                    "OR_low": np.exp(logit.conf_int()[0]), "OR_high": np.exp(logit.conf_int()[1])})
tab.round(4).to_csv(RES / "logit_coefs.csv")
R["logit_pseudo_r2"] = float(logit.prsquared)
R["logit_aic"] = float(logit.aic); R["logit_bic"] = float(logit.bic)
R["logit_sig"] = tab.index[tab.p < 0.05].drop("const", errors="ignore").tolist()
R["OR_age_per_sd"] = float(tab.loc["age", "OR"])
R["sd_age"] = float(X_train.age.std())
R["OR_age_ci"] = [float(tab.loc["age", "OR_low"]), float(tab.loc["age", "OR_high"])]
R["OR_hyper"] = float(tab.loc["hypertension", "OR"]); R["OR_hyper_ci"] = [float(tab.loc["hypertension", "OR_low"]), float(tab.loc["hypertension", "OR_high"])]
R["OR_gluc"] = float(tab.loc["avg_glucose_level", "OR"]); R["OR_gluc_ci"] = [float(tab.loc["avg_glucose_level", "OR_low"]), float(tab.loc["avg_glucose_level", "OR_high"])]
R["OR_heart"] = float(tab.loc["heart_disease", "OR"]); R["p_heart"] = float(tab.loc["heart_disease", "p"])
tab.round(3)

# %%
plt.figure(figsize=(6.5, 5.5))
t2 = tab.drop("const").sort_values("OR")
plt.errorbar(t2.OR, range(len(t2)), xerr=[t2.OR - t2.OR_low, t2.OR_high - t2.OR], fmt="o", capsize=3)
plt.yticks(range(len(t2)), t2.index); plt.axvline(1, c="gray", ls="--"); plt.xscale("log")
plt.xlabel("odds ratio (IC 95 %, échelle log)")
savefig("logit_or")

# %% [markdown]
# ### 3.b Vérification des hypothèses
# Pour la logistique : linéarité du logit pour les variables continues (test de Box-Tidwell),
# indépendance des observations (une ligne par patient), absence de multicolinéarité forte (VIF),
# points influents (distance de Cook). L'homoscédasticité et la normalité des résidus ne
# s'appliquent pas à la logistique (variance binomiale imposée) : on les vérifie sur la
# régression linéaire de 3.c.

# %%
bt = X_train[prep.NUM].copy()
bt["bmi"] = bt["bmi"].fillna(X_train.bmi.median())
bt_terms = pd.DataFrame(index=bt.index)
for c in prep.NUM:
    bt_terms[c] = bt[c]
    bt_terms[c + "_x_ln"] = bt[c] * np.log(bt[c])
bt_res = sm.Logit(y_train.values, sm.add_constant(bt_terms)).fit(disp=0)
box_tidwell = bt_res.pvalues[[c + "_x_ln" for c in prep.NUM]]
print("Box-Tidwell, p-valeurs des termes x·ln(x) :\n", box_tidwell)
R["box_tidwell"] = {k: float(v) for k, v in box_tidwell.items()}

# %%
glm = sm.GLM(y_train.values, sm.add_constant(Xs_tr), family=sm.families.Binomial()).fit()
infl = glm.get_influence()
cook = infl.cooks_distance[0]
R["cook_max"] = float(cook.max()); R["cook_n_gt"] = int((cook > 4 / len(cook)).sum())
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].stem(cook, markerfmt=",", basefmt=" "); ax[0].axhline(4 / len(cook), c="r", ls="--")
ax[0].set_title("Distance de Cook"); ax[0].set_xlabel("observation")
# linéarité du logit : logit empirique par déciles d'âge
dec = pd.qcut(X_train.age, 10, duplicates="drop")
emp = y_train.groupby(dec, observed=True).mean().clip(1e-3, 1 - 1e-3)
ax[1].plot(X_train.age.groupby(dec, observed=True).mean(), np.log(emp / (1 - emp)), marker="o")
ax[1].set_xlabel("âge moyen du décile"); ax[1].set_ylabel("logit empirique")
ax[1].set_title("Linéarité du logit en fonction de l'âge")
savefig("logit_assumptions")

# %% [markdown]
# ### 3.c Régression linéaire de référence (cible continue : IMC)
# Le sujet demande aussi de vérifier homoscédasticité et normalité, qui concernent la
# régression linéaire. On modélise l'IMC (patients où il est mesuré) à partir des autres
# variables. Ce modèle sert aussi de référence pour la régression linéaire from scratch (partie 4).

# %%
def bmi_task(X):
    m = X.bmi.notna()
    Xr = X.loc[m].drop(columns=["bmi", "bmi_missing"])
    return Xr, X.loc[m, "bmi"]

Xb_tr, yb_tr = bmi_task(X_train); Xb_te, yb_te = bmi_task(X_test)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
pre_b = ColumnTransformer([("num", StandardScaler(), ["age", "avg_glucose_level"]),
                           ("bin", "passthrough", ["hypertension", "heart_disease"]),
                           ("cat", OneHotEncoder(drop="first", sparse_output=False), prep.CAT)],
                          verbose_feature_names_out=False).fit(Xb_tr)
cols_b = list(pre_b.get_feature_names_out())
Ab_tr = pd.DataFrame(pre_b.transform(Xb_tr), columns=cols_b); Ab_te = pd.DataFrame(pre_b.transform(Xb_te), columns=cols_b)
ols = sm.OLS(yb_tr.values, sm.add_constant(Ab_tr)).fit()
print(ols.summary())
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson
bp = het_breuschpagan(ols.resid, sm.add_constant(Ab_tr))
pred_te = ols.predict(sm.add_constant(Ab_te, has_constant="add"))
R["ols_r2"] = float(ols.rsquared); R["ols_r2_test"] = float(1 - np.sum((yb_te.values - pred_te) ** 2) / np.sum((yb_te.values - yb_te.mean()) ** 2))
R["ols_rmse_test"] = float(np.sqrt(np.mean((yb_te.values - pred_te) ** 2)))
R["ols_bp_p"] = float(bp[1]); R["ols_dw"] = float(durbin_watson(ols.resid))
R["ols_jb_p"] = float(stats.jarque_bera(ols.resid).pvalue)
R["ols_resid_skew"] = float(stats.skew(ols.resid))
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].scatter(ols.fittedvalues, ols.resid, s=3, alpha=0.3); ax[0].axhline(0, c="r")
ax[0].set_xlabel("valeurs ajustées"); ax[0].set_ylabel("résidus"); ax[0].set_title("Résidus vs ajustés")
sm.qqplot(ols.resid, line="45", fit=True, ax=ax[1], markersize=2); ax[1].set_title("QQ-plot des résidus")
ax[2].scatter(ols.fittedvalues, np.sqrt(np.abs(ols.get_influence().resid_studentized_internal)), s=3, alpha=0.3)
ax[2].set_title("Scale-location"); ax[2].set_xlabel("valeurs ajustées")
savefig("ols_assumptions")

# %% [markdown]
# ### 3.d Performance de la logistique de référence
# Le seuil de décision est choisi pour maximiser le F1 sur des prédictions **hors échantillon du
# train** (validation croisée), jamais sur le test.

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
CV5 = StratifiedKFold(5, shuffle=True, random_state=SEED)
CVR = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
logit_pipe = Pipeline([("pre", prep.make_preprocessor(drop_first=True)),
                       ("clf", LogisticRegression(penalty=None, max_iter=5000))])
oof = cross_val_predict(logit_pipe, X_train, y_train, cv=CV5, method="predict_proba")[:, 1]
thr_logit = ev.best_f1_threshold(y_train, oof)
cvs = cross_validate(logit_pipe, X_train, y_train, cv=CVR, scoring=["roc_auc", "average_precision"])
R["logit_cv_auc"] = [float(cvs["test_roc_auc"].mean()), float(cvs["test_roc_auc"].std())]
R["logit_cv_ap"] = [float(cvs["test_average_precision"].mean()), float(cvs["test_average_precision"].std())]
print("AUC CV :", R["logit_cv_auc"], " PR-AUC CV :", R["logit_cv_ap"], " seuil F1 :", thr_logit)

# %% [markdown]
# ## 4. Implémentation from scratch (NumPy uniquement)
# Code dans `src/scratch.py`. On compare aux résultats de statsmodels pour valider.

# %%
# 4.a Régression linéaire : moindres carrés (QR) et descente de gradient
lin_qr = scratch.LinearRegressionScratch("qr").fit(Ab_tr.values, yb_tr.values)
lin_gd = scratch.LinearRegressionScratch("gd", lr=0.1, n_iter=20000, tol=1e-12).fit(Ab_tr.values, yb_tr.values)
R["lin_diff_qr_sm"] = float(np.max(np.abs(lin_qr.coef_ - ols.params.values)))
R["lin_diff_gd_sm"] = float(np.max(np.abs(lin_gd.coef_ - ols.params.values)))
R["lin_diff_se"] = float(np.max(np.abs(lin_qr.se_ - ols.bse.values)))
R["lin_gd_iter"] = int(lin_gd.n_iter_)
R["lin_rmse_test_scratch"] = float(np.sqrt(np.mean((yb_te.values - lin_qr.predict(Ab_te.values)) ** 2)))
print("écart max coefs QR/statsmodels :", R["lin_diff_qr_sm"], " GD/statsmodels :", R["lin_diff_gd_sm"], " itérations GD :", lin_gd.n_iter_)

# %%
# 4.b Régression logistique : descente de gradient vs Newton-Raphson
A_tr = Xs_tr.values; A_te = Xs_te.values
lg_newton = scratch.LogisticRegressionScratch("newton", tol=1e-10).fit(A_tr, y_train.values)
lg_gd = scratch.LogisticRegressionScratch("gd", lr=1.0, n_iter=50000, tol=1e-6).fit(A_tr, y_train.values)
R["logit_diff_newton_sm"] = float(np.max(np.abs(lg_newton.coef_ - logit.params.values)))
R["logit_diff_gd_sm"] = float(np.max(np.abs(lg_gd.coef_ - logit.params.values)))
R["logit_diff_se"] = float(np.max(np.abs(lg_newton.se_ - logit.bse.values)))
R["newton_iter"] = int(lg_newton.n_iter_); R["gd_iter"] = int(lg_gd.n_iter_)
R["newton_time"] = float(lg_newton.time_); R["gd_time"] = float(lg_gd.time_)
R["hess_cond"] = float(lg_newton.cond_)
auc_s = scratch.roc_auc_scratch(y_train.values, lg_newton.predict_proba(A_tr))
from sklearn.metrics import roc_auc_score
R["auc_scratch_vs_sklearn"] = float(abs(auc_s - roc_auc_score(y_train.values, lg_newton.predict_proba(A_tr))))
print(f"Newton : {lg_newton.n_iter_} itérations, {lg_newton.time_*1000:.1f} ms, écart max aux coefs statsmodels {R['logit_diff_newton_sm']:.2e}")
print(f"GD     : {lg_gd.n_iter_} itérations, {lg_gd.time_*1000:.1f} ms, écart max {R['logit_diff_gd_sm']:.2e}")

# %%
nll_star = min(min(lg_newton.history_), min(lg_gd.history_))
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].semilogy(np.arange(1, len(lg_gd.history_) + 1), np.array(lg_gd.history_) - nll_star + 1e-16, label="descente de gradient (lr=1)")
ax[0].semilogy(np.arange(1, len(lg_newton.history_) + 1), np.array(lg_newton.history_) - nll_star + 1e-16, "o-", label="Newton-Raphson")
ax[0].set_xscale("log"); ax[0].set_xlabel("itération"); ax[0].set_ylabel("NLL - NLL*"); ax[0].legend()
ax[0].set_title("Convergence de la log-vraisemblance")
ax[1].semilogy(lg_gd.grad_norm_, label="GD"); ax[1].semilogy(lg_newton.grad_norm_, "o-", label="Newton")
ax[1].set_xscale("log"); ax[1].set_xlabel("itération"); ax[1].set_ylabel("||gradient||"); ax[1].legend()
ax[1].set_title("Norme du gradient")
savefig("scratch_convergence")

# %%
# Sensibilité au taux d'apprentissage
lrs = [0.01, 0.1, 1.0, 5.0, 20.0, 60.0]
sens = []
plt.figure(figsize=(6.5, 3.8))
for lr in lrs:
    m = scratch.LogisticRegressionScratch("gd", lr=lr, n_iter=3000, tol=1e-6).fit(A_tr, y_train.values)
    h = np.array(m.history_)
    plt.semilogy(h - nll_star + 1e-16, label=f"lr={lr}")
    sens.append({"lr": lr, "iter": m.n_iter_, "NLL finale": float(h[-1]),
                 "écart à NLL*": float(h[-1] - nll_star),
                 "diverge/oscille": bool(np.any(np.diff(h[-50:]) > 1e-9)) or not np.isfinite(h[-1])})
plt.xlabel("itération"); plt.ylabel("NLL - NLL*"); plt.legend(fontsize=8); plt.title("GD : sensibilité au taux d'apprentissage")
savefig("scratch_lr")
sens = pd.DataFrame(sens); print(sens)
sens.to_csv(RES / "scratch_lr.csv", index=False)
R["lr_table"] = sens.to_dict(orient="records")

# %%
# Stabilité numérique : effet de la standardisation
Xraw_tr = Xs_tr.copy()
med = X_train.bmi.median()
Xraw_tr["age"] = X_train.age.values
Xraw_tr["avg_glucose_level"] = X_train.avg_glucose_level.values
Xraw_tr["bmi"] = X_train.bmi.fillna(med).values
n_raw = scratch.LogisticRegressionScratch("newton", tol=1e-10).fit(Xraw_tr.values, y_train.values)
g_raw = scratch.LogisticRegressionScratch("gd", lr=1e-4, n_iter=50000, tol=1e-6).fit(Xraw_tr.values, y_train.values)
R["cond_scaled"] = float(np.linalg.cond(scratch.add_intercept(A_tr)))
R["cond_raw"] = float(np.linalg.cond(scratch.add_intercept(Xraw_tr.values)))
R["newton_raw_iter"] = int(n_raw.n_iter_); R["gd_raw_iter"] = int(g_raw.n_iter_)
R["gd_raw_gap"] = float(g_raw.history_[-1] - n_raw.history_[-1])
print("conditionnement X standardisé :", R["cond_scaled"], " brut :", R["cond_raw"])
print("Newton (brut) :", n_raw.n_iter_, "itérations ; GD (brut, lr=1e-4) :", g_raw.n_iter_, "itérations, écart de NLL restant", R["gd_raw_gap"])

# %%
# Complexité mesurée : temps par itération en fonction de n
times = []
for n in [500, 1000, 2000, 4000]:
    Xn = A_tr[:n]; yn = y_train.values[:n]
    a = scratch.LogisticRegressionScratch("newton", n_iter=8, tol=0).fit(Xn, yn)
    b = scratch.LogisticRegressionScratch("gd", lr=1.0, n_iter=200, tol=0).fit(Xn, yn)
    times.append({"n": n, "Newton (ms/it)": 1000 * a.time_ / a.n_iter_, "GD (ms/it)": 1000 * b.time_ / b.n_iter_})
times = pd.DataFrame(times); print(times)
R["time_table"] = times.to_dict(orient="records")
R["p_features"] = int(A_tr.shape[1] + 1)

# %% [markdown]
# ## 5. Sélection de modèle et régularisation

# %%
groups = {}
for c in Xs_tr.columns:
    base = next((g for g in prep.CAT if c.startswith(g + "_")), c)
    groups.setdefault(base, []).append(c)
sel = {}
for direction in ["forward", "backward", "both"]:
    for crit in ["aic", "bic"]:
        chosen, hist = selection.stepwise(Xs_tr, y_train.values, groups, direction, crit)
        sel[(direction, crit)] = chosen
        print(direction, crit, "->", chosen)
R["stepwise"] = {f"{k[0]}_{k[1]}": v for k, v in sel.items()}

# %%
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import FunctionTransformer

def subset_pipe(varlist, penalty=None, C=1.0):
    cols_keep = [c for g in varlist for c in groups[g]]
    sub = FunctionTransformer(lambda A, cols=cols_keep, names=list(Xs_tr.columns): A[:, [names.index(c) for c in cols]])
    return Pipeline([("pre", prep.make_preprocessor(drop_first=True)), ("sub", sub),
                     ("clf", LogisticRegression(penalty=penalty, C=C, solver="liblinear" if penalty == "l1" else "lbfgs", max_iter=5000))])

def sm_crit(varlist):
    cols_keep = [c for g in varlist for c in groups[g]]
    r = sm.Logit(y_train.values, sm.add_constant(Xs_tr[cols_keep])).fit(disp=0)
    return r.aic, r.bic, len(cols_keep)

candidates = {"Complet (10 variables)": list(groups),
              "Stepwise AIC": sel[("both", "aic")],
              "Stepwise BIC": sel[("both", "bic")]}
rows = []
for name, vl in candidates.items():
    aic, bic, k = sm_crit(vl)
    s = cross_validate(subset_pipe(vl), X_train, y_train, cv=CVR, scoring=["roc_auc", "average_precision", "neg_log_loss"])
    rows.append({"modèle": name, "nb coefs": k, "AIC": aic, "BIC": bic,
                 "AUC CV": s["test_roc_auc"].mean(), "AUC sd": s["test_roc_auc"].std(),
                 "PR-AUC CV": s["test_average_precision"].mean(), "log-loss CV": -s["test_neg_log_loss"].mean()})

# %%
# Ridge et Lasso : chemin de régularisation + choix de C par validation croisée
Cs = np.logspace(-3, 2, 30)
paths = {}
for pen in ["l2", "l1"]:
    coefs = []
    for C in Cs:
        p = Pipeline([("pre", prep.make_preprocessor(drop_first=True)),
                      ("clf", LogisticRegression(penalty=pen, C=C, solver="liblinear" if pen == "l1" else "lbfgs", max_iter=5000))]).fit(X_train, y_train)
        coefs.append(p.named_steps["clf"].coef_.ravel())
    paths[pen] = np.array(coefs)
from sklearn.model_selection import GridSearchCV
best_C = {}
for pen in ["l2", "l1"]:
    gs = GridSearchCV(Pipeline([("pre", prep.make_preprocessor(drop_first=True)),
                                ("clf", LogisticRegression(penalty=pen, solver="liblinear" if pen == "l1" else "lbfgs", max_iter=5000))]),
                      {"clf__C": Cs}, cv=CVR, scoring="neg_log_loss").fit(X_train, y_train)
    best_C[pen] = gs.best_params_["clf__C"]
    gs_auc = cross_validate(gs.best_estimator_, X_train, y_train, cv=CVR, scoring=["roc_auc", "average_precision", "neg_log_loss"])
    coef = gs.best_estimator_.named_steps["clf"].coef_.ravel()
    rows.append({"modèle": f"{'Ridge (L2)' if pen == 'l2' else 'Lasso (L1)'} C={best_C[pen]:.3g}", "nb coefs": int((np.abs(coef) > 1e-6).sum()),
                 "AIC": np.nan, "BIC": np.nan, "AUC CV": gs_auc["test_roc_auc"].mean(), "AUC sd": gs_auc["test_roc_auc"].std(),
                 "PR-AUC CV": gs_auc["test_average_precision"].mean(), "log-loss CV": -gs_auc["test_neg_log_loss"].mean()})
    if pen == "l1":
        lasso_kept = [c for c, v in zip(Xs_tr.columns, coef) if abs(v) > 1e-6]
        R["lasso_kept"] = lasso_kept
comp = pd.DataFrame(rows); print(comp.round(4))
comp.to_csv(RES / "selection_comparison.csv", index=False)
R["selection_table"] = comp.round(5).to_dict(orient="records")
R["best_C"] = {k: float(v) for k, v in best_C.items()}

fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
for a, pen, title in zip(ax, ["l2", "l1"], ["Ridge (L2)", "Lasso (L1)"]):
    for j, c in enumerate(Xs_tr.columns):
        a.plot(Cs, paths[pen][:, j], label=c)
    a.axvline(best_C[pen], c="k", ls="--"); a.set_xscale("log"); a.set_xlabel("C = 1/λ"); a.set_title(title)
ax[1].legend(fontsize=6, ncol=2, loc="upper left")
savefig("regularization_paths")

# %% [markdown]
# **Modèle linéaire retenu** : le modèle stepwise BIC (le plus parcimonieux), si ses performances
# en validation croisée ne sont pas significativement inférieures au modèle complet (écart < 1 écart-type).

# %%
final_vars = sel[("both", "bic")]
final_logit = subset_pipe(final_vars).fit(X_train, y_train)
R["final_vars"] = final_vars

# %% [markdown]
# ## 6. Modèles de Machine Learning avancés
# Random Forest, Gradient Boosting (LightGBM), SVM à noyau RBF, k-NN.
# Optimisation par GridSearch, validation croisée stratifiée à 5 plis, critère = PR-AUC
# (plus informative que l'AUC ROC quand la classe positive est rare).
# Déséquilibre : pondération des classes (`class_weight="balanced"`) plutôt que sur-échantillonnage.

# %%
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from lightgbm import LGBMClassifier

def pipe(clf, scale=True):
    return Pipeline([("pre", prep.make_preprocessor(scale=scale, drop_first=False)), ("clf", clf)])

spw = float((y_train == 0).sum() / (y_train == 1).sum())
models = {
    "Random Forest": (pipe(RandomForestClassifier(class_weight="balanced_subsample", random_state=SEED, n_jobs=-1), scale=False),
                      {"clf__n_estimators": [300], "clf__max_depth": [4, 6, 8, None], "clf__min_samples_leaf": [5, 20, 50], "clf__max_features": ["sqrt", 0.5]}),
    "LightGBM": (pipe(LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=2), scale=False),
                 {"clf__n_estimators": [100, 200, 500], "clf__learning_rate": [0.01, 0.05], "clf__num_leaves": [2, 4, 8],
                  "clf__min_child_samples": [20, 50], "clf__scale_pos_weight": [1, spw], "clf__subsample": [0.8], "clf__subsample_freq": [1], "clf__colsample_bytree": [0.8]}),
    "SVM (RBF)": (pipe(SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=SEED)),
                  {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.1]}),
    "k-NN": (pipe(KNeighborsClassifier()),
             {"clf__n_neighbors": [15, 51, 101, 151, 201, 301], "clf__weights": ["uniform", "distance"]}),
}
best = {}; tuning = []
for name, (p, grid) in models.items():
    t0 = time.time()
    gs = GridSearchCV(p, grid, cv=CV5, scoring="average_precision", n_jobs=1 if name == "LightGBM" else 2,
                      return_train_score=True).fit(X_train, y_train)
    best[name] = gs.best_estimator_
    i = gs.best_index_
    tuning.append({"modèle": name, "meilleurs hyperparamètres": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
                   "PR-AUC train": gs.cv_results_["mean_train_score"][i], "PR-AUC CV": gs.best_score_,
                   "écart (variance)": gs.cv_results_["mean_train_score"][i] - gs.best_score_,
                   "sd CV": gs.cv_results_["std_test_score"][i], "temps (s)": time.time() - t0})
    print(name, gs.best_params_, round(gs.best_score_, 4))
tuning = pd.DataFrame(tuning)
R["tuning"] = [{**r, "meilleurs hyperparamètres": {k: (float(v) if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else str(v)) for k, v in r["meilleurs hyperparamètres"].items()}}
               for r in tuning.to_dict(orient="records")]
tuning

# %%
best["Logistique (BIC)"] = final_logit
# AUC CV des modèles retenus (même protocole répété que la partie 5)
cvcmp = []
for name, m in best.items():
    s = cross_validate(m, X_train, y_train, cv=CVR, scoring=["roc_auc", "average_precision"], n_jobs=1)
    cvcmp.append({"modèle": name, "AUC CV": s["test_roc_auc"].mean(), "AUC sd": s["test_roc_auc"].std(),
                  "PR-AUC CV": s["test_average_precision"].mean(), "PR-AUC sd": s["test_average_precision"].std()})
cvcmp = pd.DataFrame(cvcmp); print(cvcmp.round(4))
R["cv_compare"] = cvcmp.round(5).to_dict(orient="records")

# %% [markdown]
# ### Biais / variance : courbes d'apprentissage et de validation

# %%
from sklearn.model_selection import learning_curve, validation_curve
fig, axes = plt.subplots(1, 4, figsize=(17, 3.6), sharey=True)
lc_gap = {}
for a, name in zip(axes, ["Random Forest", "LightGBM", "SVM (RBF)", "k-NN"]):
    sizes, trs, vas = learning_curve(best[name], X_train, y_train, cv=CV5, scoring="roc_auc",
                                     train_sizes=np.linspace(0.15, 1.0, 6), n_jobs=2, random_state=SEED, shuffle=True)
    a.plot(sizes, trs.mean(1), "o-", label="train"); a.plot(sizes, vas.mean(1), "o-", label="validation")
    a.fill_between(sizes, vas.mean(1) - vas.std(1), vas.mean(1) + vas.std(1), alpha=0.2)
    a.set_title(name); a.set_xlabel("taille du train")
    lc_gap[name] = float(trs.mean(1)[-1] - vas.mean(1)[-1])
axes[0].set_ylabel("AUC ROC"); axes[0].legend()
savefig("learning_curves")
R["lc_gap"] = lc_gap

# %%
vc_specs = [("Random Forest", "clf__max_depth", [2, 4, 6, 8, 12, 16, None]),
            ("LightGBM", "clf__num_leaves", [2, 4, 8, 16, 32, 64]),
            ("SVM (RBF)", "clf__C", [0.01, 0.1, 1, 10, 100]),
            ("k-NN", "clf__n_neighbors", [1, 5, 15, 31, 51, 101, 201])]
fig, axes = plt.subplots(1, 4, figsize=(17, 3.6), sharey=True)
for a, (name, param, vals) in zip(axes, vc_specs):
    trs, vas = validation_curve(best[name], X_train, y_train, param_name=param, param_range=vals,
                                cv=CV5, scoring="roc_auc", n_jobs=2)
    xs = [str(v) for v in vals]
    a.plot(xs, trs.mean(1), "o-", label="train"); a.plot(xs, vas.mean(1), "o-", label="validation")
    a.set_title(name); a.set_xlabel(param.replace("clf__", ""))
axes[0].set_ylabel("AUC ROC"); axes[0].legend()
savefig("validation_curves")

# %% [markdown]
# ## 7. Évaluation expérimentale sur le jeu de test (jamais vu jusqu'ici)

# %%
from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score
proba, thr, rows = {}, {}, []
for name, m in best.items():
    oof = cross_val_predict(m, X_train, y_train, cv=CV5, method="predict_proba")[:, 1]
    thr[name] = ev.best_f1_threshold(y_train, oof)
    proba[name] = m.predict_proba(X_test)[:, 1]
    r = ev.metrics(y_test, proba[name], thr[name])
    r["AUC IC95"] = ev.bootstrap_ci(y_test, proba[name], roc_auc_score)
    r["PR-AUC IC95"] = ev.bootstrap_ci(y_test, proba[name], average_precision_score)
    rows.append({"modèle": name, **r})
test_tab = pd.DataFrame(rows).set_index("modèle")
print(test_tab.round(3))
test_tab.to_csv(RES / "test_metrics.csv")
R["test"] = {k: {kk: (list(vv) if isinstance(vv, tuple) else float(vv)) for kk, vv in v.items()} for k, v in test_tab.to_dict(orient="index").items()}

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for name, p in proba.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    ax[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, p):.3f})")
    pr, rc, _ = precision_recall_curve(y_test, p)
    ax[1].plot(rc, pr, label=f"{name} (AP={average_precision_score(y_test, p):.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=0.8); ax[0].set_xlabel("taux de faux positifs"); ax[0].set_ylabel("taux de vrais positifs (rappel)")
ax[0].set_title("Courbes ROC (test)"); ax[0].legend(fontsize=8)
ax[1].axhline(y_test.mean(), c="k", ls="--", lw=0.8, label=f"hasard ({y_test.mean():.3f})")
ax[1].set_xlabel("rappel"); ax[1].set_ylabel("précision"); ax[1].set_title("Courbes Precision-Recall (test)"); ax[1].legend(fontsize=8)
savefig("roc_pr_test")

# %%
# Différence d'AUC entre le meilleur modèle ML et la logistique : bootstrap apparié
rng = np.random.default_rng(SEED)
yt = y_test.values
pos, neg = np.where(yt == 1)[0], np.where(yt == 0)[0]
diffs = {}
for name in ["Random Forest", "LightGBM", "SVM (RBF)", "k-NN"]:
    ds = []
    for _ in range(1000):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        ds.append(roc_auc_score(yt[idx], proba[name][idx]) - roc_auc_score(yt[idx], proba["Logistique (BIC)"][idx]))
    diffs[name] = [float(np.mean(ds)), float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]
R["auc_diff_vs_logit"] = diffs
print(diffs)

# %%
from sklearn.metrics import confusion_matrix
fig, axes = plt.subplots(1, len(best), figsize=(19, 3.4))
for a, (name, p) in zip(axes, proba.items()):
    cm = confusion_matrix(y_test, (p >= thr[name]).astype(int))
    sns.heatmap(cm, annot=True, fmt="d", cbar=False, cmap="Blues", ax=a,
                xticklabels=["prédit 0", "prédit 1"], yticklabels=["réel 0", "réel 1"])
    a.set_title(f"{name}\nseuil={thr[name]:.2f}", fontsize=9)
savefig("confusion_matrices")

# %% [markdown]
# ### Robustesse : bruit sur les variables et sous-échantillonnage du train

# %%
noise_levels = [0, 0.1, 0.25, 0.5, 1.0]
rob = {name: [] for name in best}
rng = np.random.default_rng(SEED)
sd = X_train[prep.NUM].std()
for lvl in noise_levels:
    Xn = X_test.copy()
    for c in prep.NUM:
        Xn[c] = Xn[c] + rng.normal(0, lvl * sd[c], len(Xn))
    Xn["age"] = Xn["age"].clip(0.08, None); Xn["bmi"] = Xn["bmi"].clip(10, None); Xn["avg_glucose_level"] = Xn["avg_glucose_level"].clip(40, None)
    for name, m in best.items():
        rob[name].append(roc_auc_score(y_test, m.predict_proba(Xn)[:, 1]))
fracs = [0.1, 0.25, 0.5, 0.75, 1.0]
sub = {name: [] for name in best}
from sklearn.base import clone
for f in fracs:
    vals = {name: [] for name in best}
    for rep in range(5 if f < 1 else 1):
        if f < 1:
            Xs_, _, ys_, _ = __import__("sklearn.model_selection", fromlist=["train_test_split"]).train_test_split(
                X_train, y_train, train_size=f, stratify=y_train, random_state=SEED + rep)
        else:
            Xs_, ys_ = X_train, y_train
        for name, m in best.items():
            vals[name].append(roc_auc_score(y_test, clone(m).fit(Xs_, ys_).predict_proba(X_test)[:, 1]))
    for name in best:
        sub[name].append(float(np.mean(vals[name])))
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for name in best:
    ax[0].plot(noise_levels, rob[name], "o-", label=name)
    ax[1].plot([int(f * len(X_train)) for f in fracs], sub[name], "o-", label=name)
ax[0].set_xlabel("écart-type du bruit (en écarts-types de la variable)"); ax[0].set_ylabel("AUC test"); ax[0].set_title("Bruit gaussien sur âge, glycémie, IMC")
ax[1].set_xlabel("taille du train"); ax[1].set_title("Sous-échantillonnage du train (moyenne de 5 tirages)"); ax[1].legend(fontsize=8)
savefig("robustness")
R["robust_noise"] = {k: [float(x) for x in v] for k, v in rob.items()}
R["robust_sub"] = sub

# %% [markdown]
# ## 8. Interprétabilité et analyse critique

# %%
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
imp = {}
for name in ["Logistique (BIC)", "LightGBM", "Random Forest"]:
    pi = permutation_importance(best[name], X_test, y_test, scoring="roc_auc", n_repeats=30, random_state=SEED, n_jobs=1)
    imp[name] = pd.Series(pi.importances_mean, index=X_test.columns)
imp = pd.DataFrame(imp).sort_values("LightGBM")
imp.plot.barh(figsize=(7, 5)); plt.xlabel("baisse moyenne d'AUC quand la variable est permutée"); plt.title("Importance par permutation (test)")
savefig("permutation_importance")
R["perm_importance"] = imp.round(4).to_dict()
print(imp.round(4))

# %%
fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
PartialDependenceDisplay.from_estimator(best["LightGBM"], X_train, ["age", "avg_glucose_level", "bmi"], ax=ax, kind="average")
savefig("pdp_lgbm")

# %%
# Calibration : les probabilités prédites sont-elles fiables ?
from sklearn.calibration import calibration_curve
plt.figure(figsize=(5.5, 4.5))
for name in ["Logistique (BIC)", "LightGBM", "Random Forest", "SVM (RBF)"]:
    fr, mp = calibration_curve(y_test, proba[name], n_bins=8, strategy="quantile")
    plt.plot(mp, fr, "o-", label=name)
plt.plot([0, 0.6], [0, 0.6], "k--", lw=0.8); plt.xlabel("probabilité prédite"); plt.ylabel("fréquence observée")
plt.legend(fontsize=8); plt.title("Courbes de calibration (test)")
savefig("calibration")

# %%
# Biais potentiel : performances par sous-groupe (sexe, milieu) sur le test
grp = []
for col in ["gender", "Residence_type"]:
    for val in X_test[col].unique():
        m = (X_test[col] == val).values
        if y_test.values[m].sum() >= 5:
            grp.append({"groupe": f"{col}={val}", "n": int(m.sum()), "AVC": int(y_test.values[m].sum()),
                        "AUC logistique": roc_auc_score(y_test.values[m], proba["Logistique (BIC)"][m]),
                        "AUC LightGBM": roc_auc_score(y_test.values[m], proba["LightGBM"][m])})
grp = pd.DataFrame(grp); print(grp.round(3))
R["subgroups"] = grp.round(4).to_dict(orient="records")

# %%
with open(RES / "results.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1, default=str)
print("Résultats sauvegardés dans results/results.json")
