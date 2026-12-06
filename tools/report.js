// Génère le rapport Word à partir de results/results.json et des figures.
// Usage : node tools/report.js <dossier du projet> <fichier de sortie .docx>
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, ImageRun,
  Table, TableRow, TableCell, WidthType, ShadingType, BorderStyle, LevelFormat,
  PageBreak, Footer, PageNumber, TableOfContents,
} = require("docx");

const ROOT = process.argv[2];
const OUT = process.argv[3];
const R = JSON.parse(fs.readFileSync(path.join(ROOT, "results", "results.json"), "utf8").replace(/\bNaN\b/g, "null"));

// ---------- helpers ----------
const f = (x, d = 3) => (x === null || x === undefined || Number.isNaN(x)) ? "–" : Number(x).toFixed(d).replace(".", ",");
const pct = (x, d = 1) => f(100 * x, d) + " %";
const pv = (p) => p < 0.001 ? "< 0,001" : f(p, 3);
const FONT = "Calibri";

function runs(text) {
  // **gras** et `code`
  const out = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index) }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true }));
    else out.push(new TextRun({ text: t.slice(1, -1), font: "Consolas", size: 20 }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last) }));
  return out;
}
const p = (t, opts = {}) => new Paragraph({ children: runs(t), spacing: { after: 120, line: 276 }, alignment: AlignmentType.JUSTIFIED, ...opts });
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const h3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] });
const bullet = (t) => new Paragraph({ numbering: { reference: "bul", level: 0 }, children: runs(t), spacing: { after: 60 } });
const eq = (t) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 120 }, children: [new TextRun({ text: t, italics: true, font: "Cambria Math" })] });
const caption = (t) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [new TextRun({ text: t, italics: true, size: 19, color: "444444" })] });

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
let figNo = 0;
function fig(name, cap, width = 600) {
  const file = path.join(ROOT, "figures", name + ".png");
  const { w, h } = pngSize(file);
  figNo += 1;
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120 },
      children: [new ImageRun({ type: "png", data: fs.readFileSync(file), transformation: { width, height: Math.round(width * h / w) } })] }),
    caption(`Figure ${figNo} – ${cap}`),
  ];
}
let tabNo = 0;
const border = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
function table(head, rows, widths, cap) {
  const total = widths.reduce((a, b) => a + b, 0);
  const rowsW = [head, ...rows].map((r, i) => new TableRow({ tableHeader: i === 0, children: r.map((c, j) => new TableCell({
    width: { size: widths[j], type: WidthType.DXA },
    borders: { top: border, bottom: border, left: border, right: border },
    shading: i === 0 ? { type: ShadingType.CLEAR, fill: "D9E2F3", color: "auto" } : undefined,
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    children: [new Paragraph({ children: [new TextRun({ text: String(c), bold: i === 0, size: 19 })] })],
  })) }));
  tabNo += 1;
  return [new Paragraph({ keepNext: true, spacing: { before: 120, after: 60 }, children: [new TextRun({ text: `Tableau ${tabNo} – ${cap}`, italics: true, size: 19, color: "444444" })] }),
    new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, rows: rowsW }),
    new Paragraph({ spacing: { after: 120 }, children: [] })];
}
const pb = () => new Paragraph({ children: [new PageBreak()] });

// ---------- données utiles ----------
const T = R.test;
const names = ["Logistique (BIC)", "Random Forest", "LightGBM", "SVM (RBF)", "k-NN"];
const cvc = Object.fromEntries(R.cv_compare.map((r) => [r["modèle"], r]));
const tun = Object.fromEntries(R.tuning.map((r) => [r["modèle"], r]));
const sel = R.selection_table;
const lr = R.lr_table;
const coefs = fs.readFileSync(path.join(ROOT, "results", "logit_coefs.csv"), "utf8").trim().split("\n").slice(1).map((l) => l.split(","));
const bestAUC = names.reduce((a, b) => (T[b]["ROC-AUC"] > T[a]["ROC-AUC"] ? b : a));
const bestAP = names.reduce((a, b) => (T[b]["PR-AUC"] > T[a]["PR-AUC"] ? b : a));
const bestF1 = names.reduce((a, b) => (T[b]["F1"] > T[a]["F1"] ? b : a));
const perm = R.perm_importance;
const permTop = (m) => Object.entries(perm[m]).sort((a, b) => b[1] - a[1]);
const hp = (m) => Object.entries(tun[m]["meilleurs hyperparamètres"]).filter(([k]) => !["subsample_freq"].includes(k)).map(([k, v]) => `${k}=${typeof v === "number" && Number.isInteger(v) ? v : (typeof v === "number" ? String(v).replace(".", ",") : v)}`).join(", ");
const diff = R.auc_diff_vs_logit;
const noise = R.robust_noise, sub = R.robust_sub;

const body = [];
const add = (...xs) => xs.forEach((x) => Array.isArray(x) ? body.push(...x) : body.push(x));

// ---------- page de garde ----------
add(
  new Paragraph({ spacing: { before: 2400 }, alignment: AlignmentType.CENTER, children: [new TextRun({ text: "EPISEN – UPEC · ING3 Data & Sécurité", size: 22, color: "555555" })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 400, after: 200 }, children: [new TextRun({ text: "Projet d'apprentissage automatique", bold: true, size: 44 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 800 }, children: [new TextRun({ text: "Prédiction du risque d'accident vasculaire cérébral (AVC)", size: 30 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Ikram EL HAMI · Khadija IDRISSI · Hatim EL MOUJAREB", size: 24, bold: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 200 }, children: [new TextRun({ text: "Module Apprentissage Automatique – Mme Fatima MASLOUHI", size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 200 }, children: [new TextRun({ text: "Année 2026 – 2027", size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 800 }, children: [new TextRun({ text: "Code et notebook : https://github.com/elhamiikram/projet-ml-avc", size: 20, color: "555555" })] }),
  pb(),
  new Paragraph({ children: [new TextRun({ text: "Sommaire", bold: true, size: 32 })], spacing: { after: 200 } }),
  new TableOfContents("Sommaire", { hyperlink: true, headingStyleRange: "1-2" }),
  pb(),
);

// ---------- 1 ----------
add(h1("1. Données et problématique"),
  h2("1.1 Choix du sujet et enjeux"),
  p("L'AVC est l'une des premières causes de décès et de handicap dans le monde. Une partie des AVC peut être évitée si les patients à risque sont repérés tôt (suivi de l'hypertension, de la glycémie, du tabac…). Nous avons donc choisi de construire un modèle qui estime la probabilité qu'un patient ait eu un AVC à partir d'informations simples, disponibles lors d'une consultation."),
  p("L'enjeu métier est un problème de **dépistage** : rater un patient à risque (faux négatif) coûte beaucoup plus cher qu'une alerte en trop (faux positif), qui entraîne seulement des examens complémentaires. Ce point guide nos choix de métriques (rappel, PR-AUC) et de seuil de décision."),
  h2("1.2 Jeu de données"),
  p(`Nous utilisons le *Stroke Prediction Dataset* (Kaggle, fedesoriano) : **${R.n_raw} patients** (une ligne par patient) et 12 colonnes. La cible est **Y = stroke** (1 si le patient a eu un AVC, 0 sinon) : c'est un problème de **classification binaire**. Il y a 10 variables explicatives, dont 5 non numériques.`),
  ...table(["Variable", "Type", "Description"], [
    ["age", "numérique", "âge en années (0,08 à 82)"],
    ["avg_glucose_level", "numérique", "glycémie moyenne (mg/dL)"],
    ["bmi", "numérique", `indice de masse corporelle (${R.bmi_missing} valeurs manquantes)`],
    ["hypertension", "binaire", "1 si hypertension"],
    ["heart_disease", "binaire", "1 si maladie cardiaque"],
    ["gender", "qualitative", "Male / Female (un seul patient « Other »)"],
    ["ever_married", "qualitative", "Yes / No"],
    ["work_type", "qualitative", "Private, Self-employed, Govt_job, children, Never_worked"],
    ["Residence_type", "qualitative", "Urban / Rural"],
    ["smoking_status", "qualitative", "never smoked, formerly smoked, smokes, Unknown"],
  ], [2300, 1600, 5100], "Variables du jeu de données"),
  h2("1.3 Problèmes identifiés"),
  bullet(`**Déséquilibre de classes** : seulement ${R.n_pos_raw} AVC sur ${R.n_raw} patients (${pct(R.n_pos_raw / R.n_raw)}). Un modèle qui prédit toujours « pas d'AVC » aurait ${pct(1 - R.n_pos_raw / R.n_raw)} d'exactitude : l'accuracy n'a donc aucun sens ici.`),
  bullet(`**Valeurs manquantes** : ${R.bmi_missing} IMC manquants, et ${"1 544"} patients avec un statut tabagique « Unknown » (valeur manquante déguisée).`),
  bullet(`**Modalités rares** : un seul patient « Other » pour le genre, et ${R.never_worked[0]} patients « Never_worked » avec ${R.never_worked[1]} AVC.`),
  bullet(`**Colinéarité** entre l'âge, le fait d'être marié et le type de travail « children » (V de Cramér entre ever_married et work_type : ${f(R.cramer_married_work, 2)}).`),
  h2("1.4 Nettoyage et découpage"),
  p(`Nous supprimons la colonne id (sans information) et le patient « Other » (une catégorie à un seul individu ne peut ni être apprise ni être évaluée). La modalité « Never_worked » pose un problème de **séparation quasi complète** : comme aucun de ces patients n'a eu d'AVC, la vraisemblance augmente toujours quand son coefficient tend vers −∞. Nous l'avons vérifié : sans regroupement, statsmodels **ne converge pas** et donne un coefficient de ${f(R.sep_coef, 1)} avec une erreur standard de ${f(R.sep_se, 0)}. Ces patients ayant entre 13 et 23 ans, nous les regroupons avec « children » dans une modalité « not_working ».`),
  p(`Le jeu est ensuite découpé **une seule fois** en train (80 %, ${R.n_train} patients dont ${R.pos_train} AVC) et test (20 %, ${R.n_test} patients dont ${R.pos_test} AVC), de façon **stratifiée** pour garder la même proportion d'AVC. Le test n'est utilisé qu'à la partie 7. Toutes les étapes qui apprennent quelque chose sur les données (médiane d'imputation, moyenne et écart-type de standardisation, modalités de l'encodage) sont faites dans un Pipeline scikit-learn ajusté sur le train uniquement, pour éviter toute fuite d'information.`),
);

// ---------- 2 ----------
add(h1("2. Analyse exploratoire"),
  p("Toute l'analyse exploratoire est faite sur le jeu d'entraînement seulement."),
  h2("2.1 Analyse univariée"),
  ...fig("eda_num_hist", "Distribution des variables numériques selon la cible (densités)"),
  p(`L'âge est la variable la plus discriminante : 98 % des patients ayant eu un AVC ont plus de 40 ans. La glycémie est **bimodale** (un pic autour de 90 mg/dL et un second au-dessus de 200 mg/dL, qui correspond probablement aux patients diabétiques) et très asymétrique (coefficient d'asymétrie ${f(R.skew.avg_glucose_level, 2)}) ; le second pic contient proportionnellement plus d'AVC. L'IMC est moins discriminant.`),
  ...fig("eda_cat_rates", "Taux d'AVC par modalité des variables qualitatives et binaires (n = effectif)"),
  p(`Le taux d'AVC est environ 3,5 fois plus élevé chez les hypertendus (14 % contre 3,9 %) et chez les patients avec une maladie cardiaque (15,5 % contre 4,2 %). On remarque surtout que les patients dont **l'IMC n'a pas été mesuré** ont un taux d'AVC de ${pct(R.stroke_rate_bmi_missing)} contre ${pct(R.stroke_rate_bmi_present)} pour les autres (test du χ² : p ${R.p_bmi_missing < 0.001 ? "< 0,001" : "= " + f(R.p_bmi_missing)}). La donnée n'est donc **pas manquante au hasard** : nous imputons l'IMC par la médiane et nous ajoutons une variable indicatrice bmi_missing. Les écarts liés au genre et au lieu de résidence sont faibles.`),
  ...fig("eda_age_rate", "Taux d'AVC par tranche d'âge", 380),
  p("Le risque est quasiment nul avant 40 ans puis augmente très vite : la relation entre l'âge et la probabilité d'AVC n'est pas linéaire. En revanche, nous vérifierons en partie 3 si elle est linéaire sur l'échelle du **logit**, ce qui est l'hypothèse de la régression logistique."),
  h2("2.2 Corrélations linéaires et non linéaires"),
  ...fig("eda_corr", "Corrélations de Pearson (linéaire) et de Spearman (monotone)"),
  p(`Les corrélations avec la cible sont faibles en valeur absolue (Pearson âge–AVC = ${f(R.pearson_age_stroke, 2)}), ce qui est normal pour une cible binaire rare. L'âge est corrélé avec l'hypertension, la maladie cardiaque, la glycémie et l'IMC : ce sont des facteurs de risque qui augmentent avec l'âge, d'où un risque de **confusion** (une variable peut sembler liée à l'AVC uniquement parce qu'elle est liée à l'âge).`),
  ...fig("eda_cramer", "V de Cramér entre variables qualitatives", 420),
  p(`Le V de Cramér montre une très forte association entre ever_married et work_type (${f(R.cramer_married_work, 2)}) : ce sont deux façons indirectes de mesurer l'âge (les enfants ne sont ni mariés ni salariés).`),
  ...fig("eda_mi", "Information mutuelle entre chaque variable et la cible", 420),
  p(`L'information mutuelle mesure toute forme de dépendance, y compris non linéaire. Elle classe en tête : ${Object.keys(R.mi_top).slice(0, 4).join(", ")}. L'âge domine largement, comme dans les analyses précédentes. L'IMC arrive en deuxième position alors que sa corrélation linéaire avec la cible est quasi nulle : sa relation avec l'AVC n'est pas monotone (les IMC faibles correspondent surtout à des enfants, sans AVC).`),
  h3("Multicolinéarité (VIF)"),
  p(`Les facteurs d'inflation de la variance restent modérés après le regroupement de « Never_worked » : le plus élevé vaut ${f(Object.values(R.vif)[0], 2)} (${Object.keys(R.vif)[0]}). Aucun VIF ne dépasse 10, seuil classique de multicolinéarité grave, mais les VIF de l'âge et des modalités de work_type confirment la redondance repérée plus haut.`),
  h2("2.3 Analyse en composantes principales"),
  ...fig("eda_pca", "ACP : variance expliquée cumulée et projection sur les deux premières composantes"),
  p(`Les deux premières composantes n'expliquent que ${pct(R.pca_var_2)} de la variance et il en faut ${R.pca_n80} pour atteindre 80 % : l'information est répartie sur plusieurs dimensions (beaucoup d'indicatrices peu corrélées entre elles). La première composante est surtout portée par ${R.pca_cp1_top.slice(0, 3).join(", ")}, donc par l'âge et le mode de vie qui lui est lié. Les AVC se concentrent d'un côté de cet axe mais restent mélangés avec les non-AVC : la séparation sera difficile et il ne faut pas s'attendre à des performances parfaites.`),
  h2("2.4 Anomalies et traitement des données"),
  p(`La règle de l'écart interquartile signale ${R.iqr_out.avg_glucose_level} glycémies et ${R.iqr_out.bmi} IMC atypiques dans le train (dont ${R.bmi_gt60} IMC supérieurs à 60). Une Isolation Forest (2 % de points atypiques) isole ${R.iso_flag} patients dont le taux d'AVC est de ${pct(R.iso_flag_stroke_rate)}, bien au-dessus de la moyenne. Ces valeurs sont donc des patients **réellement à risque** (âgés, diabétiques, obèses), pas des erreurs de saisie : les supprimer ferait disparaître une partie des cas positifs. Nous les gardons ; la standardisation limite leur poids dans les modèles linéaires et les arbres y sont insensibles.`),
  p("En résumé, le prétraitement retenu est : imputation de l'IMC par la médiane + indicatrice bmi_missing ; standardisation (centrage-réduction) des trois variables numériques ; encodage one-hot des variables qualitatives (avec suppression d'une modalité de référence pour les modèles statistiques non régularisés, afin d'éviter la colinéarité parfaite avec la constante) ; « Unknown » du tabac gardé comme modalité à part entière."),
);

// ---------- 3 ----------
const c = Object.fromEntries(coefs.map((r) => [r[0], r.slice(1).map(Number)]));
const orRow = (k, label) => [label, f(c[k][0], 3), f(c[k][3], 2), `[${f(c[k][4], 2)} ; ${f(c[k][5], 2)}]`, pv(c[k][2])];
add(h1("3. Modèle statistique de référence"),
  h2("3.1 Régression logistique"),
  p("Le modèle de référence est une régression logistique estimée par maximum de vraisemblance avec statsmodels, sur toutes les variables :"),
  eq("P(Y = 1 | x) = σ(β₀ + β₁x₁ + … + βₚxₚ),   avec σ(z) = 1 / (1 + e⁻ᶻ)"),
  p(`Le pseudo-R² de McFadden vaut ${f(R.logit_pseudo_r2, 3)} (AIC = ${f(R.logit_aic, 1)}, BIC = ${f(R.logit_bic, 1)}). Les variables numériques étant standardisées, leurs odds ratios (OR = e^β) correspondent à une augmentation d'**un écart-type**.`),
  ...table(["Variable", "β", "OR", "IC 95 % de l'OR", "p-valeur"],
    coefs.filter((r) => r[0] !== "const").map((r) => [r[0], f(+r[1], 3), f(+r[4], 2), `[${f(+r[5], 2)} ; ${f(+r[6], 2)}]`, pv(+r[3])]),
    [3100, 1300, 1200, 2200, 1200], "Coefficients de la régression logistique complète (train)"),
  ...fig("logit_or", "Odds ratios et intervalles de confiance à 95 % (échelle logarithmique)", 430),
  h3("Interprétation des coefficients"),
  bullet(`**Âge** : OR = ${f(R.OR_age_per_sd, 2)} par écart-type (soit ${f(R.sd_age, 1)} ans), IC 95 % [${f(R.OR_age_ci[0], 2)} ; ${f(R.OR_age_ci[1], 2)}]. Toutes choses égales par ailleurs, vieillir de ${f(R.sd_age, 0)} ans multiplie la cote d'AVC par environ ${f(R.OR_age_per_sd, 1)}. C'est de loin l'effet le plus fort et le plus significatif.`),
  bullet(`**Hypertension** : OR = ${f(R.OR_hyper, 2)} [${f(R.OR_hyper_ci[0], 2)} ; ${f(R.OR_hyper_ci[1], 2)}] : à âge égal, un hypertendu a une cote d'AVC environ ${f(R.OR_hyper, 1)} fois plus élevée.`),
  bullet(`**Glycémie** : OR = ${f(R.OR_gluc, 2)} [${f(R.OR_gluc_ci[0], 2)} ; ${f(R.OR_gluc_ci[1], 2)}] par écart-type : effet positif et significatif, cohérent avec le rôle connu du diabète.`),
  bullet(`**IMC manquant** (bmi_missing) : effet très fort et significatif. Ce n'est pas un effet médical : c'est un biais de collecte (l'IMC est plus souvent absent chez les patients ayant eu un AVC). Nous en reparlons dans les limites.`),
  bullet(`**Maladie cardiaque** : OR = ${f(R.OR_heart, 2)}, non significatif (p = ${f(R.p_heart, 2)}) alors que le taux brut d'AVC est 3,7 fois plus élevé chez ces patients. Son effet est **absorbé par l'âge** (confusion) : les patients cardiaques sont surtout des personnes âgées.`),
  bullet("**Genre, statut marital, type de travail, lieu de résidence, tabac** : aucun effet significatif une fois l'âge pris en compte. L'effet apparent du mariage dans l'analyse univariée vient lui aussi de l'âge."),
  h2("3.2 Vérification des hypothèses"),
  bullet("**Indépendance des observations** : chaque ligne correspond à un patient différent (pas de mesures répétées), l'hypothèse est raisonnable."),
  bullet(`**Linéarité du logit** (test de Box-Tidwell : on ajoute x·ln(x) pour chaque variable continue, un terme significatif indique une non-linéarité) : p = ${f(R.box_tidwell.age_x_ln, 3)} pour l'âge, ${f(R.box_tidwell.avg_glucose_level_x_ln, 3)} pour la glycémie, ${f(R.box_tidwell.bmi_x_ln, 3)} pour l'IMC. Aucun terme n'est significatif au seuil de 5 % : la linéarité sur l'échelle du logit est acceptable. La relation très non linéaire observée en probabilité (figure 3) est donc bien captée par la fonction sigmoïde.`),
  bullet("**Multicolinéarité** : VIF tous inférieurs à 10 (section 2.2)."),
  bullet(`**Points influents** : la distance de Cook maximale vaut ${f(R.cook_max, 3)}, bien en dessous de 1 ; ${R.cook_n_gt} observations dépassent le seuil indicatif 4/n (ce seuil est très sensible avec une cible rare : la plupart sont simplement des patients ayant eu un AVC). Aucune observation ne domine l'estimation.`),
  ...fig("logit_assumptions", "Distances de Cook et logit empirique par décile d'âge"),
  p("L'homoscédasticité et la normalité des résidus ne s'appliquent pas à la régression logistique : la variance de Y est imposée par la loi de Bernoulli (p(1 − p)). Pour vérifier ces hypothèses comme le demande le sujet, nous avons estimé en complément une régression linéaire."),
  h2("3.3 Régression linéaire complémentaire (cible : IMC)"),
  p(`Nous modélisons l'IMC (patients où il est mesuré) en fonction des autres variables par moindres carrés ordinaires. Le R² vaut ${f(R.ols_r2, 3)} sur le train et ${f(R.ols_r2_test, 3)} sur le test (RMSE test = ${f(R.ols_rmse_test, 2)} kg/m²) : l'IMC n'est que partiellement expliqué par ces variables. Ce modèle sert aussi de référence pour la régression linéaire from scratch.`),
  ...fig("ols_assumptions", "Diagnostics de la régression linéaire : résidus, QQ-plot, scale-location"),
  bullet(`**Homoscédasticité** : test de Breusch-Pagan p ${R.ols_bp_p < 0.001 ? "< 0,001" : "= " + f(R.ols_bp_p, 3)} : la variance des résidus n'est pas constante, l'hypothèse est rejetée.`),
  bullet(`**Normalité** : test de Jarque-Bera p ${R.ols_jb_p < 0.001 ? "< 0,001" : "= " + f(R.ols_jb_p, 3)}, asymétrie des résidus ${f(R.ols_resid_skew, 2)} : la queue droite (IMC très élevés) est trop lourde, la normalité est rejetée.`),
  bullet(`**Indépendance** : statistique de Durbin-Watson = ${f(R.ols_dw, 2)}, proche de 2, pas d'autocorrélation.`),
  p("Avec plus de 3 800 observations, les coefficients restent bien estimés (théorème central limite), mais les intervalles de confiance classiques sont trop optimistes : il faudrait des erreurs standard robustes (HC3) ou une transformation log de l'IMC."),
  h2("3.4 Performance de la logistique de référence"),
  p(`En validation croisée stratifiée à 5 plis répétée 3 fois sur le train, la logistique complète obtient une **AUC ROC de ${f(R.logit_cv_auc[0], 3)} ± ${f(R.logit_cv_auc[1], 3)}** et une **PR-AUC de ${f(R.logit_cv_ap[0], 3)} ± ${f(R.logit_cv_ap[1], 3)}** (la PR-AUC d'un modèle aléatoire vaut ${f(R.prevalence, 3)}, la prévalence). Nous ne regardons pas l'accuracy, qui récompense un modèle qui ne détecte aucun AVC.`),
);

// ---------- 4 ----------
const lrRow = (r) => [f(r.lr, 2), r.iter, f(r["NLL finale"], 4), r["écart à NLL*"] < 1e-4 ? r["écart à NLL*"].toExponential(1).replace(".", ",") : f(r["écart à NLL*"], 4), r["diverge/oscille"] ? "oui" : "non"];
add(h1("4. Implémentation from scratch"),
  p("Le fichier src/scratch.py implémente les deux régressions avec NumPy uniquement (aucune bibliothèque de machine learning). Nous validons chaque implémentation en comparant ses coefficients à ceux de statsmodels sur les mêmes données."),
  h2("4.1 Régression linéaire par moindres carrés"),
  p("On cherche β qui minimise ‖y − Xβ‖². Deux méthodes sont codées :"),
  bullet("**Solution analytique** : les équations normales XᵀXβ = Xᵀy sont résolues par **décomposition QR** (X = QR, puis Rβ = Qᵀy par remontée). On évite volontairement d'inverser XᵀX, car le conditionnement de XᵀX est le carré de celui de X : la QR est plus stable numériquement."),
  bullet("**Descente de gradient** sur J(β) = ‖y − Xβ‖² / 2n, de gradient ∇J = −Xᵀ(y − Xβ)/n, avec un taux d'apprentissage fixe."),
  p(`Sur la tâche IMC de la partie 3.3, l'écart maximal entre nos coefficients et ceux de statsmodels est de ${R.lin_diff_qr_sm.toExponential(1).replace(".", ",")} pour la QR (précision machine) et de ${R.lin_diff_gd_sm.toExponential(1).replace(".", ",")} pour la descente de gradient (${R.lin_gd_iter} itérations, lr = 0,1). Les erreurs standard calculées par σ²(XᵀX)⁻¹ = σ²R⁻¹R⁻ᵀ coïncident aussi (écart ${R.lin_diff_se.toExponential(1).replace(".", ",")}).`),
  h2("4.2 Régression logistique par maximum de vraisemblance"),
  p("La log-vraisemblance négative moyenne et ses dérivées s'écrivent, avec pᵢ = σ(xᵢᵀβ) :"),
  eq("NLL(β) = (1/n) Σ [ log(1 + e^{xᵢᵀβ}) − yᵢ xᵢᵀβ ]"),
  eq("∇NLL = (1/n) Xᵀ(p − y)        H = (1/n) Xᵀ W X,  W = diag(pᵢ(1 − pᵢ))"),
  p("La NLL est convexe (H est semi-définie positive), donc tout minimum local est global. Deux algorithmes sont implémentés :"),
  bullet("**Descente de gradient** : β ← β − η ∇NLL. Coût par itération O(np)."),
  bullet("**Newton-Raphson** (équivalent à IRLS) : β ← β − H⁻¹∇NLL. Coût par itération O(np²) pour construire H plus O(p³) pour résoudre le système, mais convergence **quadratique**."),
  p("Pour la stabilité numérique, log(1 + eᶻ) est calculé avec logaddexp et la sigmoïde avec deux formules selon le signe de z (on n'évalue jamais l'exponentielle d'un grand nombre positif). La matrice de covariance asymptotique est l'inverse de l'information de Fisher, (XᵀWX)⁻¹, ce qui donne les erreurs standard."),
  h3("Validation et convergence"),
  p(`Newton converge en **${R.newton_iter} itérations** (${f(1000 * R.newton_time, 1)} ms) avec un écart maximal de ${R.logit_diff_newton_sm.toExponential(1).replace(".", ",")} aux coefficients de statsmodels ; les erreurs standard coïncident à ${R.logit_diff_se.toExponential(1).replace(".", ",")} près. La descente de gradient (η = 1) a besoin de **${R.gd_iter} itérations** (${f(R.gd_time, 1)} s) pour atteindre une norme de gradient de 10⁻⁶, et reste à ${R.logit_diff_gd_sm.toExponential(1).replace(".", ",")} des coefficients optimaux. Nous avons aussi recodé l'AUC (statistique de Mann-Whitney par les rangs) : écart à scikit-learn ${R.auc_scratch_vs_sklearn.toExponential(0).replace(".", ",")}.`),
  ...fig("scratch_convergence", "Convergence : écart à la NLL optimale et norme du gradient (échelles log)"),
  p("La figure montre les deux régimes : la descente de gradient a une convergence **linéaire** (l'erreur diminue d'un facteur constant à chaque itération, donc une droite en échelle log), alors que Newton a une convergence **quadratique** : après quelques itérations, le nombre de chiffres exacts double à chaque pas."),
  h2("4.3 Sensibilité au taux d'apprentissage"),
  ...table(["η", "itérations", "NLL finale", "écart à NLL*", "oscille / diverge"], lr.map(lrRow), [1200, 1500, 1800, 2000, 2000], "Descente de gradient après 3 000 itérations au plus, selon le taux d'apprentissage"),
  ...fig("scratch_lr", "Effet du taux d'apprentissage sur la convergence", 430),
  p("Un taux trop petit converge très lentement (η = 0,01 est encore loin de l'optimum après 3 000 itérations). Le meilleur compromis est autour de η = 1 à 5. Au-delà, les pas dépassent le minimum : pour une fonction de gradient L-lipschitzien, la descente de gradient converge si η < 2/L, et ici L est la plus grande valeur propre de XᵀWX/n. Avec η = 20 l'algorithme oscille, et avec η = 60 il diverge."),
  h2("4.4 Stabilité numérique et complexité"),
  p(`Sans standardisation, le conditionnement de la matrice de conception passe de ${f(R.cond_scaled, 1)} à ${f(R.cond_raw, 0)}. Newton, qui utilise la courbure, converge toujours (${R.newton_raw_iter} itérations). La descente de gradient, elle, doit prendre un taux 10 000 fois plus petit pour ne pas diverger (η = 10⁻⁴) et n'a toujours pas convergé après 50 000 itérations (écart de NLL restant ${f(R.gd_raw_gap, 3)}) : la standardisation est indispensable pour les méthodes de premier ordre.`),
  ...table(["n", "Newton (ms / itération)", "GD (ms / itération)"], R.time_table.map((r) => [r.n, f(r["Newton (ms/it)"], 3), f(r["GD (ms/it)"], 3)]), [2000, 3500, 3500], `Temps mesuré par itération (p = ${R.p_features} paramètres)`),
  p(`Le temps par itération croît avec n pour les deux méthodes, à peu près linéairement pour les plus grandes tailles (pour n petit, les coûts fixes de NumPy dominent), comme prévu par les complexités O(np) et O(np²). Avec p = ${R.p_features}, une itération de Newton coûte quelques fois plus qu'une itération de gradient, mais il en faut des milliers de fois moins : Newton est clairement préférable ici. Il deviendrait trop coûteux pour un très grand nombre de variables (inversion O(p³) et stockage O(p²)), où l'on préférerait la descente de gradient stochastique ou L-BFGS.`),
);

// ---------- 5 ----------
add(h1("5. Sélection de modèle et régularisation"),
  h2("5.1 Sélection pas à pas"),
  p("Les méthodes forward (on part du modèle vide et on ajoute la variable qui améliore le plus le critère), backward (on part du modèle complet et on retire) et stepwise (forward avec possibilité de retirer à chaque étape) ont été implémentées dans src/selection.py. Les indicatrices d'une même variable qualitative entrent ou sortent ensemble. Le critère est l'AIC (−2 log L + 2k) ou le BIC (−2 log L + k log n), le BIC pénalisant plus fortement la complexité."),
  ...table(["Méthode", "Critère", "Variables retenues"], [
    ["forward", "AIC", R.stepwise.forward_aic.join(", ")], ["forward", "BIC", R.stepwise.forward_bic.join(", ")],
    ["backward", "AIC", R.stepwise.backward_aic.join(", ")], ["backward", "BIC", R.stepwise.backward_bic.join(", ")],
    ["stepwise", "AIC", R.stepwise.both_aic.join(", ")], ["stepwise", "BIC", R.stepwise.both_bic.join(", ")],
  ], [1600, 1200, 6200], "Résultats de la sélection pas à pas"),
  p("Les trois directions donnent exactement les mêmes variables pour un critère donné, ce qui rend la sélection crédible. Le BIC garde l'âge, la glycémie et l'indicatrice d'IMC manquant ; l'AIC ajoute l'hypertension."),
  h2("5.2 Régularisation Ridge et Lasso"),
  p("La régularisation ajoute une pénalité à la log-vraisemblance : λΣβⱼ² pour Ridge (L2), qui rétrécit tous les coefficients, et λΣ|βⱼ| pour Lasso (L1), qui en met certains exactement à zéro et fait donc de la sélection. Dans scikit-learn, C = 1/λ. C est choisi par validation croisée (5 plis × 3 répétitions) en minimisant la log-loss."),
  ...fig("regularization_paths", "Chemins de régularisation : coefficients en fonction de C (le trait pointillé indique le C retenu)"),
  p(`Quand C diminue (pénalité forte), tous les coefficients tendent vers 0. Avec Lasso, l'âge est la dernière variable à disparaître ; avant lui disparaissent dans l'ordre l'hypertension, l'indicatrice bmi_missing puis la glycémie : on retrouve les mêmes variables que la sélection pas à pas. Au C optimal, le Lasso garde ${R.lasso_kept.length} coefficients non nuls sur 15 (${R.lasso_kept.join(", ")}).`),
  h2("5.3 Comparaison et choix du modèle"),
  ...table(["Modèle", "nb coefs", "AIC", "BIC", "AUC CV", "PR-AUC CV", "log-loss CV"],
    sel.map((r) => [r["modèle"], r["nb coefs"], r.AIC === null || Number.isNaN(r.AIC) ? "–" : f(r.AIC, 1), r.BIC === null || Number.isNaN(r.BIC) ? "–" : f(r.BIC, 1), `${f(r["AUC CV"], 3)} ± ${f(r["AUC sd"], 3)}`, f(r["PR-AUC CV"], 3), f(r["log-loss CV"], 4)]),
    [2600, 900, 1000, 1000, 1500, 1100, 1100], "Comparaison des modèles linéaires (validation croisée 5 plis × 3 sur le train)"),
  p(`Tous les modèles ont des AUC en validation croisée très proches : les différences sont bien plus petites que l'écart-type entre plis (≈ 0,02). Les modèles réduits ont même une PR-AUC et une log-loss légèrement meilleures que le modèle complet, signe que les variables supplémentaires ajoutent surtout du bruit (variance). **Nous retenons le modèle stepwise BIC** (3 variables : ${R.final_vars.join(", ")}) : il a le meilleur BIC, des performances équivalentes aux autres, et il est le plus simple à interpréter et à utiliser en pratique (trois informations à recueillir). L'hypertension, gardée par l'AIC, a un effet réel mais n'améliore pas la prédiction en validation croisée.`),
);

// ---------- 6 ----------
add(h1("6. Modèles de machine learning avancés"),
  p("Nous comparons quatre modèles de familles différentes, chacun dans un Pipeline avec le même prétraitement :"),
  bullet("**Random Forest** : moyenne de nombreux arbres profonds construits sur des échantillons bootstrap, ce qui réduit la variance ;"),
  bullet("**Gradient Boosting (LightGBM)** : arbres peu profonds ajoutés un par un pour corriger les erreurs des précédents, ce qui réduit le biais ;"),
  bullet("**SVM à noyau gaussien (RBF)** : frontière non linéaire à marge maximale ;"),
  bullet("**k plus proches voisins** : méthode non paramétrique fondée sur la distance (d'où la standardisation)."),
  p("Les hyperparamètres sont optimisés par recherche en grille avec validation croisée stratifiée à 5 plis, en maximisant la **PR-AUC**, plus informative que l'AUC ROC quand la classe positive est rare. Le déséquilibre est traité par **pondération des classes** (class_weight = « balanced », ou scale_pos_weight pour LightGBM) plutôt que par sur-échantillonnage, qui dupliquerait les mêmes 200 AVC et favoriserait le surapprentissage."),
  ...table(["Modèle", "Meilleurs hyperparamètres", "PR-AUC train", "PR-AUC CV", "Écart"],
    ["Random Forest", "LightGBM", "SVM (RBF)", "k-NN"].map((m) => [m, hp(m), f(tun[m]["PR-AUC train"], 3), `${f(tun[m]["PR-AUC CV"], 3)} ± ${f(tun[m]["sd CV"], 3)}`, f(tun[m]["écart (variance)"], 3)]),
    [1500, 4100, 1100, 1400, 900], "Optimisation des hyperparamètres (validation croisée 5 plis, critère PR-AUC)"),
  h2("6.1 Analyse biais / variance"),
  ...fig("learning_curves", "Courbes d'apprentissage (AUC ROC sur le train et en validation)"),
  ...fig("validation_curves", "Courbes de validation pour l'hyperparamètre principal de chaque modèle"),
  bullet(`**Random Forest** : l'AUC d'entraînement est presque de 1 alors que l'AUC de validation plafonne (écart de ${f(R.lc_gap["Random Forest"], 2)} sur la courbe d'apprentissage) : modèle à **forte variance**. La recherche a retenu des feuilles d'au moins ${tun["Random Forest"]["meilleurs hyperparamètres"].min_samples_leaf} patients pour limiter ce surapprentissage. La courbe de validation montre que la profondeur ne change presque pas l'AUC de validation (≈ 0,83) alors que l'AUC d'entraînement monte jusqu'à 1 : des arbres plus profonds n'apportent que de la variance.`),
  bullet(`**LightGBM** : la grille retient le modèle le plus simple qu'elle contient (${hp("LightGBM")}), à la borne inférieure de la grille pour le nombre d'arbres et le taux d'apprentissage. L'écart train/validation est faible (${f(R.lc_gap.LightGBM, 2)}) : biais et variance sont équilibrés. Dès que le nombre de feuilles augmente, l'AUC de validation baisse : le surapprentissage arrive vite avec seulement ~200 cas positifs.`),
  bullet(`**SVM** : écart modéré (${f(R.lc_gap["SVM (RBF)"], 2)}). Avec un C très grand, la frontière suit les points d'entraînement et la validation se dégrade ; avec un C trop petit, le modèle est trop rigide (biais).`),
  bullet(`**k-NN** : avec k = 1 le modèle apprend par cœur (AUC train = 1, validation faible) ; il faut un k très grand (${tun["k-NN"]["meilleurs hyperparamètres"].n_neighbors}) pour lisser suffisamment. Même ainsi, il reste le moins bon : la distance euclidienne traite toutes les variables de la même façon, alors que seul l'âge est vraiment informatif (malédiction de la dimension).`),
  p("Pour la plupart des modèles, la courbe de validation continue de monter légèrement avec la taille du train : **plus de données (surtout plus de cas d'AVC) améliorerait les performances**, davantage qu'un modèle plus complexe."),
);

// ---------- 7 ----------
const testRow = (m) => [m, `${f(T[m]["ROC-AUC"], 3)} [${f(T[m]["AUC IC95"][0], 2)} ; ${f(T[m]["AUC IC95"][1], 2)}]`, `${f(T[m]["PR-AUC"], 3)} [${f(T[m]["PR-AUC IC95"][0], 2)} ; ${f(T[m]["PR-AUC IC95"][1], 2)}]`, f(T[m].F1, 3), f(T[m].Rappel, 2), f(T[m]["Précision"], 2), f(T[m]["Bal. acc."], 3), f(T[m].Brier, 4), f(T[m].Seuil, 2)];
add(h1("7. Évaluation expérimentale"),
  p(`Tous les modèles sont réentraînés sur le train complet puis évalués **une seule fois** sur le jeu de test (${R.n_test} patients, ${R.pos_test} AVC). Pour les métriques qui dépendent d'un seuil (F1, rappel, précision), le seuil est choisi pour maximiser le F1 sur des prédictions hors échantillon du train (validation croisée), jamais sur le test. Les intervalles de confiance à 95 % sont obtenus par bootstrap stratifié du test (1 000 rééchantillonnages).`),
  ...table(["Modèle", "AUC ROC [IC 95 %]", "PR-AUC [IC 95 %]", "F1", "Rappel", "Précision", "Bal. acc.", "Brier", "Seuil"],
    names.map(testRow), [1500, 1650, 1650, 650, 750, 850, 800, 750, 650], "Performances sur le jeu de test"),
  ...fig("roc_pr_test", "Courbes ROC et Precision-Recall sur le jeu de test"),
  p(`Les cinq modèles obtiennent des AUC entre ${f(Math.min(...names.map((m) => T[m]["ROC-AUC"])), 2)} et ${f(Math.max(...names.map((m) => T[m]["ROC-AUC"])), 2)}, avec des intervalles de confiance larges (environ ± 0,06) qui se recouvrent tous : avec seulement ${R.pos_test} AVC dans le test, **aucun modèle n'est significativement meilleur que la logistique**. Le bootstrap apparié de la différence d'AUC avec la logistique le confirme : ${["Random Forest", "LightGBM", "SVM (RBF)", "k-NN"].map((m) => `${m} ${f(diff[m][0], 3)} [${f(diff[m][1], 3)} ; ${f(diff[m][2], 3)}]`).join(" ; ")}. Seul le k-NN est significativement moins bon que la logistique (son intervalle est entièrement négatif).`),
  p(`Les PR-AUC (≈ 0,2) sont environ quatre fois supérieures au hasard (${f(R.pos_test / R.n_test, 3)}) mais restent modestes : au seuil choisi, le meilleur F1 est obtenu par **${bestF1}** (F1 = ${f(T[bestF1].F1, 3)}, rappel ${pct(T[bestF1].Rappel, 0)}, précision ${pct(T[bestF1]["Précision"], 0)}). Concrètement, le modèle détecte environ un AVC sur deux, avec deux à trois fausses alertes pour une vraie. Pour un usage de dépistage, on choisirait plutôt un seuil plus bas qui augmente le rappel, au prix de plus de fausses alertes (voir la courbe PR).`),
  ...fig("confusion_matrices", "Matrices de confusion sur le test au seuil choisi"),
  h2("7.1 Robustesse"),
  ...fig("robustness", "Robustesse : bruit gaussien ajouté aux variables numériques du test (gauche) et entraînement sur une fraction du train (droite)"),
  bullet(`**Bruit sur les mesures** : avec un bruit d'écart-type égal à 0,5 écart-type de chaque variable, l'AUC de la logistique passe de ${f(noise["Logistique (BIC)"][0], 3)} à ${f(noise["Logistique (BIC)"][3], 3)}, celle de LightGBM de ${f(noise.LightGBM[0], 3)} à ${f(noise.LightGBM[3], 3)}. Les performances se dégradent progressivement, sans effondrement ; au niveau de bruit maximal (1 écart-type), tous les modèles perdent entre 0,03 et 0,07 point d'AUC, ce qui correspond surtout à un âge mal mesuré.`),
  bullet(`**Sous-échantillonnage** : entraînée sur 10 % du train seulement (≈ 400 patients, une vingtaine d'AVC), la logistique garde une AUC de ${f(sub["Logistique (BIC)"][0], 3)}, quasiment identique à celle obtenue avec tout le train (${f(sub["Logistique (BIC)"][4], 3)}). Les modèles flexibles perdent beaucoup plus (Random Forest ${f(sub["Random Forest"][0], 3)}, LightGBM ${f(sub.LightGBM[0], 3)}, SVM ${f(sub["SVM (RBF)"][0], 3)}) : ils ont besoin de plus de données pour estimer leurs nombreux paramètres. C'est l'illustration directe du compromis biais/variance.`),
);

// ---------- 8 ----------
const pl = permTop("LightGBM"), plog = permTop("Logistique (BIC)");
add(h1("8. Interprétabilité et analyse critique"),
  h2("8.1 Importance des variables"),
  ...fig("permutation_importance", "Importance par permutation sur le test (baisse d'AUC quand on mélange une variable)", 480),
  p(`L'importance par permutation est calculée sur le test (30 répétitions) : on mélange une variable et on mesure la baisse d'AUC. Pour les trois modèles, l'âge domine très largement (baisse d'AUC de ${f(perm["Logistique (BIC)"].age, 3)} pour la logistique, ${f(perm.LightGBM.age, 3)} pour LightGBM, ${f(perm["Random Forest"].age, 3)} pour la Random Forest). Viennent ensuite, très loin derrière, la glycémie et l'indicatrice bmi_missing ; LightGBM utilise aussi un peu ever_married (${f(perm.LightGBM.ever_married, 3)}), qui est surtout un indicateur indirect de l'âge. Les autres variables ont une importance proche de zéro. Ce résultat est cohérent avec la sélection de variables (partie 5) et avec les connaissances médicales : l'âge, l'hypertension et le diabète (glycémie) sont des facteurs de risque d'AVC bien établis.`),
  ...fig("pdp_lgbm", "Dépendance partielle de LightGBM pour l'âge, la glycémie et l'IMC"),
  p("Les courbes de dépendance partielle montrent ce que le modèle a appris : le risque prédit est plat jusqu'à environ 45 ans puis augmente fortement ; il augmente aussi par paliers au-delà d'une glycémie d'environ 160 mg/dL (zone diabétique) ; l'IMC n'a presque pas d'effet. Ces formes sont médicalement plausibles et proches de ce que la logistique représente avec la sigmoïde, ce qui explique pourquoi le boosting n'apporte pas de gain."),
  ...fig("calibration", "Courbes de calibration sur le test", 400),
  p("La calibration indique si une probabilité prédite de 20 % correspond bien à 20 % d'AVC observés. La logistique et le SVM (dont les probabilités sont recalibrées par la méthode de Platt intégrée à scikit-learn) sont proches de la diagonale. LightGBM sous-estime un peu le risque des patients les plus à risque (prédictions tassées vers la moyenne par le faible taux d'apprentissage). La Random Forest, entraînée avec repondération des classes, surestime fortement le risque : la repondération améliore le rappel mais déforme les probabilités. Si l'on veut communiquer un risque chiffré à un médecin, il faudrait les recalibrer (méthode de Platt ou régression isotonique)."),
  h2("8.2 Limites"),
  bullet("**Données** : l'origine du jeu Kaggle n'est pas documentée (pas d'hôpital, de pays ni de période indiqués), certaines valeurs sont surprenantes (enfants de moins d'un an, IMC de 97) et nous ne pouvons pas vérifier sa qualité. Les conclusions ne sont pas généralisables telles quelles à une population réelle."),
  bullet("**Étude transversale** : la cible indique si le patient **a eu** un AVC, et les variables sont mesurées au même moment. On ne prédit donc pas un risque futur, et certaines variables peuvent être des conséquences de l'AVC (traitement, arrêt du tabac, IMC non mesuré). Les liens trouvés sont des associations, pas des causes."),
  bullet(`**Biais de collecte** : l'indicatrice bmi_missing fait partie des variables les plus prédictives. C'est un artefact de la façon dont les données ont été remplies : un modèle déployé apprendrait à repérer « les dossiers incomplets » plutôt que les patients à risque. Il faudrait la retirer, ou comprendre pourquoi l'IMC manque.`),
  bullet(`**Petit nombre de cas positifs** : environ 250 AVC au total et ${R.pos_test} dans le test. Les intervalles de confiance sont larges et les différences entre modèles ne sont pas significatives.`),
  bullet(`**Équité** : sur le test, l'AUC est un peu plus faible chez les hommes que chez les femmes et chez les ruraux que chez les urbains (${R.subgroups.map((g) => `${g.groupe} : ${f(g["AUC logistique"], 2)}`).join(", ")}), mais les effectifs d'AVC par groupe (20 à 30) sont trop petits pour conclure.`),
  bullet("**Variables manquantes** : des facteurs majeurs (cholestérol, fibrillation auriculaire, antécédents familiaux, activité physique) sont absents, ce qui limite la performance atteignable quel que soit le modèle."),
  h2("8.3 Améliorations possibles"),
  bullet("Fusionner avec d'autres sources (par exemple Framingham Heart Study ou des données hospitalières) pour avoir plus de cas positifs et des variables cliniques supplémentaires."),
  bullet("Utiliser une validation imbriquée (nested CV) pour estimer la performance sans aucun biais de sélection des hyperparamètres."),
  bullet("Recalibrer les probabilités et choisir le seuil selon un coût explicite (coût d'un AVC non détecté contre coût d'un examen inutile), en accord avec des médecins."),
  bullet("Imputer l'IMC par imputation multiple, modéliser l'âge par des splines dans la logistique, et utiliser des valeurs de Shapley (SHAP) pour expliquer chaque prédiction individuelle."),
);

// ---------- conclusion ----------
add(h1("Conclusion"),
  p(`Nous avons mené une démarche complète sur la prédiction de l'AVC : exploration des données (déséquilibre, valeurs manquantes non aléatoires, colinéarité avec l'âge, séparation quasi complète d'une modalité), modèle logistique de référence avec vérification des hypothèses, implémentations from scratch validées à la précision machine, sélection de variables et régularisation, puis comparaison de quatre modèles de machine learning sur un jeu de test indépendant.`),
  p(`Le résultat principal est que **le modèle le plus simple est aussi bon que les modèles complexes** : une régression logistique à trois variables (âge, glycémie, IMC manquant) atteint une AUC de ${f(T["Logistique (BIC)"]["ROC-AUC"], 3)} sur le test, au niveau de LightGBM (${f(T.LightGBM["ROC-AUC"], 3)}) et du SVM (${f(T["SVM (RBF)"]["ROC-AUC"], 3)}), tout en étant plus robuste au manque de données, mieux calibrée que les modèles à arbres et directement interprétable. Avec si peu de cas positifs, la limite vient des données et non du modèle. L'âge explique l'essentiel du risque, suivi de la glycémie et de l'hypertension, ce qui est cohérent avec la médecine. Avant tout usage réel, il faudrait corriger le biais lié à l'IMC manquant et valider le modèle sur des données de source connue.`),
  h1("Annexe – Reproduire les résultats"),
  p("Le dépôt https://github.com/elhamiikram/projet-ml-avc contient le jeu de données (data/stroke.csv), le code (src/), le notebook exécuté (projet_avc.ipynb) et sa version script (notebook_src.py). Après « pip install -r requirements.txt », la commande « python notebook_src.py » (ou « Run All » dans le notebook) régénère toutes les figures dans figures/ et tous les chiffres de ce rapport dans results/results.json. Toutes les étapes aléatoires utilisent la graine 42."),
);

const doc = new Document({
  creator: "Ikram EL HAMI, Khadija IDRISSI, Hatim EL MOUJAREB",
  title: "Projet d'apprentissage automatique – Prédiction de l'AVC",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 30, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 25, bold: true, color: "2F5496" }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 22, bold: true, italics: true }, paragraph: { spacing: { before: 160, after: 80 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  features: { updateFields: true },
  sections: [{
    properties: { page: { margin: { top: 1300, bottom: 1300, left: 1300, right: 1300 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "777777" })] })] }) },
    children: body,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(OUT, b); console.log("ok", OUT); });
