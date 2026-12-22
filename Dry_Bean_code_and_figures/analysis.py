# %% [markdown]
# # AID 311 Mathematics of Data Science: Dry Bean classification
# Jamal Elshenawy, ID 320240181, Section 4, AID
#
# **Research question:** How accurately can the variety of a dry bean (7 classes) be predicted from 16 shape measurements taken from images, and how much of that information survives dimensionality reduction?
#
# Put the dataset file (`Dry_Bean_Dataset.xlsx`, `.csv`, `.arff` or the downloaded `.zip`) next to this notebook and run all cells.

# %%
import glob, io, json, os, zipfile
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, ConfusionMatrixDisplay, confusion_matrix)
SEED = 42
os.makedirs("figures", exist_ok=True); os.makedirs("tables", exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
R = {}  # key numbers, saved at the end

def savefig(name):
    plt.tight_layout(); plt.savefig(f"figures/{name}.png", dpi=200, bbox_inches="tight"); plt.show()

def savetab(df, name, show=True):
    df.to_csv(f"tables/{name}.csv")
    if show: display(df)

# %% [markdown]
# ## 1. Dataset

# %%
def read_any(path):
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.lower().endswith((".xlsx", ".csv", ".arff")))
            data = io.BytesIO(z.read(name))
    else:
        name, data = path, path
    if name.lower().endswith(".xlsx"): return pd.read_excel(data)
    if name.lower().endswith(".csv"): return pd.read_csv(data)
    text = (data.getvalue().decode() if isinstance(data, io.BytesIO) else open(data).read()).splitlines()
    cols = [l.split()[1] for l in text if l.lower().startswith("@attribute")]
    start = next(i for i, l in enumerate(text) if l.lower().startswith("@data")) + 1
    return pd.read_csv(io.StringIO("\n".join(text[start:])), names=cols)

files = sorted(f for p in ("*ry*ean*.xlsx", "*ry*ean*.csv", "*ry*ean*.arff", "*ry*ean*.zip")
               for f in glob.glob(p))
assert files, "Dataset file not found next to the notebook."
raw = read_any(files[0])
target = "Class"
features = [c for c in raw.columns if c != target]
print(files[0], raw.shape)
R["n_rows_raw"], R["n_features"], R["n_classes"] = len(raw), len(features), int(raw[target].nunique())
display(raw.head())

# %% [markdown]
# ## 2. Data preparation and exploration
# ### 2.1 Quality checks

# %%
quality = pd.DataFrame({"dtype": raw.dtypes.astype(str), "missing": raw.isna().sum(),
                        "unique": raw.nunique()})
savetab(quality, "quality_checks")
R["missing"] = int(raw.isna().sum().sum())
R["duplicates"] = int(raw.duplicated().sum())
R["non_positive"] = int((raw[features] <= 0).sum().sum())
print("Missing:", R["missing"], "| Exact duplicates:", R["duplicates"], "| Non-positive measurements:", R["non_positive"])

q1, q3 = raw[features].quantile(.25), raw[features].quantile(.75)
out_all = (raw[features] < q1 - 1.5*(q3-q1)) | (raw[features] > q3 + 1.5*(q3-q1))
g = raw.groupby(target)[features]
lo, hi = g.transform("quantile", .25), g.transform("quantile", .75)
out_cls = (raw[features] < lo - 1.5*(hi-lo)) | (raw[features] > hi + 1.5*(hi-lo))
savetab(pd.DataFrame({"outliers_overall": out_all.sum(), "outliers_within_class": out_cls.sum()}), "outliers")

# %% [markdown]
# Exact duplicates are removed **before** splitting, so the same bean cannot appear in both train and test. Outliers are kept: the values are physically possible, and many "overall" outliers are simply a large variety.

# %%
df = raw.drop_duplicates().reset_index(drop=True)
R["n_rows"] = len(df)
desc = df[features].describe().T[["mean", "50%", "std", "min", "max"]].rename(columns={"50%": "median"})
savetab(desc.round(5), "descriptive_statistics")
freq = df[target].value_counts().to_frame("count")
freq["percent"] = (100*freq["count"]/len(df)).round(2)
savetab(freq, "class_frequencies")
R["class_counts"] = freq["count"].to_dict()

# %% [markdown]
# ### 2.2 Train/test split
# The split is stratified 80/20. Everything that learns from data (scaling, feature selection, PCA, tests used for decisions) uses the training set only.

# %%
X, y = df[features], df[target]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=.2, stratify=y, random_state=SEED)
train = X_tr.assign(Class=y_tr)
R["n_train"], R["n_test"] = len(X_tr), len(X_te)
print(X_tr.shape, X_te.shape)

# %% [markdown]
# ### 2.3 Plots

# %%
order = freq.index.tolist()
plt.figure(figsize=(8, 4))
ax = sns.countplot(data=df, x=target, order=order, color="#4C72B0")
ax.bar_label(ax.containers[0]); plt.title("Class distribution"); savefig("01_class_distribution")

fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for ax, col in zip(axes.flat, ["Area", "AspectRation", "roundness", "Compactness"]):
    sns.boxplot(data=train, x=target, y=col, order=order, ax=ax, color="#8fb0d9", fliersize=1)
    ax.set_title(f"{col} by class"); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=30)
savefig("02_boxplots_by_class")

plt.figure(figsize=(8, 6))
sns.scatterplot(data=train, x="Area", y="Compactness", hue=target, hue_order=order, s=8, linewidth=0, palette="colorblind")
plt.title("Size against shape (training set)"); savefig("03_area_vs_compactness")

# %% [markdown]
# ## 3. Mathematical and statistical analysis
# ### 3.1 Correlation and covariance
# Pearson's r measures **linear** association; Spearman's rho measures monotonic association. Neither proves causation, and neither applies to the class label, which is nominal.

# %%
pear, spear = X_tr.corr(), X_tr.corr(method="spearman")
savetab(pear.round(3), "pearson_correlation", show=False)
savetab(spear.round(3), "spearman_correlation", show=False)
savetab(X_tr.cov(), "covariance_matrix", show=False)
plt.figure(figsize=(12, 10))
sns.heatmap(pear, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, annot_kws={"size": 7})
plt.title("Pearson correlation (training set)"); savefig("04_correlation_heatmap")
pairs = pear.where(np.triu(np.ones(pear.shape, bool), 1)).stack()
pairs = pairs[pairs.abs() > .95].sort_values(key=abs, ascending=False)
R["high_corr_pairs"] = [[a, b, round(float(v), 4)] for (a, b), v in pairs.items()]
savetab(pairs.to_frame("pearson_r").round(4), "highly_correlated_pairs")
savetab(train.groupby(target)[features].mean().T.round(6), "class_means")

# %% [markdown]
# ### 3.2 Hypothesis test: one-way ANOVA
# **Question:** does mean `Compactness` differ between bean varieties?
# - H0: all seven class means are equal.
# - H1: at least one class mean differs.
# - Significance level: 0.05.
#
# Assumptions are independent observations, roughly normal values within each class, and equal variances. They are checked below. Welch's ANOVA (no equal variances) and Kruskal-Wallis (no normality) are reported as robustness checks.

# %%
col = "Compactness"
groups = [v[col].values for _, v in train.groupby(target)]
F, p = stats.f_oneway(*groups)
lev = stats.levene(*groups, center="median")
def welch(gs):
    k = len(gs); n = np.array([len(g) for g in gs]); m = np.array([g.mean() for g in gs])
    w = n / np.array([g.var(ddof=1) for g in gs]); mw = (w*m).sum()/w.sum()
    lam = (((1 - w/w.sum())**2)/(n-1)).sum()
    Fw = ((w*(m-mw)**2).sum()/(k-1)) / (1 + 2*(k-2)*lam/(k**2-1))
    d1, d2 = k-1, (k**2-1)/(3*lam)
    return Fw, d1, d2, stats.f.sf(Fw, d1, d2)
Fw, d1, d2, pw = welch(groups)
kw = stats.kruskal(*groups)
grand = train[col].mean()
eta2 = sum(len(g)*(g.mean()-grand)**2 for g in groups) / ((train[col]-grand)**2).sum()
norm = pd.DataFrame([(c, stats.skew(v[col]), stats.kurtosis(v[col]), stats.shapiro(v[col]).pvalue)
                     for c, v in train.groupby(target)], columns=["class", "skew", "excess_kurtosis", "shapiro_p"]).set_index("class")
savetab(norm, "anova_normality_checks")
tests = pd.DataFrame({"statistic": [F, Fw, kw.statistic, lev.statistic],
                      "p_value": [p, pw, kw.pvalue, lev.pvalue]},
                     index=["One-way ANOVA F", "Welch ANOVA F", "Kruskal-Wallis H", "Levene W (equal variances)"])
savetab(tests, "hypothesis_tests")
R["anova"] = dict(feature=col, F=float(F), p=float(p), df1=len(groups)-1, df2=len(train)-len(groups),
                  welch_F=float(Fw), welch_df2=float(d2), welch_p=float(pw), kruskal_H=float(kw.statistic),
                  kruskal_p=float(kw.pvalue), levene_W=float(lev.statistic), levene_p=float(lev.pvalue), eta2=float(eta2))
print(f"eta squared = {eta2:.3f}")

fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for ax, (c, v) in zip(axes.flat, train.groupby(target)):
    stats.probplot(v[col], plot=ax); ax.set_title(c)
axes.flat[-1].axis("off"); savefig("05_qq_plots")

# %% [markdown]
# ## 4. Features and preprocessing
# All 16 measurements are relevant and none is an identifier, but several are nearly copies of each other. A simple filter drops one feature from every pair with |r| > 0.95, keeping the one that comes first. The models are compared on all features, on this reduced set, and on principal components.
#
# Standardisation z = (x − mean)/std is needed because `Area` is in the tens of thousands while the shape factors are below 1. SVM, logistic regression and PCA are all sensitive to scale. The scaler sits inside a pipeline, so it is fitted on training data only.

# %%
upper = pear.abs().where(np.triu(np.ones(pear.shape, bool), 1))
dropped = [c for c in upper.columns if (upper[c] > .95).any()]
reduced = [c for c in features if c not in dropped]
R["dropped"], R["kept"] = dropped, reduced
print("Dropped:", dropped); print("Kept:", reduced)

# %% [markdown]
# ### 4.1 PCA

# %%
sc = StandardScaler().fit(X_tr); Z = sc.transform(X_tr)
pca = PCA().fit(Z)
ev = pca.explained_variance_ratio_; cum = ev.cumsum()
k95 = int(np.searchsorted(cum, .95) + 1)
R["k95"], R["explained_variance"], R["cumulative_variance"] = k95, ev.tolist(), cum.tolist()
idx = np.arange(1, len(ev)+1)
savetab(pd.DataFrame({"explained": ev, "cumulative": cum}, index=[f"PC{i}" for i in idx]), "pca_variance")
plt.figure(figsize=(9, 4)); plt.bar(idx, ev, label="each component"); plt.plot(idx, cum, "o-", color="#c44e52", label="cumulative")
plt.axhline(.95, ls="--", color="grey"); plt.axvline(k95, ls=":", color="grey"); plt.xticks(idx)
plt.xlabel("Principal component"); plt.ylabel("Explained variance ratio"); plt.legend(); plt.title("PCA scree plot")
savefig("06_pca_scree")
load = pd.DataFrame(pca.components_[:k95].T, index=features, columns=[f"PC{i}" for i in range(1, k95+1)])
savetab(load.round(3), "pca_loadings")
P = pca.transform(Z)
plt.figure(figsize=(8, 6))
sns.scatterplot(x=P[:, 0], y=P[:, 1], hue=y_tr.values, hue_order=order, s=8, linewidth=0, palette="colorblind")
plt.xlabel(f"PC1 ({ev[0]:.1%})"); plt.ylabel(f"PC2 ({ev[1]:.1%})"); plt.title("Training beans in the first two components")
savefig("07_pca_2d")

# %% [markdown]
# ### 4.2 SVD
# Writing the standardised training matrix as Z = UΣVᵀ, the rows of Vᵀ are the principal directions and σᵢ²/(n−1) are their variances. By the Eckart-Young theorem, keeping the k largest singular values gives the best rank-k approximation of Z, with relative squared error equal to the sum of the discarded σ² divided by the sum of all σ².

# %%
U, s, Vt = np.linalg.svd(Z, full_matrices=False)
assert np.allclose(s**2/(len(Z)-1), pca.explained_variance_)
err = np.array([np.linalg.norm(Z - (U[:, :k]*s[:k]) @ Vt[:k])**2 / np.linalg.norm(Z)**2 for k in range(1, len(s)+1)])
assert np.allclose(err, 1 - cum, atol=1e-8)
R["singular_values"], R["condition_number"], R["err_k95"] = s.tolist(), float(s[0]/s[-1]), float(err[k95-1])
savetab(pd.DataFrame({"singular_value": s, "relative_squared_error": err}, index=pd.Index(idx, name="k")), "svd_reconstruction")
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
a.semilogy(idx, s, "o-"); a.set_title("Singular values (log scale)"); a.set_xlabel("i")
b.plot(idx, err, "o-"); b.axvline(k95, ls=":", color="grey"); b.set_title("Rank-k relative squared error"); b.set_xlabel("k")
savefig("08_svd")

# %% [markdown]
# ## 5. Modelling and evaluation
# - **Baseline:** always predict the most frequent class.
# - **Logistic regression:** linear decision boundaries.
# - **SVM with RBF kernel:** non-linear boundaries.
#
# Each model is run with all features, the correlation-filtered features and the PCA components. 5-fold stratified cross-validation on the training set chooses between them; the test set is only used to report the result.

# %%
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
models = {"Logistic regression": lambda: LogisticRegression(max_iter=5000),
          "SVM (RBF)": lambda: SVC(C=1.0, gamma="scale")}
reps = {"All 16": (features, False), f"Filtered ({len(reduced)})": (reduced, False), f"PCA ({k95})": (features, True)}
rows, fitted = [], {}
def evaluate(name, rep, est, cols):
    c = cross_validate(est, X_tr[cols], y_tr, cv=cv, scoring=["accuracy", "f1_macro"])
    est.fit(X_tr[cols], y_tr); pred = est.predict(X_te[cols])
    mp, mr, mf, _ = precision_recall_fscore_support(y_te, pred, average="macro", zero_division=0)
    wp, wr, wf, _ = precision_recall_fscore_support(y_te, pred, average="weighted", zero_division=0)
    rows.append(dict(model=name, features=rep, cv_f1_macro=c["test_f1_macro"].mean(), cv_f1_std=c["test_f1_macro"].std(),
                     train_accuracy=accuracy_score(y_tr, est.predict(X_tr[cols])), test_accuracy=accuracy_score(y_te, pred),
                     precision_macro=mp, recall_macro=mr, f1_macro=mf,
                     precision_weighted=wp, recall_weighted=wr, f1_weighted=wf))
    fitted[(name, rep)] = (est, cols, pred)

evaluate("Baseline (majority)", "All 16", DummyClassifier(strategy="most_frequent"), features)
for m, make in models.items():
    for rep, (cols, use_pca) in reps.items():
        steps = [StandardScaler()] + ([PCA(n_components=k95)] if use_pca else []) + [make()]
        evaluate(m, rep, make_pipeline(*steps), cols)
res = pd.DataFrame(rows)
savetab(res.round(4), "model_comparison")
R["results"] = res.to_dict("records")

# %%
best_row = res.iloc[res["cv_f1_macro"].idxmax()]
best_key = (best_row["model"], best_row["features"])
R["best"] = dict(model=best_key[0], features=best_key[1])
print("Chosen by cross-validation:", best_key)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
for ax, m in zip(axes, models):
    cand = res[res.model == m]; rep = cand.loc[cand.cv_f1_macro.idxmax(), "features"]
    pred = fitted[(m, rep)][2]
    ConfusionMatrixDisplay.from_predictions(y_te, pred, labels=order, ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45)
    ax.grid(False); ax.set_title(f"{m}, {rep}")
    savetab(pd.DataFrame(confusion_matrix(y_te, pred, labels=order), index=order, columns=order),
            f"confusion_{m.split()[0].lower()}", show=False)
savefig("09_confusion_matrices")

rep_best = pd.DataFrame(classification_report(y_te, fitted[best_key][2], output_dict=True)).T
savetab(rep_best.round(4), "classification_report_best")
R["per_class"] = rep_best.loc[order].to_dict("index")
cm = pd.DataFrame(confusion_matrix(y_te, fitted[best_key][2], labels=order), index=order, columns=order)
off = cm.where(~np.eye(len(cm), dtype=bool)).stack().sort_values(ascending=False)
R["top_confusions"] = [[a, b, int(v)] for (a, b), v in off.head(5).items()]
R["test_errors"] = int(off.sum())

plt.figure(figsize=(10, 4.5))
plot = res.iloc[1:].melt(id_vars=["model", "features"], value_vars=["f1_macro"])
sns.barplot(data=plot, x="features", y="value", hue="model")
plt.ylim(.85, .95); plt.ylabel("Test macro F1"); plt.xlabel(""); plt.title("Effect of the feature representation (axis starts at 0.85)")
lowest = plot["value"].min()
if lowest < .85: plt.ylim(max(0, lowest - .05), 1)
savefig("10_model_comparison")

# %%
with open("results.json", "w") as f: json.dump(R, f, indent=2)

# %% [markdown]
# ## 6. Findings
# - 13,611 records, no missing values, 68 exact duplicates (all Horoz) removed, leaving 13,543.
# - Compactness differs strongly between varieties (ANOVA F(6, 10827) about 7997, p < 0.001, eta squared 0.82). Welch and Kruskal-Wallis agree.
# - Four principal components keep 95.0% of the variance.
# - SVM (RBF) on 9 filtered features was chosen by cross-validation: test accuracy 92.32%, macro F1 0.9345. The baseline reaches 26.17% and 0.0593.
# - Dermason and Sira account for 90 of the 208 test errors.
# - Train and test accuracy differ by about 1.2 points or less for every model, so overfitting is small.
# - The filter drops any feature with |r| > 0.95 against an earlier column. MajorAxisLength is removed through its correlation with Perimeter; its correlation with the retained Area is 0.93.
