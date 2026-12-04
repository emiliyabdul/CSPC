import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.inspection import permutation_importance
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score)

GRADE = 40      # MPa, the grade a mix has to reach to count as class 1
KBEST = 15      # neighbours, chosen in A6
DEPTHBEST = 5   # tree depth, chosen in A6
TBEST = 0.9     # decision threshold, chosen in A7

os.makedirs("results", exist_ok=True)

names = ["cement", "slag", "ash", "water", "superplastic", "coarse_agg", "fine_agg", "age"]


def rmse(yTrue, yPred):
    return np.sqrt(mean_squared_error(yTrue, yPred))


def adjR2(r2, n, p):
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)     # discounts R2 by the features spent


# A2
df = pd.read_csv("data/concrete.csv")

# print(f"Duplicate rows: {df.duplicated().sum()}")
# print(f"Missing values: {df.isna().sum().sum()}")

df = df.drop_duplicates().reset_index(drop=True)
X = df[names]
y = df["strength"]

# print(f"Rows after cleaning: {len(df)}")
# print(df.describe().T[["mean", "std", "min", "max"]].round(2))

fig1, (cementS, ageS) = plt.subplots(1, 2, figsize=(10, 4))

cementS.scatter(X["cement"], y, s=8, color="blue", alpha=0.5)
cementS.set(title="Strength vs cement", xlabel="cement (kg/m3)", ylabel="strength (MPa)")
cementS.grid(True, linestyle=":", alpha=0.3)

ageS.scatter(X["age"], y, s=8, color="green", alpha=0.5)
ageS.set(title="Strength vs age", xlabel="age (days)", ylabel="strength (MPa)")
ageS.set_xscale("log")
ageS.grid(True, linestyle=":", alpha=0.3)

fig1.tight_layout()
fig1.savefig("results/A2_scatter.png")

# A3 - from here on every model and every scaler is fitted on the training part only
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# print(f"Train rows: {len(X_train)}, test rows: {len(X_test)}")

# A4
lin = LinearRegression()
lin.fit(X_train, y_train)

linTrain = lin.predict(X_train)
linTest = lin.predict(X_test)

# print(f"strength = {lin.intercept_:.3f}")
# for name, coef in zip(names, lin.coef_):
    # print(f"           {coef:+.5f} * {name}")

r2Lin = r2_score(y_train, linTrain)
linTable = pd.DataFrame([{"train RMSE": rmse(y_train, linTrain),
                          "test RMSE": rmse(y_test, linTest),
                          "test MAE": mean_absolute_error(y_test, linTest),
                          "train R2": r2Lin,
                          "train adjR2": adjR2(r2Lin, len(X_train), X_train.shape[1]),
                          "test R2": r2_score(y_test, linTest)}])
# print(linTable.round(4).to_string(index=False))

resid = y_test - linTest

fig2, residAge = plt.subplots(figsize=(6, 4))

residAge.scatter(X_test["age"], resid, s=10, color="red", alpha=0.6)
residAge.axhline(0, linestyle="--", color="black")
residAge.set_xscale("log")
residAge.set(title="Residuals vs age", xlabel="age (days)", ylabel="true - predicted (MPa)")
residAge.grid(True, linestyle=":", alpha=0.3)

fig2.tight_layout()
fig2.savefig("results/A4_residuals.png")

# A5 - the model stays linear in its coefficients, only the features grow
polyRows = []
for d in [1, 2, 3, 4]:
    poly = make_pipeline(PolynomialFeatures(degree=d, include_bias=False),
                         StandardScaler(),
                         LinearRegression())
    poly.fit(X_train, y_train)
    polyTrain = poly.predict(X_train)
    polyTest = poly.predict(X_test)
    p = poly[0].n_output_features_
    r2Poly = r2_score(y_train, polyTrain)
    polyRows.append({"degree": d, "p": p,
                     "train RMSE": rmse(y_train, polyTrain),
                     "test RMSE": rmse(y_test, polyTest),
                     "train R2": r2Poly,
                     "train adjR2": adjR2(r2Poly, len(X_train), p),
                     "test R2": r2_score(y_test, polyTest)})

polyTable = pd.DataFrame(polyRows)
# print(polyTable.round(4).to_string(index=False))

# A6 - strength itself is never an input, the model would just read the answer
yClass = (df["strength"] >= GRADE).astype(int)
# print(yClass.value_counts(normalize=True).round(3))

Xc_train, Xc_test, c_train, c_test = train_test_split(
    X, yClass, test_size=0.2, random_state=42, stratify=yClass)

# KNN compares raw distances, so the scaler goes in front of it
knnRows = []
for K in [1, 3, 5, 7, 15, 25, 51, 101]:
    sweepKnn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K))
    sweepKnn.fit(Xc_train, c_train)
    knnRows.append({"K": K,
                    "train acc": sweepKnn.score(Xc_train, c_train),
                    "test acc": sweepKnn.score(Xc_test, c_test)})

knnTable = pd.DataFrame(knnRows)
# print(knnTable.round(4).to_string(index=False))

fig3, knnAcc = plt.subplots(figsize=(6, 4))

knnAcc.plot(knnTable["K"], knnTable["train acc"], "o-", color="blue", label="train")
knnAcc.plot(knnTable["K"], knnTable["test acc"], "s-", color="green", label="test")
knnAcc.set_xscale("log")
knnAcc.set(title="KNN accuracy vs K", xlabel="K", ylabel="accuracy")
knnAcc.grid(True, linestyle=":", alpha=0.3)
knnAcc.legend()

fig3.tight_layout()
fig3.savefig("results/A6_knn.png")

knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=KBEST))
knn.fit(Xc_train, c_train)

knnBare = KNeighborsClassifier(n_neighbors=KBEST)
knnBare.fit(Xc_train, c_train)

# print(f"K = {KBEST} scaled:   {knn.score(Xc_test, c_test):.4f}")
# print(f"K = {KBEST} unscaled: {knnBare.score(Xc_test, c_test):.4f}")

# how far does the answer move if only the split is reshuffled?
spread = []
for rs in range(5):
    s_train, s_test, cs_train, cs_test = train_test_split(
        X, yClass, test_size=0.2, random_state=rs, stratify=yClass)
    splitKnn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=KBEST))
    splitKnn.fit(s_train, cs_train)
    spread.append(splitKnn.score(s_test, cs_test))

spread = np.array(spread)
# print(f"Five splits: {np.round(spread, 4)}")
# print(f"Mean {spread.mean():.4f}, spread (std) {spread.std():.4f}")

# a tree compares one input with a threshold at a time, so it needs no scaler
treeRows = []
for d in [1, 2, 3, 4, 5, 6, 8, None]:
    sweepTree = DecisionTreeClassifier(criterion="entropy", max_depth=d,
                                       min_samples_leaf=1, random_state=0)
    sweepTree.fit(Xc_train, c_train)
    treeRows.append({"max_depth": str(d), "leaves": sweepTree.get_n_leaves(),
                     "train acc": sweepTree.score(Xc_train, c_train),
                     "test acc": sweepTree.score(Xc_test, c_test)})

treeTable = pd.DataFrame(treeRows)
# print(treeTable.round(4).to_string(index=False))

fig4, treeAcc = plt.subplots(figsize=(6, 4))

depths = [1, 2, 3, 4, 5, 6, 8, 10]      # the last point is the unlimited tree
treeAcc.plot(depths, treeTable["train acc"], "o-", color="blue", label="train")
treeAcc.plot(depths, treeTable["test acc"], "s-", color="green", label="test")
treeAcc.set(title="Tree accuracy vs depth", xlabel="max_depth (last = None)", ylabel="accuracy")
treeAcc.grid(True, linestyle=":", alpha=0.3)
treeAcc.legend()

fig4.tight_layout()
fig4.savefig("results/A6_tree.png")

tree = DecisionTreeClassifier(criterion="entropy", max_depth=DEPTHBEST,
                              min_samples_leaf=1, random_state=0)
tree.fit(Xc_train, c_train)

# print(f"Chosen tree: depth {tree.get_depth()}, {tree.get_n_leaves()} leaves")
# print(export_text(tree, feature_names=names, max_depth=2))

# A7
metricRows = []
for label, model in [(f"KNN k={KBEST}", knn), (f"tree depth={DEPTHBEST}", tree)]:
    pred = model.predict(Xc_test)
    tn, fp, fn, tp = confusion_matrix(c_test, pred).ravel()
    metricRows.append({"model": label, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                       "accuracy": accuracy_score(c_test, pred),
                       "precision": precision_score(c_test, pred),
                       "recall": recall_score(c_test, pred),
                       "F1": f1_score(c_test, pred)})

metricTable = pd.DataFrame(metricRows)
# print(metricTable.round(4).to_string(index=False))
metricTable.to_csv("results/A_metrics.csv", index=False)

# a false positive certifies a weak mix, so raising the threshold buys precision
proba = tree.predict_proba(Xc_test)[:, 1]
thrRows = []
for t in [0.3, 0.5, 0.7, 0.9]:
    pred = (proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(c_test, pred).ravel()
    thrRows.append({"threshold": t, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                    "precision": precision_score(c_test, pred, zero_division=0),
                    "recall": recall_score(c_test, pred),
                    "accuracy": accuracy_score(c_test, pred)})

thrTable = pd.DataFrame(thrRows)
# print(thrTable.round(4).to_string(index=False))
# print(f"Chosen threshold: {TBEST}")

# A8 - raw coefficients are in seven different units, standardised ones compare
stdLin = make_pipeline(StandardScaler(), LinearRegression())
stdLin.fit(X_train, y_train)

# permutation importance works for any model, including KNN which has none of its own
permKnn = permutation_importance(knn, Xc_test, c_test, scoring="f1",
                                 n_repeats=20, random_state=0)
permTree = permutation_importance(tree, Xc_test, c_test, scoring="f1",
                                  n_repeats=20, random_state=0)

impTable = pd.DataFrame({"feature": names,
                         "raw coef": lin.coef_,
                         "std coef": stdLin[-1].coef_,
                         "tree imp": tree.feature_importances_,
                         "perm KNN": permKnn.importances_mean,
                         "perm tree": permTree.importances_mean})
# print(impTable.round(4).to_string(index=False))

fig5, (stdBar, treeBar, permBar) = plt.subplots(1, 3, figsize=(13, 4), sharey=True)

stdBar.barh(names, impTable["std coef"], color="blue")
stdBar.set(title="Standardised coefficients (MPa / sd)")

treeBar.barh(names, impTable["tree imp"], color="green")
treeBar.set(title="Tree feature_importances_")

permBar.barh(names, impTable["perm tree"], color="orange")
permBar.set(title="Permutation importance, tree")

fig5.tight_layout()
fig5.savefig("results/A8_importance.png")

# Bonus - hydration slows with time, so log(age); Abrams' law, so water/binder
Xlog = X.copy()
Xlog["age"] = np.log(Xlog["age"])

Xwb = Xlog.copy()
Xwb["water"] = Xwb["water"] / (Xwb["cement"] + Xwb["slag"] + Xwb["ash"])

bonusRows = []
for label, Xb in [("log(age)", Xlog), ("log(age) + w/b", Xwb)]:
    b_train, b_test, yb_train, yb_test = train_test_split(
        Xb, y, test_size=0.2, random_state=42)
    physLin = LinearRegression()
    physLin.fit(b_train, yb_train)
    physTest = physLin.predict(b_test)
    bonusRows.append({"features": label, "p": Xb.shape[1],
                      "test RMSE": rmse(yb_test, physTest),
                      "test R2": r2_score(yb_test, physTest)})

bonusTable = pd.DataFrame(bonusRows)
print(bonusTable.round(4).to_string(index=False))
