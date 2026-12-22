"""Train, tune and compare every model at both stages, then save artifacts.

Run:  python train.py
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier,
                              GradientBoostingClassifier, RandomForestClassifier)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             fbeta_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import LABELS, SEED, STAGES, load

OUT = Path(__file__).parent / "artifacts"
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)


def candidates():
    return {
        "Logistic regression": (LogisticRegression(max_iter=3000), {"C": [0.1, 1, 10]}),
        "Decision tree": (DecisionTreeClassifier(random_state=SEED),
                          {"max_depth": [3, 4, 5, 6, 8], "min_samples_leaf": [5, 15, 30]}),
        "Bagging": (BaggingClassifier(DecisionTreeClassifier(random_state=SEED),
                                      n_estimators=150, random_state=SEED),
                    {"estimator__min_samples_leaf": [3, 8, 15], "max_samples": [0.6, 1.0]}),
        "Random forest": (RandomForestClassifier(n_estimators=200, random_state=SEED),
                          {"min_samples_leaf": [3, 8, 15], "max_features": ["sqrt", 0.3]}),
        "AdaBoost": (AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), random_state=SEED),
                     {"n_estimators": [100, 250], "learning_rate": [0.3, 1.0]}),
        "Gradient boosting": (GradientBoostingClassifier(random_state=SEED),
                              {"n_estimators": [100, 200], "max_depth": [2, 3],
                               "learning_rate": [0.03, 0.1]}),
    }


def pipeline(name, model, cols):
    steps = [("course", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["course"])]
    rest = [c for c in cols if c != "course"]
    steps.append(("num", StandardScaler() if name == "Logistic regression" else "passthrough", rest))
    return Pipeline([("prep", ColumnTransformer(steps)), ("model", model)])


def scores(y, p, threshold=0.5):
    pred = (p >= threshold).astype(int)
    return {"auc": roc_auc_score(y, p), "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "brier": brier_score_loss(y, p),
            "confusion": confusion_matrix(y, pred).tolist()}


def main():
    OUT.mkdir(exist_ok=True)
    X, y, gender = load()
    Xtr, Xte, ytr, yte, _, gte = train_test_split(
        X, y, gender, test_size=0.2, stratify=y, random_state=SEED)
    report = {"rows": len(y), "train": len(ytr), "test": len(yte),
              "dropout_rate": float(y.mean()), "stages": {}}
    bundle = {}

    for stage, cols in STAGES.items():
        print(f"\n== {stage} ==")
        fitted, rows = {}, {}
        for name, (model, grid) in candidates().items():
            search = GridSearchCV(pipeline(name, model, cols),
                                  {f"model__{k}": v for k, v in grid.items()},
                                  cv=CV, scoring="roc_auc", n_jobs=-1)
            search.fit(Xtr[cols], ytr)
            best = search.best_estimator_
            t0 = time.perf_counter()
            best.fit(Xtr[cols], ytr)
            fit_s = time.perf_counter() - t0
            i = search.best_index_
            p = best.predict_proba(Xte[cols])[:, 1]
            fpr, tpr, _ = roc_curve(yte, p)
            keep = np.unique(np.linspace(0, len(fpr) - 1, 60).astype(int))
            fitted[name] = best
            rows[name] = {
                "cv_auc": float(search.cv_results_["mean_test_score"][i]),
                "cv_std": float(search.cv_results_["std_test_score"][i]),
                "train_auc": float(roc_auc_score(ytr, best.predict_proba(Xtr[cols])[:, 1])),
                "fit_seconds": round(fit_s, 3),
                "params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
                "test": scores(yte, p),
                "roc": [[round(float(fpr[k]), 4), round(float(tpr[k]), 4)] for k in keep],
            }
            print(f"{name:20s} cv {rows[name]['cv_auc']:.4f} +/- {rows[name]['cv_std']:.4f}"
                  f"  test {rows[name]['test']['auc']:.4f}")

        # Selection uses cross-validation only, never the test set.
        winner = max(rows, key=lambda n: rows[n]["cv_auc"])
        # Alert threshold: maximise F2 (recall counts more) on out-of-fold training predictions.
        oof = cross_val_predict(fitted[winner], Xtr[cols], ytr, cv=CV,
                                method="predict_proba")[:, 1]
        grid = np.round(np.arange(0.10, 0.71, 0.01), 2)
        threshold = float(max(grid, key=lambda t: fbeta_score(ytr, oof >= t, beta=2)))
        p = fitted[winner].predict_proba(Xte[cols])[:, 1]
        flagged = p >= threshold
        audit = {}
        for code, label in [(0, "Female"), (1, "Male")]:
            m = (gte == code).to_numpy()
            yy = yte.to_numpy()[m]
            audit[label] = {"students": int(m.sum()), "dropout_rate": float(yy.mean()),
                            "recall": float(recall_score(yy, flagged[m])),
                            "false_alarm_rate": float(flagged[m][yy == 0].mean())}
        imp = permutation_importance(fitted[winner], Xte[cols], yte, scoring="roc_auc",
                                     n_repeats=20, random_state=SEED)
        report["stages"][stage] = {
            "winner": winner, "threshold": threshold, "models": rows,
            "at_threshold": scores(yte, p, threshold), "audit": audit,
            "importance": sorted(
                [{"feature": c, "label": LABELS[c], "drop": float(v)}
                 for c, v in zip(cols, imp.importances_mean)], key=lambda d: -d["drop"]),
        }
        bundle[stage] = {"models": fitted, "winner": winner, "threshold": threshold, "columns": cols}
        print("winner:", winner, "threshold:", threshold)

    # Ablation: how much do the two finance flags (timing unclear) contribute?
    w = report["stages"]["semester1"]["winner"]
    cols = [c for c in STAGES["semester1"] if c not in ("fees_paid", "debtor")]
    model, _ = candidates()[w]
    params = report["stages"]["semester1"]["models"][w]["params"]
    pipe = pipeline(w, model, cols).set_params(**{f"model__{k}": v for k, v in params.items()})
    pipe.fit(Xtr[cols], ytr)
    report["ablation_no_finance_auc"] = float(roc_auc_score(yte, pipe.predict_proba(Xte[cols])[:, 1]))

    # Test AUC as trees are added: one deep tree vs bagging vs gradient boosting.
    curve = []
    prep = pipeline("x", None, STAGES["semester1"]).named_steps["prep"]
    A, B = prep.fit_transform(Xtr[STAGES["semester1"]]), prep.transform(Xte[STAGES["semester1"]])
    for n in [1, 2, 5, 10, 25, 50, 100, 200]:
        bag = BaggingClassifier(DecisionTreeClassifier(), n_estimators=n, random_state=SEED).fit(A, ytr)
        gb = GradientBoostingClassifier(n_estimators=n, max_depth=3, random_state=SEED).fit(A, ytr)
        curve.append({"trees": n, "bagging": float(roc_auc_score(yte, bag.predict_proba(B)[:, 1])),
                      "boosting": float(roc_auc_score(yte, gb.predict_proba(B)[:, 1]))})
    report["curve"] = curve

    # A small readable tree for the website.
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    t = DecisionTreeClassifier(max_depth=3, random_state=SEED).fit(A, ytr)
    tr = t.tree_

    def node(i):
        n = int(tr.n_node_samples[i])
        info = {"n": n, "risk": float(tr.value[i][0][1] / tr.value[i][0].sum())}
        if tr.children_left[i] == -1:
            return info
        f = names[tr.feature[i]]
        info.update(rule=f"{LABELS.get(f, f)} \u2264 {tr.threshold[i]:.2f}",
                    yes=node(tr.children_left[i]), no=node(tr.children_right[i]))
        return info

    report["tree"] = node(0)

    defaults = {c: (int(Xtr[c].mode()[0]) if c != "grade" and c != "pass_rate"
                    else float(round(Xtr[c].median(), 2))) for c in STAGES["semester1"]}
    for c in ["age", "enrolled", "evaluations", "approved"]:
        defaults[c] = int(Xtr[c].median())
    report["defaults"] = defaults
    samples = Xte.assign(actual=yte).sample(40, random_state=SEED)
    report["samples"] = json.loads(samples.reset_index(names="id").to_json(orient="records"))

    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    joblib.dump(bundle, OUT / "models.joblib", compress=3)
    print("\nno-finance AUC:", report["ablation_no_finance_auc"])


if __name__ == "__main__":
    main()
