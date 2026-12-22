"""Build report/Early_Signal_Report.pdf from artifacts/report.json.  Run: python report/make_report.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table

HERE = Path(__file__).parent
R = json.loads((HERE.parent / "artifacts" / "report.json").read_text())
A, S = R["stages"]["admission"], R["stages"]["semester1"]
ss = getSampleStyleSheet()
for n in ("BodyText",):
    ss[n].fontSize, ss[n].leading, ss[n].spaceAfter = 11, 15, 5
W = A4[0] - 36 * mm
story = []
P = lambda t, s="BodyText": story.append(Paragraph(t, ss[s]))
H = lambda t: P(t, "Heading2")


def table(rows, widths=None, bold=None):
    style = [("FONTSIZE", (0, 0), (-1, -1), 9), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
             ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#d2e5ff")),
             ("GRID", (0, 0), (-1, -1), .5, colors.HexColor("#9bc2ff")),
             ("ALIGN", (1, 0), (-1, -1), "RIGHT")]
    if bold:
        style.append(("FONTNAME", (0, bold), (-1, bold), "Helvetica-Bold"))
    story.append(Table(rows, colWidths=widths, style=style))
    story.append(Spacer(1, 8))


def figure(fig, name, height):
    path = HERE / name
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    story.append(Image(str(path), width=W, height=height))


def comparison(stage, title):
    story.append(Paragraph(title, ss["Heading3"]))
    names = list(stage["models"])
    rows = [["Model", "CV AUC (sd)", "Train AUC", "Test AUC", "Precision", "Recall", "F1", "Brier"]]
    for n in names:
        m = stage["models"][n]; t = m["test"]
        rows.append([n, f"{m['cv_auc']:.3f} ({m['cv_std']:.3f})", f"{m['train_auc']:.3f}",
                     *(f"{t[k]:.3f}" for k in ("auc", "precision", "recall", "f1", "brier"))])
    table(rows, bold=names.index(stage["winner"]) + 1)


P("Early Signal: predicting student dropout risk", "Title")
P("Decision trees, bagging and boosting compared, with a deployed web app")
H("1. Introduction")
P("A counsellor cannot meet every student, so the useful question is who to contact first. This project "
  "estimates dropout risk at two moments: at admission, when there is most time to help, and after the "
  "first semester, when there is better evidence.")
H("2. Data and method")
P(f"Source: <i>Predict Students' Dropout and Academic Success</i>, UCI Machine Learning Repository, id 697 "
  f"(Realinho et al., CC BY 4.0, archive.ics.uci.edu/dataset/697). It has 4,424 students from one Portuguese institution. "
  f"The 794 still enrolled were removed because their outcome is unknown, leaving {R['rows']:,}, of whom "
  f"{R['dropout_rate']:.0%} dropped out. The CSV was taken from a public GitHub copy with re-numbered category codes.")
P("Admission inputs: course, age, course preference order, daytime or evening, scholarship, living away from home. "
  "The semester model adds fee status, debt, units enrolled, evaluations, units passed, grade and pass rate "
  "(passed divided by enrolled). Gender, nationality, marital status and family background were left out; "
  "gender is used only to audit errors. Course is one-hot encoded.")
P(f"A stratified split gave {R['train']:,} training and {R['test']} test students. Each model was tuned by grid search "
  "with 5-fold cross-validation on the training set, scored by ROC-AUC. The winner is the highest CV score. "
  "The test set played no part in tuning or selection.")
H("3. The methods in brief")
table([["Method", "How it works", "Mainly reduces"],
       ["Decision tree", "Greedy yes/no splits that lower Gini impurity", "(baseline tree)"],
       ["Bagging", "Deep trees on bootstrap samples, averaged", "Variance"],
       ["Random forest", "Bagging with random features at each split", "Variance"],
       ["AdaBoost", "Stumps in sequence, mistakes get more weight", "Bias"],
       ["Gradient boosting", "Each tree fits the remaining error", "Bias"]], [35 * mm, 100 * mm, 35 * mm])
P("Logistic regression is included as a simple non-tree baseline.")
H("4. Model comparison")
P("Precision, recall and F1 below use a 0.50 cut-off. A lower Brier score means better probabilities.")
comparison(A, "At admission")
comparison(S, "After semester 1")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for n, m in S["models"].items():
    ax[0].plot(*zip(*m["roc"]), label=n, lw=1.3)
ax[0].set(title="ROC after semester 1 (test)", xlabel="False alarm rate", ylabel="Dropouts caught")
ax[0].legend(fontsize=7)
x = [c["trees"] for c in R["curve"]]
for k in ("bagging", "boosting"):
    ax[1].plot(x, [c[k] for c in R["curve"]], marker="o", label=k)
ax[1].set(title="Effect of adding trees", xlabel="Trees (log scale)", ylabel="Test ROC-AUC", xscale="log")
ax[1].legend()
figure(fig, "curves.png", W * .4)

H("5. Chosen model and why")
w = S["winner"]; m = S["models"]
P(f"<b>{w}</b> was chosen for both stages: it had the highest cross-validation ROC-AUC "
  f"({A['models'][A['winner']]['cv_auc']:.3f} at admission, {m[w]['cv_auc']:.3f} after semester 1).")
P(f"The margin is small. Gradient boosting scored {m['Gradient boosting']['cv_auc']:.3f} and logistic regression "
  f"{m['Logistic regression']['cv_auc']:.3f}, within or close to one standard deviation ({m[w]['cv_std']:.3f}). "
  f"Bagging had the highest test AUC ({m['Bagging']['test']['auc']:.3f}), but switching to it after seeing test "
  "results would make the test score an unfair estimate.")
P("It suits the task because it handles mixed inputs without scaling, captures combinations, is stable where a "
  "single tree is not, and gives a score for ranking students. It is weaker on readability: a single tree or "
  "logistic regression would be easier to explain, and either is a reasonable choice if that matters most.")
H("6. Performance at the alert level")
P(f"The cut-off ({S['threshold']:.2f}) was chosen on out-of-fold training predictions to maximise F2, which weighs "
  "recall above precision.")
rows = [["Stage", "Cut-off", "Recall", "Precision", "Caught", "Missed", "False alarms"]]
for label, st in (("At admission", A), ("After semester 1", S)):
    (tn, fp), (fn, tp) = st["at_threshold"]["confusion"]
    rows.append([label, f"{st['threshold']:.2f}", f"{st['at_threshold']['recall']:.0%}",
                 f"{st['at_threshold']['precision']:.0%}", tp, fn, fp])
table(rows)
P("The admission model flags most students, so it suits a light-touch message, not one-to-one meetings.")

imp = S["importance"][:7][::-1]
fig, ax = plt.subplots(figsize=(9, 3))
ax.barh([d["label"] for d in imp], [d["drop"] for d in imp], color="#2563eb")
ax.set(title="Permutation importance, after semester 1", xlabel="Drop in test AUC when shuffled")
figure(fig, "importance.png", W / 3)

H("7. Fairness, limitations and use")
table([["Group", "Students", "Dropout rate", "Recall", "False alarm rate"]] +
      [[g, a["students"], f"{a['dropout_rate']:.0%}", f"{a['recall']:.0%}", f"{a['false_alarm_rate']:.0%}"]
       for g, a in S["audit"].items()])
P("Error rates differ by gender even though gender is not an input, partly alongside different dropout rates. "
  "This should be investigated before any real use.")
P(f"Other limits: one institution; still-enrolled students excluded; scores not separately calibrated; and the "
  f"timing of the fee and debt flags is not documented. Without them the semester model scores "
  f"{R['ablation_no_finance_auc']:.3f} test AUC instead of {m[w]['test']['auc']:.3f}. Importance shows what the "
  "model relies on, not what causes dropout. The tool should prompt an offer of support, never an automatic decision.")
H("8. The web app")
P("FastAPI serves both the API and the pages: overview, check a student, compare models, why this model, "
  "how it works and test on unseen data. It is deployed as one Render web service.")

SimpleDocTemplate(str(HERE / "Early_Signal_Report.pdf"), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                  topMargin=16 * mm, bottomMargin=16 * mm, title="Early Signal report").build(story)
(HERE / "curves.png").unlink()
(HERE / "importance.png").unlink()
