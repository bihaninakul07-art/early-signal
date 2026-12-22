"""Single source of truth for data loading and features (used by training and the API)."""
from pathlib import Path
import pandas as pd

DATA = Path(__file__).parent / "data" / "students.csv"
SEED = 42

# Course codes 1..17 in this CSV follow the ascending order of the official UCI codes.
COURSES = ["Biofuel Production Technologies", "Animation and Multimedia Design",
           "Social Service (evening)", "Agronomy", "Communication Design",
           "Veterinary Nursing", "Informatics Engineering", "Equinculture", "Management",
           "Social Service", "Tourism", "Nursing", "Oral Hygiene",
           "Advertising and Marketing", "Journalism and Communication",
           "Basic Education", "Management (evening)"]

ADMISSION = ["course", "age", "application_order", "daytime", "scholarship", "displaced"]
SEMESTER1 = ADMISSION + ["fees_paid", "debtor", "enrolled", "evaluations", "approved",
                         "grade", "pass_rate"]
STAGES = {"admission": ADMISSION, "semester1": SEMESTER1}

LABELS = {
    "course": "Course", "age": "Age at enrolment", "application_order": "Course preference order",
    "daytime": "Daytime classes", "scholarship": "Scholarship holder",
    "displaced": "Living away from home", "fees_paid": "Tuition fees up to date",
    "debtor": "Has unpaid debt", "enrolled": "Units enrolled (sem 1)",
    "evaluations": "Evaluations taken (sem 1)", "approved": "Units passed (sem 1)",
    "grade": "Average grade, 0-20 (sem 1)", "pass_rate": "Share of units passed",
}

_RENAME = {
    "Course": "course", "Age at enrollment": "age", "Application order": "application_order",
    "Daytime/evening attendance": "daytime", "Scholarship holder": "scholarship",
    "Displaced": "displaced", "Tuition fees up to date": "fees_paid", "Debtor": "debtor",
    "Curricular units 1st sem (enrolled)": "enrolled",
    "Curricular units 1st sem (evaluations)": "evaluations",
    "Curricular units 1st sem (approved)": "approved",
    "Curricular units 1st sem (grade)": "grade",
}


def add_derived(df):
    df = df.copy()
    df["pass_rate"] = (df["approved"] / df["enrolled"].where(df["enrolled"] > 0)).fillna(0.0)
    return df


def load():
    """Return (features, target, gender). Gender is kept only for the fairness audit."""
    raw = pd.read_csv(DATA, encoding="utf-8-sig")
    raw = raw[raw["Target"] != "Enrolled"].reset_index(drop=True)  # outcome not yet known
    X = add_derived(raw.rename(columns=_RENAME))[SEMESTER1]
    y = (raw["Target"] == "Dropout").astype(int)
    return X, y, raw["Gender"]
