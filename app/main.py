"""FastAPI backend: serves the website and the model endpoints."""
import json
import sys
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from features import COURSES, LABELS, STAGES, add_derived  # noqa: E402

BUNDLE = joblib.load(ROOT / "artifacts" / "models.joblib")
REPORT = json.loads((ROOT / "artifacts" / "report.json").read_text())
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Early Signal", description="Student dropout risk")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class Student(BaseModel):
    course: int = Field(ge=1, le=17)
    age: int = Field(ge=17, le=70)
    application_order: int = Field(ge=0, le=9)
    daytime: int = Field(ge=0, le=1)
    scholarship: int = Field(ge=0, le=1)
    displaced: int = Field(ge=0, le=1)
    fees_paid: int = Field(1, ge=0, le=1)
    debtor: int = Field(0, ge=0, le=1)
    enrolled: int = Field(0, ge=0, le=30)
    evaluations: int = Field(0, ge=0, le=50)
    approved: int = Field(0, ge=0, le=30)
    grade: float = Field(0, ge=0, le=20)


class Request(BaseModel):
    stage: Literal["admission", "semester1"]
    student: Student

    @model_validator(mode="after")
    def check_units(self):
        if self.stage == "semester1" and self.student.approved > self.student.enrolled:
            raise ValueError("Units passed cannot be more than units enrolled.")
        return self


def risk(stage, frame, name=None):
    b = BUNDLE[stage]
    return b["models"][name or b["winner"]].predict_proba(frame[b["columns"]])[:, 1]


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {"ok": True, "winners": {s: b["winner"] for s, b in BUNDLE.items()}}


@app.get("/api/report")
def report():
    return {**REPORT, "courses": COURSES, "labels": LABELS, "stage_features": STAGES}


@app.post("/api/predict")
def predict(req: Request):
    stage, b = req.stage, BUNDLE[req.stage]
    frame = add_derived(pd.DataFrame([req.student.model_dump()]))
    base = float(risk(stage, frame)[0])

    # "What moves this score": swap one input at a time for a typical student's value.
    effects = []
    for col in b["columns"]:
        if col == "pass_rate":
            continue
        other = frame.copy()
        other[col] = REPORT["defaults"][col]
        if stage == "semester1" and col in ("approved", "enrolled"):
            if other["approved"].iloc[0] > other["enrolled"].iloc[0]:
                continue
            other = add_derived(other)
        change = base - float(risk(stage, other)[0])
        if abs(change) >= 0.01:
            effects.append({"label": LABELS[col], "change": change})
    effects.sort(key=lambda e: -abs(e["change"]))

    return {
        "stage": stage, "winner": b["winner"], "risk": base, "threshold": b["threshold"],
        "flag": base >= b["threshold"],
        "models": {n: float(risk(stage, frame, n)[0]) for n in b["models"]},
        "effects": effects[:4],
    }


@app.get("/api/samples/{sample_id}")
def sample(sample_id: int, stage: Literal["admission", "semester1"] = "semester1"):
    row = next((s for s in REPORT["samples"] if s["id"] == sample_id), None)
    if row is None:
        raise HTTPException(404, "No held-out student with that id.")
    p = float(risk(stage, pd.DataFrame([row]))[0])
    return {"risk": p, "flag": p >= BUNDLE[stage]["threshold"], "actual": row["actual"]}
