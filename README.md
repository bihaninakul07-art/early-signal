# Early Signal: student dropout risk

Who should a counsellor contact first? Decision tree, bagging, random forest, AdaBoost and gradient boosting
compared at two moments (admission and after semester 1), served by a FastAPI app.

**Live site:** _add your Render link here_
**Report:** [report/Early_Signal_Report.pdf](report/Early_Signal_Report.pdf)

| Stage | Chosen model | CV AUC | Test AUC |
|---|---|---|---|
| At admission | Random forest | 0.790 | 0.781 |
| After semester 1 | Random forest | 0.934 | 0.948 |

The lead over other models is small; see the report.

## Run locally
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    uvicorn app.main:app --reload
Open http://127.0.0.1:8000. Use Python 3.13.

## Reproduce
    pip install -r requirements-dev.txt
    python train.py                 # models and metrics
    python scratch.py               # from-scratch implementations
    python report/make_report.py    # PDF
    python -m pytest -q

## Deploy on Render
1. Push this folder to a GitHub repo.
2. In Render: New, then Blueprint, pick the repo (it reads `render.yaml`).
3. Wait for the build, open `/api/health`, then the site.
4. Put the link above.

Free services sleep when idle, so open the site a few minutes before a demo.

## Layout
`features.py` data and features · `train.py` experiment · `scratch.py` algorithms by hand ·
`app/` API and website · `artifacts/` saved models and results · `report/` PDF

## Data
Realinho, Vieira Martins, Machado and Baptista, *Predict Students' Dropout and Academic Success*, UCI ML
Repository, https://archive.ics.uci.edu/dataset/697, CC BY 4.0. `data/students.csv` is a public GitHub copy
(hamzaezzine/Predict-students-dropout-and-academic-success-using-machine-learning-algorithms) with category
codes re-numbered; rows with outcome "Enrolled" are dropped at load time. For study use only.
