# Credit Card Reactivation — Assignment II (Implementation, Code Quality & QA)

Production-style refactor of the Assignment I ML application, with logging, linting,
a REST API, and a rigorous test suite.

## Package layout

```
reactivation_ml/
├── reactivation_ml/                 # the production package
│   ├── core/
│   │   ├── config.py                # central configuration (dataclass)
│   │   ├── logger.py                # logging setup (INFO/WARNING/ERROR)
│   │   ├── exceptions.py            # custom exceptions
│   │   ├── data_ingestion.py        # DataIngestion class (+ validation)
│   │   ├── feature_engineering.py   # FeatureEngineer class
│   │   ├── model_trainer.py         # ModelTrainer class (+ metrics)
│   │   ├── predictor.py             # Predictor class (inference)
│   │   ├── data_quality.py          # DataQualityMonitor (schema/missing/PSI)
│   │   └── metrics.py               # small metric helpers
│   ├── model/
│   │   └── train.py                 # production training entry-point
│   └── api/
│       ├── schemas.py               # Pydantic request/response models
│       └── app.py                   # FastAPI inference API
├── artifacts/model.pkl              # trained model artifact (data, not code)
├── data/BankChurners.csv
├── tests/                           # pytest suite (unit/integration/data/ML)
├── notebooks/research_vs_production.ipynb
├── PRODUCTION_TESTING_AND_SECURITY.md
├── LINTING_BEFORE_AFTER.md
├── setup.cfg / pyproject.toml       # black / isort / flake8 / pytest config
└── requirements.txt
```

## Setup

```bash
python -m venv venv && source venv/bin/activate      # (venv\Scripts\activate on Windows)
pip install -r requirements.txt
```

## Objective 1 — Implementation

```bash
# Train (production entry-point; logs each step, saves model.pkl)
python -m reactivation_ml.model.train

# Run the REST API
uvicorn reactivation_ml.api.app:app --reload
# -> http://127.0.0.1:8000/docs   (POST /predict, GET /health)

# Linting (Task 4)
isort --profile black reactivation_ml tests
black --line-length 100 reactivation_ml tests
flake8 reactivation_ml --max-line-length=100
# before/after evidence on a REAL module (model_trainer.py):
#   flake8 lint_demo/before/model_trainer.py --max-line-length=100   -> ~70 errors (BEFORE)
#   flake8 reactivation_ml/core/model_trainer.py --max-line-length=100 -> 0 errors (AFTER)
# full write-up: lint_demo/LINT_REPORT_REAL_MODULE.txt
```

## Objective 2 — Quality Assurance

```bash
# Full test suite: unit + integration + data-validation + ML behaviour
pytest tests/ -v
```

Metrics measured:
- **Model Quality:** accuracy, precision, recall, F1, ROC-AUC (in `ModelTrainer.evaluate`)
- **Data Quality:** schema check, missing-value rate, PSI drift (`DataQualityMonitor`)

Production testing approach and one security consideration:
see `PRODUCTION_TESTING_AND_SECURITY.md`.
```
