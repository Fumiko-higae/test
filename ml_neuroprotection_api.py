"""FastAPI ML server for neuroprotection risk prediction.

Trains a gradient-boosted classifier on a synthetic biomarker dataset at
startup and exposes endpoints for single and batch inference.

Run with:
    uvicorn ml_neuroprotection_api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import List

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger("ml_neuroprotection_api")
logging.basicConfig(level=logging.INFO)

# ---------------------------------------------------------------------------
# Feature schema
# ---------------------------------------------------------------------------

FEATURE_NAMES: List[str] = [
    "age",                       # years
    "systolic_bp",               # mmHg
    "fasting_glucose",           # mg/dL
    "ldl_cholesterol",           # mg/dL
    "hdl_cholesterol",           # mg/dL
    "crp",                       # C-reactive protein, mg/L (inflammation)
    "homocysteine",              # umol/L (vascular/neuro risk)
    "bdnf",                      # ng/mL (brain-derived neurotrophic factor)
    "oxidative_stress_index",    # unitless composite
    "omega3_index",              # %
    "sleep_hours",               # hours/night
    "physical_activity_mets",    # MET-hours/week
]

FEATURE_DESCRIPTIONS = {
    "age": "Age in years",
    "systolic_bp": "Systolic blood pressure (mmHg)",
    "fasting_glucose": "Fasting plasma glucose (mg/dL)",
    "ldl_cholesterol": "LDL cholesterol (mg/dL)",
    "hdl_cholesterol": "HDL cholesterol (mg/dL)",
    "crp": "C-reactive protein, inflammation marker (mg/L)",
    "homocysteine": "Plasma homocysteine (umol/L)",
    "bdnf": "Brain-derived neurotrophic factor (ng/mL)",
    "oxidative_stress_index": "Composite oxidative stress index (unitless)",
    "omega3_index": "Omega-3 index (% of total fatty acids)",
    "sleep_hours": "Average nightly sleep (hours)",
    "physical_activity_mets": "Physical activity (MET-hours/week)",
}

RISK_LABELS = {0: "low", 1: "elevated"}


# ---------------------------------------------------------------------------
# Synthetic dataset + model training
# ---------------------------------------------------------------------------

def generate_synthetic_dataset(n_samples: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Generate a plausible synthetic neuroprotection biomarker dataset.

    The target ``elevated_risk`` is a probabilistic function of known risk
    factors (age, BP, glucose, inflammation, homocysteine, oxidative stress)
    and known protective factors (BDNF, omega-3, sleep, exercise, HDL).
    """
    rng = np.random.default_rng(seed)

    age = rng.normal(55, 15, n_samples).clip(18, 95)
    systolic_bp = rng.normal(128, 16, n_samples).clip(85, 210)
    fasting_glucose = rng.normal(98, 18, n_samples).clip(60, 260)
    ldl_cholesterol = rng.normal(125, 32, n_samples).clip(40, 260)
    hdl_cholesterol = rng.normal(52, 14, n_samples).clip(20, 110)
    crp = stats.lognorm.rvs(s=0.8, scale=1.6, size=n_samples, random_state=rng).clip(0.1, 40)
    homocysteine = rng.normal(10.5, 3.2, n_samples).clip(4, 40)
    bdnf = rng.normal(22, 6, n_samples).clip(5, 45)
    oxidative_stress_index = rng.normal(1.0, 0.35, n_samples).clip(0.1, 3.0)
    omega3_index = rng.normal(5.5, 1.8, n_samples).clip(1.5, 12)
    sleep_hours = rng.normal(7.0, 1.2, n_samples).clip(3, 11)
    physical_activity_mets = rng.gamma(2.0, 6.0, n_samples).clip(0, 80)

    # Latent risk score: risk factors positive, protective factors negative.
    # Coefficients are chosen to give a realistic class balance and signal.
    logit = (
        -0.8
        + 0.045 * (age - 55)
        + 0.022 * (systolic_bp - 128)
        + 0.018 * (fasting_glucose - 98)
        + 0.006 * (ldl_cholesterol - 125)
        - 0.020 * (hdl_cholesterol - 52)
        + 0.090 * (crp - 2.0)
        + 0.110 * (homocysteine - 10.5)
        - 0.055 * (bdnf - 22)
        + 0.800 * (oxidative_stress_index - 1.0)
        - 0.180 * (omega3_index - 5.5)
        - 0.150 * (sleep_hours - 7.0)
        - 0.020 * (physical_activity_mets - 12)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    elevated_risk = (rng.uniform(size=n_samples) < prob).astype(int)

    return pd.DataFrame(
        {
            "age": age,
            "systolic_bp": systolic_bp,
            "fasting_glucose": fasting_glucose,
            "ldl_cholesterol": ldl_cholesterol,
            "hdl_cholesterol": hdl_cholesterol,
            "crp": crp,
            "homocysteine": homocysteine,
            "bdnf": bdnf,
            "oxidative_stress_index": oxidative_stress_index,
            "omega3_index": omega3_index,
            "sleep_hours": sleep_hours,
            "physical_activity_mets": physical_activity_mets,
            "elevated_risk": elevated_risk,
        }
    )


def train_model() -> dict:
    df = generate_synthetic_dataset()
    X = df[FEATURE_NAMES]
    y = df["elevated_risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                GradientBoostingClassifier(
                    n_estimators=200,
                    max_depth=3,
                    learning_rate=0.08,
                    random_state=42,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "positive_rate": float(y.mean()),
    }
    logger.info("Trained neuroprotection model: %s", metrics)
    return {"pipeline": pipeline, "metrics": metrics}


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class BiomarkerInput(BaseModel):
    age: float = Field(..., ge=0, le=120)
    systolic_bp: float = Field(..., ge=60, le=260)
    fasting_glucose: float = Field(..., ge=40, le=400)
    ldl_cholesterol: float = Field(..., ge=20, le=400)
    hdl_cholesterol: float = Field(..., ge=10, le=150)
    crp: float = Field(..., ge=0, le=100)
    homocysteine: float = Field(..., ge=0, le=80)
    bdnf: float = Field(..., ge=0, le=80)
    oxidative_stress_index: float = Field(..., ge=0, le=10)
    omega3_index: float = Field(..., ge=0, le=20)
    sleep_hours: float = Field(..., ge=0, le=16)
    physical_activity_mets: float = Field(..., ge=0, le=200)

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 62,
                "systolic_bp": 138,
                "fasting_glucose": 104,
                "ldl_cholesterol": 142,
                "hdl_cholesterol": 48,
                "crp": 3.1,
                "homocysteine": 12.4,
                "bdnf": 19.5,
                "oxidative_stress_index": 1.25,
                "omega3_index": 4.8,
                "sleep_hours": 6.2,
                "physical_activity_mets": 9.0,
            }
        }
    }


class PredictionResponse(BaseModel):
    elevated_risk: int
    risk_label: str
    probability_elevated: float
    top_contributors: List[str]


class BatchRequest(BaseModel):
    samples: List[BiomarkerInput]


class BatchResponse(BaseModel):
    predictions: List[PredictionResponse]


# ---------------------------------------------------------------------------
# FastAPI app + lifespan
# ---------------------------------------------------------------------------

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    artifacts = train_model()
    _state["pipeline"] = artifacts["pipeline"]
    _state["metrics"] = artifacts["metrics"]
    yield
    _state.clear()


app = FastAPI(
    title="Neuroprotection ML API",
    description=(
        "Predicts elevated neuroprotection risk from a panel of biomarkers "
        "and lifestyle features using a gradient-boosted classifier trained "
        "on a synthetic dataset."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _rank_contributors(sample: BiomarkerInput) -> List[str]:
    """Heuristic explanation: flag features that deviate adversely from
    population means used to generate the training data."""
    adverse = {
        "age": ("high", 65),
        "systolic_bp": ("high", 135),
        "fasting_glucose": ("high", 110),
        "ldl_cholesterol": ("high", 140),
        "hdl_cholesterol": ("low", 45),
        "crp": ("high", 3.0),
        "homocysteine": ("high", 12.0),
        "bdnf": ("low", 18.0),
        "oxidative_stress_index": ("high", 1.2),
        "omega3_index": ("low", 4.5),
        "sleep_hours": ("low", 6.5),
        "physical_activity_mets": ("low", 8.0),
    }
    flagged = []
    data = sample.model_dump()
    for feature, (direction, threshold) in adverse.items():
        value = data[feature]
        if direction == "high" and value >= threshold:
            flagged.append(f"{feature}={value:.2f} (high)")
        elif direction == "low" and value <= threshold:
            flagged.append(f"{feature}={value:.2f} (low)")
    return flagged[:5]


def _predict_one(sample: BiomarkerInput) -> PredictionResponse:
    pipeline = _state.get("pipeline")
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model not ready")
    row = pd.DataFrame([[getattr(sample, f) for f in FEATURE_NAMES]], columns=FEATURE_NAMES)
    proba = float(pipeline.predict_proba(row)[0, 1])
    label = int(proba >= 0.5)
    return PredictionResponse(
        elevated_risk=label,
        risk_label=RISK_LABELS[label],
        probability_elevated=round(proba, 4),
        top_contributors=_rank_contributors(sample),
    )


@app.get("/")
def root():
    return {
        "name": "Neuroprotection ML API",
        "version": app.version,
        "endpoints": ["/health", "/features", "/model/info", "/predict", "/batch_predict"],
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "pipeline" in _state}


@app.get("/features")
def features():
    return {"features": FEATURE_NAMES, "descriptions": FEATURE_DESCRIPTIONS}


@app.get("/model/info")
def model_info():
    if "pipeline" not in _state:
        raise HTTPException(status_code=503, detail="Model not ready")
    pipeline: Pipeline = _state["pipeline"]
    clf = pipeline.named_steps["clf"]
    importances = dict(
        sorted(
            zip(FEATURE_NAMES, clf.feature_importances_.tolist()),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )
    return {
        "algorithm": "GradientBoostingClassifier",
        "n_features": len(FEATURE_NAMES),
        "metrics": _state["metrics"],
        "feature_importances": importances,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(sample: BiomarkerInput):
    return _predict_one(sample)


@app.post("/batch_predict", response_model=BatchResponse)
def batch_predict(request: BatchRequest):
    if not request.samples:
        raise HTTPException(status_code=400, detail="samples must not be empty")
    return BatchResponse(predictions=[_predict_one(s) for s in request.samples])
