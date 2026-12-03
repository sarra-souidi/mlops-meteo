"""
app.py
Service REST (FastAPI) qui expose la fonction predict() du projet
"Prédiction de pluie".

Lancement :
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
Documentation interactive :
    http://127.0.0.1:8000/docs
"""

import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, predict

MODEL_PATH = "model_pluie.pkl"

app = FastAPI(
    title="API Prédiction de pluie",
    description="Prédit s'il va pleuvoir demain selon le taux d'humidité.",
    version="1.0",
)

# Chargement du modèle entraîné depuis le disque (au démarrage de l'API)
model = load_model(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


class MeteoFeatures(BaseModel):
    """Caractéristiques envoyées à l'API."""

    humidite: float = Field(..., ge=0, le=100, description="Taux d'humidité (%)")

    model_config = {"json_schema_extra": {"examples": [{"humidite": 85}]}}


@app.get("/")
def accueil():
    """Vérifier que l'API fonctionne."""
    return {"message": "API Prédiction de pluie opérationnelle", "docs": "/docs"}


@app.post("/predict")
def predict_pluie(features: MeteoFeatures):
    """
    Effectue une prédiction en fonction des caractéristiques fournies.

    Args:
        features: un objet JSON contenant le taux d'humidité.

    Returns:
        dict: la prédiction (0/1), son libellé et la probabilité de pluie.

    Raises:
        HTTPException: si le modèle est absent ou si une erreur survient.
    """
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Modèle introuvable ({MODEL_PATH}). Lancez d'abord l'entraînement.",
        )
    try:
        resultat, proba = predict(model, features.humidite)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {e}")

    return {
        "prediction": int(resultat),
        "resultat": "Pluie" if resultat == 1 else "Pas de pluie",
        "probabilite_pluie": round(float(proba), 3),
    }
