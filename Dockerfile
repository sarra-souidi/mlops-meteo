# ---------------------------------------------------------------
# Dockerfile - API "Prédiction de pluie" (FastAPI + modèle MLflow)
# Atelier 6 : Conteneurisation avec Docker
# ---------------------------------------------------------------

# Image de base légère avec Python 3.12 (même version que le venv WSL)
FROM python:3.12-slim

LABEL maintainer="Sarra Souidi"
LABEL description="API FastAPI de prédiction de pluie avec un modèle MLflow"

# Pas de fichiers .pyc, logs affichés directement, pas de cache pip
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_MODEL_DIR=mlflow_model

# Dossier de travail dans le conteneur
WORKDIR /app

# 1) Installer uniquement les dépendances nécessaires à l'API
#    (copiées seules pour profiter du cache Docker)
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# 2) Copier le projet (les fichiers inutiles sont exclus par .dockerignore)
#    dont le modèle exporté depuis MLflow : dossier mlflow_model/
COPY . .

# Port de l'API FastAPI
EXPOSE 8000

# 3) Lancer le web service FastAPI
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
