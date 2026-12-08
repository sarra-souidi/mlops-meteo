# Image du serveur MLflow (Excellence 2)
# Lance l'interface MLflow pour consulter les métriques et stocker les modèles
FROM python:3.12-slim

LABEL maintainer="Sarra Souidi"
LABEL description="Serveur MLflow de suivi des expériences (projet prédiction de pluie)"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Même version que dans le venv du projet
RUN pip install --no-cache-dir --default-timeout=300 mlflow==3.18.0

# Dossier des données MLflow (monté depuis le projet, voir docker-compose.yml)
WORKDIR /mlflow

EXPOSE 5000

# Base SQLite + stockage des modèles dans le volume monté
CMD ["sh", "-c", "mlflow server --backend-store-uri sqlite:///${MLFLOW_DATA}/mlflow.db --default-artifact-root ${MLFLOW_DATA}/mlruns --host 0.0.0.0 --port 5000"]
