"""
export_model.py
Récupère le modèle du dernier run "train" de MLflow et le copie dans
le dossier mlflow_model/, qui sera intégré dans l'image Docker.

Utilisation : python export_model.py
"""

from model_pipeline import export_mlflow_model

if __name__ == "__main__":
    export_mlflow_model()
