#!/bin/bash
# mlflow_ui.sh
# Commande automatisée : lance l'interface MLflow en arrière-plan
# avec le backend SQLite du projet.
# Utilisation : ./mlflow_ui.sh

cd "$(dirname "$0")"
source venv/bin/activate

nohup mlflow ui --backend-store-uri sqlite:///mlflow.db \
    --host 0.0.0.0 --port 5000 > mlflow_ui.log 2>&1 &

echo "Interface MLflow lancée : http://127.0.0.1:5000"
echo "Logs : mlflow_ui.log  |  Pour l'arrêter : pkill -f 'mlflow ui'"
