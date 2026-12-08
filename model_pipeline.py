"""
model_pipeline.py
Fonctions modularisées du projet "Prédiction de pluie".
Chaque étape du pipeline ML est une fonction réutilisable.
Le suivi des expériences est fait avec MLflow.
"""

import os

import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# ---------------------------------------------------------------
# Configuration MLflow
# ---------------------------------------------------------------
# Base locale par défaut, ou serveur MLflow (conteneur) si la variable est définie
# ex. : export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MLFLOW_EXPERIMENT = "prediction-pluie"

MLFLOW_MODEL_DIR = "mlflow_model"


def init_mlflow():
    """Configurer MLflow (base SQLite + expérience) avant d'enregistrer un run."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


def prepare_data(path="meteo.csv"):
    """
    Charger et prétraiter les données.

    Args:
        path (str): chemin du fichier CSV.

    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    df = pd.read_csv(path)
    df = df.dropna()  # supprimer les lignes incomplètes

    X = df[["humidite"]]
    y = df["pluie"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train, C=1.0, max_iter=100):
    """
    Entraîner le modèle LogisticRegression et l'enregistrer dans MLflow.

    Args:
        X_train (DataFrame): variables d'entraînement.
        y_train (Series): cible d'entraînement.
        C (float): force de régularisation (hyperparamètre).
        max_iter (int): nombre maximal d'itérations (hyperparamètre).

    Returns:
        LogisticRegression: modèle entraîné.
    """
    init_mlflow()
    with mlflow.start_run(run_name="train"):
        model = LogisticRegression(C=C, max_iter=max_iter)
        model.fit(X_train, y_train)

        # Hyperparamètres
        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("C", C)
        mlflow.log_param("max_iter", max_iter)
        mlflow.log_param("n_train", len(X_train))

        # Métrique sur les données d'entraînement
        train_accuracy = accuracy_score(y_train, model.predict(X_train))
        mlflow.log_metric("train_accuracy", train_accuracy)

        # Modèle
        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_train.head(3),
            serialization_format="cloudpickle",
        )
    return model


def evaluate_model(model, X_test, y_test):
    """
    Évaluer les performances du modèle et les enregistrer dans MLflow.

    Args:
        model: modèle entraîné.
        X_test (DataFrame): variables de test.
        y_test (Series): cible de test.

    Returns:
        float: accuracy du modèle.
    """
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    matrice = confusion_matrix(y_test, predictions)
    rapport = classification_report(y_test, predictions, zero_division=0)

    print("Accuracy :", round(accuracy, 3))
    print("Matrice de confusion :\n", matrice)
    print(rapport)

    init_mlflow()
    with mlflow.start_run(run_name="evaluate"):
        # Métriques
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision_score(y_test, predictions))
        mlflow.log_metric("recall", recall_score(y_test, predictions))
        mlflow.log_metric("f1_score", f1_score(y_test, predictions))

        # Artefact : rapport d'évaluation enregistré dans un fichier
        with open("rapport_evaluation.txt", "w") as f:
            f.write(f"Accuracy : {accuracy:.3f}\n\n")
            f.write(f"Matrice de confusion :\n{matrice}\n\n")
            f.write(rapport)
        mlflow.log_artifact("rapport_evaluation.txt", artifact_path="rapports")
    return accuracy


def save_model(model, path="model_pluie.pkl"):
    """
    Sauvegarder le modèle entraîné avec joblib.

    Args:
        model: modèle entraîné.
        path (str): chemin du fichier de sauvegarde.
    """
    joblib.dump(model, path)
    print(f"Modèle sauvegardé dans {path}")


def load_model(path="model_pluie.pkl"):
    """
    Charger un modèle sauvegardé.

    Args:
        path (str): chemin du fichier du modèle.

    Returns:
        modèle chargé.
    """
    model = joblib.load(path)
    print(f"Modèle chargé depuis {path}")
    return model


def predict(model, humidite):
    """
    Prédire s'il va pleuvoir pour un taux d'humidité donné.

    Args:
        model: modèle entraîné.
        humidite (int): taux d'humidité (%).

    Returns:
        tuple: (prédiction 0/1, probabilité de pluie)
    """
    nouveau_jour = pd.DataFrame({"humidite": [humidite]})
    resultat = model.predict(nouveau_jour)[0]
    proba = model.predict_proba(nouveau_jour)[0][1]
    return resultat, proba


def export_mlflow_model(dst=MLFLOW_MODEL_DIR):
    """
    Récupérer le modèle du dernier run "train" enregistré dans MLflow
    et le copier dans un dossier local (utilisé par l'image Docker).

    Args:
        dst (str): dossier de destination du modèle MLflow.

    Returns:
        str: identifiant (run_id) du run MLflow exporté.
    """
    import shutil

    init_mlflow()
    runs = mlflow.search_runs(
        experiment_names=[MLFLOW_EXPERIMENT],
        filter_string="attributes.run_name = 'train'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if runs.empty:
        raise RuntimeError("Aucun run 'train' dans MLflow : entraînez d'abord.")
    run_id = runs.iloc[0]["run_id"]

    shutil.rmtree(dst, ignore_errors=True)
    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    mlflow.sklearn.save_model(model, dst, serialization_format="cloudpickle")
    print(f"Modèle MLflow du run {run_id} exporté dans {dst}/")
    return run_id


def load_mlflow_model(path=MLFLOW_MODEL_DIR):
    """
    Charger un modèle au format MLflow depuis un dossier local.

    Args:
        path (str): dossier contenant le modèle MLflow (fichier MLmodel).

    Returns:
        modèle scikit-learn chargé.
    """
    model = mlflow.sklearn.load_model(path)
    print(f"Modèle MLflow chargé depuis {path}/")
    return model
