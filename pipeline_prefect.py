"""
pipeline_prefect.py
Pipeline MLOps du projet "Prédiction de pluie" orchestré avec Prefect.

Utilisation :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train        (ou --flow entrainement)
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow install
    python pipeline_prefect.py --flow api
    python pipeline_prefect.py --flow docker-build
    python pipeline_prefect.py --flow docker-run
    python pipeline_prefect.py --flow docker-push
    python pipeline_prefect.py --flow cd
    python pipeline_prefect.py --flow stack
    python pipeline_prefect.py --flow stack-down
"""

import argparse
import os
import subprocess
import sys

from prefect import flow, task, get_run_logger

from model_pipeline import export_mlflow_model
from main import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
    DATA_PATH,
    MODEL_PATH,
)

PYTHON_BIN = sys.executable  # le python du venv actif
CODE_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "app.py",
    "export_model.py",
]

# Docker : nom de l'image (prénom_nom_classe_mlops) et compte Docker Hub
IMAGE_NAME = "sarra_souidi_4das_i10_mlops"
DOCKERHUB_USER = os.environ.get("DOCKERHUB_USER", "sarrasouidi")
CONTAINER_NAME = "api-meteo"


def _run(cmd):
    """Exécuter une commande shell et arrêter le pipeline si elle échoue."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        logger.info(result.stdout)
    if result.returncode != 0:
        logger.error(result.stderr)
        raise RuntimeError(f"Échec de la commande : {' '.join(cmd)}")


# ---------------------------------------------------------------
# Tâches liées au projet (Git) et à l'environnement
# ---------------------------------------------------------------
@task(name="git-pull")
def git_pull():
    """Récupérer la dernière version du projet depuis le repo Git distant."""
    logger = get_run_logger()
    result = subprocess.run(["git", "pull"], capture_output=True, text=True)
    if result.returncode == 0:
        logger.info("Projet à jour : %s", result.stdout.strip())
    else:
        logger.warning("git pull ignoré : %s", result.stderr.strip())


@task(name="install-dependencies")
def install_dependencies():
    """Installer les dépendances listées dans requirements.txt."""
    _run([PYTHON_BIN, "-m", "pip", "install", "-q", "-r", "requirements.txt"])


# ---------------------------------------------------------------
# Tâches liées au suivi du code
# ---------------------------------------------------------------
@task(name="format-code")
def format_code():
    """Formater le code avec black."""
    _run([PYTHON_BIN, "-m", "black", *CODE_FILES])


@task(name="quality-code")
def quality_code():
    """Vérifier la qualité du code avec flake8."""
    _run([PYTHON_BIN, "-m", "flake8", "--max-line-length=88", *CODE_FILES])


@task(name="unit-tests")
def unit_tests():
    """Exécuter les tests unitaires avec pytest."""
    _run([PYTHON_BIN, "-m", "pytest", "-v", "tests/"])


# ---------------------------------------------------------------
# Tâches liées aux données et au modèle (fonctions de main.py)
# ---------------------------------------------------------------
@task(name="prepare-data")
def task_prepare_data():
    """Charger et préparer les données."""
    X_train, X_test, y_train, y_test = prepare_data(DATA_PATH)
    get_run_logger().info("Train = %s | Test = %s", X_train.shape, X_test.shape)
    return X_train, X_test, y_train, y_test


@task(name="train-model")
def task_train_model(X_train, y_train):
    """Entraîner le modèle."""
    model = train_model(X_train, y_train)
    get_run_logger().info("Modèle entraîné !")
    return model


@task(name="save-model")
def task_save_model(model):
    """Sauvegarder le modèle."""
    save_model(model, MODEL_PATH)


@task(name="load-model")
def task_load_model():
    """Charger le modèle sauvegardé."""
    return load_model(MODEL_PATH)


@task(name="evaluate-model")
def task_evaluate_model(model, X_test, y_test):
    """Évaluer le modèle."""
    accuracy = evaluate_model(model, X_test, y_test)
    get_run_logger().info("Accuracy = %.3f", accuracy)
    return accuracy


@task(name="predict")
def task_predict(model, humidite=85):
    """Prédire s'il va pleuvoir pour un taux d'humidité."""
    resultat, proba = predict(model, humidite)
    texte = "Pluie" if resultat == 1 else "Pas de pluie"
    get_run_logger().info(
        "Humidité %s %% -> %s (%.1f %%)", humidite, texte, proba * 100
    )
    return resultat


@task(name="run-api")
def run_api():
    """Lancer l'API FastAPI avec uvicorn (Ctrl+C pour arrêter)."""
    logger = get_run_logger()
    logger.info("API disponible sur http://127.0.0.1:8000/docs")
    cmd = [PYTHON_BIN, "-m", "uvicorn", "app:app", "--reload"]
    cmd += ["--host", "0.0.0.0", "--port", "8000"]
    subprocess.run(cmd)


# ---------------------------------------------------------------
# Tâches Docker (Atelier 6)
# ---------------------------------------------------------------
@task(name="export-mlflow-model")
def task_export_mlflow_model():
    """Copier le modèle du dernier run MLflow dans mlflow_model/."""
    run_id = export_mlflow_model()
    get_run_logger().info("Modèle MLflow exporté (run %s)", run_id)


@task(name="docker-build")
def docker_build():
    """Construire l'image Docker de l'API."""
    _run(["docker", "build", "-t", IMAGE_NAME, "."])


@task(name="docker-run")
def docker_run():
    """(Re)lancer le conteneur de l'API sur le port 8000."""
    subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], capture_output=True)
    _run(
        [
            "docker",
            "run",
            "-d",
            "-p",
            "8000:8000",
            "--name",
            CONTAINER_NAME,
            IMAGE_NAME,
        ]
    )
    get_run_logger().info("API disponible sur http://127.0.0.1:8000/docs")


@task(name="docker-push")
def docker_push():
    """Taguer l'image puis la pousser sur Docker Hub."""
    remote = f"{DOCKERHUB_USER}/{IMAGE_NAME}:latest"
    _run(["docker", "tag", IMAGE_NAME, remote])
    _run(["docker", "push", remote])
    get_run_logger().info("Image publiée : %s", remote)


@task(name="compose-up")
def compose_up():
    """Lancer les 3 conteneurs (API, interface web, MLflow) avec docker compose."""
    # supprimer les anciens conteneurs lancés avec "docker run"
    for name in [CONTAINER_NAME, "web-meteo", "mlflow-meteo"]:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    _run(["docker", "compose", "up", "-d", "--build"])
    logger = get_run_logger()
    logger.info("API       : http://127.0.0.1:8000/docs")
    logger.info("Interface : http://127.0.0.1:8090")
    logger.info("MLflow    : http://127.0.0.1:5000")


@task(name="compose-down")
def compose_down():
    """Arrêter et supprimer les conteneurs du docker compose."""
    _run(["docker", "compose", "down"])


# ---------------------------------------------------------------
# Flows
# ---------------------------------------------------------------
@flow(name="install", log_prints=True)
def flow_install():
    """Installer les dépendances."""
    install_dependencies()


@flow(name="code", log_prints=True)
def flow_code():
    """Formatage, qualité du code et tests unitaires."""
    format_code()
    quality_code()
    unit_tests()


@flow(name="train", log_prints=True)
def flow_train():
    """Préparer les données, entraîner et sauvegarder le modèle."""
    X_train, X_test, y_train, y_test = task_prepare_data()
    model = task_train_model(X_train, y_train)
    task_save_model(model)


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
    """Charger le modèle sauvegardé et l'évaluer."""
    X_train, X_test, y_train, y_test = task_prepare_data()
    model = task_load_model()
    task_evaluate_model(model, X_test, y_test)


@flow(name="all", log_prints=True)
def flow_all():
    """Pipeline complet : git, dépendances, code, données, modèle."""
    git_pull()
    install_dependencies()
    flow_code()
    X_train, X_test, y_train, y_test = task_prepare_data()
    model = task_train_model(X_train, y_train)
    task_save_model(model)
    model = task_load_model()
    task_evaluate_model(model, X_test, y_test)
    task_predict(model, 85)


@flow(name="api", log_prints=True)
def flow_api():
    """Lancer l'API REST de prédiction."""
    run_api()


@flow(name="docker-build", log_prints=True)
def flow_docker_build():
    """Exporter le modèle MLflow puis construire l'image Docker."""
    task_export_mlflow_model()
    docker_build()


@flow(name="docker-run", log_prints=True)
def flow_docker_run():
    """Lancer le conteneur de l'API."""
    docker_run()


@flow(name="docker-push", log_prints=True)
def flow_docker_push():
    """Pousser l'image sur Docker Hub."""
    docker_push()


@flow(name="cd", log_prints=True)
def flow_cd():
    """CD : modèle MLflow -> image Docker -> Docker Hub -> conteneur lancé."""
    task_export_mlflow_model()
    docker_build()
    docker_push()
    docker_run()


@flow(name="stack", log_prints=True)
def flow_stack():
    """Exporter le modèle MLflow puis lancer API + interface web + MLflow."""
    task_export_mlflow_model()
    compose_up()


@flow(name="stack-down", log_prints=True)
def flow_stack_down():
    """Arrêter tous les conteneurs du projet."""
    compose_down()


FLOWS = {
    "install": flow_install,
    "code": flow_code,
    "train": flow_train,
    "entrainement": flow_train,
    "evaluate": flow_evaluate,
    "all": flow_all,
    "api": flow_api,
    "docker-build": flow_docker_build,
    "docker-run": flow_docker_run,
    "docker-push": flow_docker_push,
    "cd": flow_cd,
    "stack": flow_stack,
    "stack-down": flow_stack_down,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline MLOps avec Prefect")
    parser.add_argument("--flow", required=True, choices=FLOWS.keys())
    args = parser.parse_args()
    FLOWS[args.flow]()
