"""
model_pipeline.py
Fonctions modularisées du projet "Prédiction de pluie".
Chaque étape du pipeline ML est une fonction réutilisable.
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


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


def train_model(X_train, y_train):
    """
    Entraîner le modèle LogisticRegression.

    Args:
        X_train (DataFrame): variables d'entraînement.
        y_train (Series): cible d'entraînement.

    Returns:
        LogisticRegression: modèle entraîné.
    """
    model = LogisticRegression()
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """
    Évaluer les performances du modèle.

    Args:
        model: modèle entraîné.
        X_test (DataFrame): variables de test.
        y_test (Series): cible de test.

    Returns:
        float: accuracy du modèle.
    """
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print("Accuracy :", round(accuracy, 3))
    print("Matrice de confusion :\n", confusion_matrix(y_test, predictions))
    print(classification_report(y_test, predictions, zero_division=0))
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
