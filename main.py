"""
main.py
Exécute les étapes du pipeline via des arguments CLI.

Exemples :
    python3 main.py --prepare
    python3 main.py --train
    python3 main.py --evaluate
    python3 main.py --predict 85
    python3 main.py --all
"""

import argparse
from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)

DATA_PATH = "meteo.csv"
MODEL_PATH = "model_pluie.pkl"


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - Prédiction de pluie")
    parser.add_argument(
        "--prepare", action="store_true", help="Charger et préparer les données"
    )
    parser.add_argument(
        "--train", action="store_true", help="Entraîner et sauvegarder le modèle"
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="Évaluer le modèle sauvegardé"
    )
    parser.add_argument(
        "--predict",
        type=int,
        metavar="HUMIDITE",
        help="Prédire pour un taux d'humidité",
    )
    parser.add_argument("--all", action="store_true", help="Exécuter tout le pipeline")
    args = parser.parse_args()

    if args.prepare:
        X_train, X_test, y_train, y_test = prepare_data(DATA_PATH)
        print("Données préparées : train =", X_train.shape, "| test =", X_test.shape)

    if args.train:
        X_train, X_test, y_train, y_test = prepare_data(DATA_PATH)
        model = train_model(X_train, y_train)
        print("Modèle entraîné !")
        save_model(model, MODEL_PATH)

    if args.evaluate:
        X_train, X_test, y_train, y_test = prepare_data(DATA_PATH)
        model = load_model(MODEL_PATH)
        evaluate_model(model, X_test, y_test)

    if args.predict is not None:
        model = load_model(MODEL_PATH)
        resultat, proba = predict(model, args.predict)
        print("Prédiction :", "Pluie" if resultat == 1 else "Pas de pluie")
        print("Probabilité de pluie :", round(proba * 100, 1), "%")

    if args.all:
        X_train, X_test, y_train, y_test = prepare_data(DATA_PATH)
        model = train_model(X_train, y_train)
        evaluate_model(model, X_test, y_test)
        save_model(model, MODEL_PATH)
        model = load_model(MODEL_PATH)
        resultat, proba = predict(model, 85)
        print(
            "Test humidité 85 % :",
            "Pluie" if resultat == 1 else "Pas de pluie",
            f"({round(proba * 100, 1)} %)",
        )

    if not any(
        [args.prepare, args.train, args.evaluate, args.all, args.predict is not None]
    ):
        parser.print_help()


if __name__ == "__main__":
    main()
