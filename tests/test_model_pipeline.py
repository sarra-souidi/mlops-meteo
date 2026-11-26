"""Tests unitaires des fonctions de model_pipeline.py."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from model_pipeline import (  # noqa: E402
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)


def test_prepare_data():
    X_train, X_test, y_train, y_test = prepare_data("meteo.csv")
    assert len(X_train) == 75
    assert len(X_test) == 25
    assert list(X_train.columns) == ["humidite"]


def test_train_and_evaluate():
    X_train, X_test, y_train, y_test = prepare_data("meteo.csv")
    model = train_model(X_train, y_train)
    accuracy = evaluate_model(model, X_test, y_test)
    assert accuracy >= 0.7


def test_save_and_load(tmp_path):
    X_train, X_test, y_train, y_test = prepare_data("meteo.csv")
    model = train_model(X_train, y_train)
    path = tmp_path / "model_test.pkl"
    save_model(model, path)
    assert path.exists()
    assert load_model(path) is not None


def test_predict():
    X_train, X_test, y_train, y_test = prepare_data("meteo.csv")
    model = train_model(X_train, y_train)
    resultat_humide, _ = predict(model, 95)
    resultat_sec, _ = predict(model, 25)
    assert resultat_humide == 1
    assert resultat_sec == 0
