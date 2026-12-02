
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline

from ml.data import apply_label, process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    save_model,
    train_model,
)


def test_apply_label():
    """Test conversion of binary predictions into salary labels."""
    assert apply_label([1]) == ">50K"
    assert apply_label([0]) == "<=50K"


def test_train_model():
    """Test that training returns a fitted classification pipeline."""
    X_train = np.array([
        [1.0, 2.0],
        [2.0, 1.0],
        [3.0, 4.0],
        [4.0, 3.0],
        [5.0, 6.0],
        [6.0, 5.0],
    ])

    y_train = np.array([0, 0, 0, 1, 1, 1])

    model = train_model(X_train, y_train)

    assert isinstance(model, Pipeline)
    assert hasattr(model, "predict")


def test_inference():
    """Test that inference returns binary predictions."""
    X_train = np.array([
        [1.0, 2.0],
        [2.0, 1.0],
        [3.0, 4.0],
        [4.0, 3.0],
        [5.0, 6.0],
        [6.0, 5.0],
    ])

    y_train = np.array([0, 0, 0, 1, 1, 1])

    model = train_model(X_train, y_train)
    predictions = inference(model, X_train)

    assert len(predictions) == len(y_train)
    assert set(np.unique(predictions)).issubset({0, 1})


def test_compute_model_metrics():
    """Test precision, recall, and F1 calculations."""
    y = np.array([0, 0, 1, 1])
    predictions = np.array([0, 1, 1, 1])

    precision, recall, f1 = compute_model_metrics(y, predictions)

    assert np.isclose(precision, 2 / 3)
    assert np.isclose(recall, 1.0)
    assert np.isclose(f1, 0.8)


def test_process_data_and_model_persistence(tmp_path):
    """Test preprocessing and saving/loading a trained model."""
    data = pd.DataFrame({
        "age": [25, 30, 45, 50, 35, 55],
        "workclass": [
            "Private", "Government", "Private",
            "Government", "Private", "Government"
        ],
        "salary": [
            "<=50K", "<=50K", ">50K",
            ">50K", "<=50K", ">50K"
        ],
    })

    X, y, encoder, lb = process_data(
        data,
        categorical_features=["workclass"],
        label="salary",
        training=True,
    )

    assert X.shape == (6, 3)
    assert len(y) == 6

    model = train_model(X, y)

    model_path = tmp_path / "model.pkl"
    save_model(model, str(model_path))
    loaded_model = load_model(str(model_path))

    predictions = inference(loaded_model, X)

    assert len(predictions) == 6
    assert set(np.unique(predictions)).issubset({0, 1})
