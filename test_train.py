# 2 (B) Create test_train.py with four pytest tests, then run pytest and python


import pytest

from sklearn.metrics import accuracy_score, f1_score
from train import load_data, split_data, train_model


@pytest.fixture(scope="module")
def data():
    return load_data()


@pytest.fixture(scope="module")
def predictions(data):
    X, y = data

    X_train, X_test, y_train, y_test = split_data(X, y)

    model = train_model(X_train, y_train)

    y_pred = model.predict(X_test)

    return X_test, y_test, y_pred

# 2(B) i->the data has 5 features and 10,000 rows


def test_data_shape(data):
    X, y = data

    assert X.shape == (10000, 5)
    assert len(y) == 10000

# 2(B) ii -> the data has no missing values


def test_no_missing_values(data):
    X, y = data

    assert not X.isnull().any().any()
    assert not y.isnull().any()

# 2(B) iii -> the predictions have the same length as the test set and contain only 0 or 1


def test_predictions(predictions):
    X_test, y_test, y_pred = predictions

    assert len(y_pred) == len(X_test)
    assert len(y_pred) == len(y_test)
    assert set(y_pred).issubset({0, 1})

# 2(B) iv -> the F1 score is at least 0.70


def test_model_performance(predictions):
    _, y_test, y_pred = predictions

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")
    # batas f1 score
    assert f1 >= 0.70
