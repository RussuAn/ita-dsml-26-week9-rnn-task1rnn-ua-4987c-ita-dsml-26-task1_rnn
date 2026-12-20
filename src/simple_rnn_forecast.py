from __future__ import annotations
from typing import Dict, Tuple

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def make_windows(series: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    series = np.asarray(series, dtype=np.float32)

    if series.ndim != 1:
        raise ValueError("Series must be one-dimensional.")

    if not np.isfinite(series).all():
        raise ValueError("Series must contain only finite values.")

    if not isinstance(window, (int, np.integer)) or isinstance(window, bool):
        raise ValueError("Window must be an integer.")

    if window < 1 or window >= len(series):
        raise ValueError("Window must be between 1 and len(series) - 1.")

    X = np.array([
        series[i - window:i]
        for i in range(window, len(series))
    ], dtype=np.float32)

    y = series[window:].reshape(-1, 1)

    X = X.reshape(-1, window, 1)

    return X, y


def time_split(
    X: np.ndarray,
    y: np.ndarray,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:

    X = np.asarray(X)
    y = np.asarray(y)

    if X.ndim != 3:
        raise ValueError("X must have 3 dimensions.")

    if y.ndim not in (1, 2):
        raise ValueError("y must have 1 or 2 dimensions.")

    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of samples.")

    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("X and y must contain only finite values.")

    if not np.isfinite(train_frac) or not np.isfinite(val_frac):
        raise ValueError("Split fractions must be finite.")

    if train_frac <= 0 or val_frac <= 0 or train_frac + val_frac >= 1:
        raise ValueError("Invalid train_frac or val_frac.")

    n_samples = len(X)

    train_end = int(n_samples * train_frac)
    val_end = train_end + int(n_samples * val_frac)

    if train_end == 0 or val_end <= train_end or val_end >= n_samples:
        raise ValueError("Each split must contain at least one sample.")

    X_train = X[:train_end]
    y_train = y[:train_end]

    X_val = X[train_end:val_end]
    y_val = y[train_end:val_end]

    X_test = X[val_end:]
    y_test = y[val_end:]

    return (
        (X_train, y_train),
        (X_val, y_val),
        (X_test, y_test),
    )


def build_model(
    window: int,
    n_units: int = 64,
    dense_units: int = 32,
    dropout: float = 0.2,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:

    if window < 1:
        raise ValueError("Window must be positive.")

    if n_units < 1 or dense_units < 1:
        raise ValueError("Number of units must be positive.")

    if not 0 <= dropout < 1:
        raise ValueError("Dropout must be between 0 and 1.")

    if learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(window, 1)),

        tf.keras.layers.LSTM(n_units),

        tf.keras.layers.Dropout(dropout),

        tf.keras.layers.Dense(dense_units, activation="relu"),

        tf.keras.layers.Dense(1)
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="mse",
        metrics=["mae"]
    )

    return model


def train_model(
    series: np.ndarray,
    window: int,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    epochs: int = 30,
    batch_size: int = 64,
    seed: int = 42,
    verbose: int = 0,
) -> Tuple[tf.keras.Model, np.ndarray, np.ndarray, tf.keras.callbacks.History]:

    if epochs < 1:
        raise ValueError("Epochs must be positive.")

    if batch_size < 1:
        raise ValueError("Batch size must be positive.")

    tf.keras.utils.set_random_seed(seed)

    X, y = make_windows(series, window)

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = time_split(
        X, y,
        train_frac=train_frac,
        val_frac=val_frac
    )

    model = build_model(window)

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        verbose=verbose
    )

    return model, X_test, y_test, history


def evaluate_model(model: tf.keras.Model, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
    y_pred = model.predict(X_test, verbose=0)
    return {"mae": mae(y_test, y_pred), "rmse": rmse(y_test, y_pred)}


def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray, k: int = 250) -> None:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    k = int(min(k, len(y_true), len(y_pred)))

    plt.figure(figsize=(12, 4))
    plt.plot(y_true[:k], label="true")
    plt.plot(y_pred[:k], label="pred", alpha=0.9)
    plt.grid(True)
    plt.legend()
    plt.title("One-step forecast (first k test points)")
    plt.show()


def demo() -> None:
    tf.keras.utils.set_random_seed(123)
    rng = np.random.default_rng(123)

    t = np.arange(1200, dtype=np.float32)
    series = (
        0.001 * t
        + 2.0 * np.sin(2 * np.pi * t / 50.0)
        + 0.8 * np.sin(2 * np.pi * t / 16.0)
        + rng.normal(0, 0.2, size=len(t)).astype(np.float32)
    )

    model, X_test, y_test, _ = train_model(series, window=40, epochs=20, batch_size=64, seed=123, verbose=0)
    metrics = evaluate_model(model, X_test, y_test)
    print("Test metrics:", metrics)

    y_pred = model.predict(X_test, verbose=0)
    plot_predictions(y_test, y_pred, k=250)


if __name__ == "__main__":
    demo()
