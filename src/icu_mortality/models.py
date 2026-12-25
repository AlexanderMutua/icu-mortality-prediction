"""The three dissertation models, plus logistic regression as a simple baseline."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class ConvNet(ClassifierMixin, BaseEstimator):
    """One-dimensional convolutional network with the dissertation's layers."""

    def __init__(self, epochs=100, seed=0):
        self.epochs = epochs
        self.seed = seed

    def fit(self, X, y):
        from tensorflow import keras
        from tensorflow.keras import layers

        keras.utils.set_random_seed(self.seed)
        self.classes_ = np.array([0, 1])
        self.model_ = keras.Sequential([
            keras.Input((X.shape[1], 1)),
            layers.Conv1D(64, 7, activation="relu"),
            layers.Dropout(0.5),
            layers.Conv1D(32, 3, activation="relu"),
            layers.Conv1D(16, 2, activation="relu"),
            layers.MaxPooling1D(2),
            layers.Flatten(),
            layers.Dense(32, activation="relu"),
            layers.Dense(2, activation="softmax"),
        ])
        self.model_.compile(optimizer=keras.optimizers.Adam(1e-3),
                            loss="sparse_categorical_crossentropy")
        self.model_.fit(X[..., None], np.asarray(y), epochs=self.epochs, batch_size=32, verbose=0)
        return self

    def predict_proba(self, X):
        return self.model_.predict(X[..., None], verbose=0)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


def _pipeline(model):
    """Fill gaps and scale using the training fold only."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


MODELS = {
    "Logistic regression": lambda seed: _pipeline(LogisticRegression(C=0.1, max_iter=2000)),
    "SVM": lambda seed: _pipeline(SVC(kernel="rbf")),
    "Random forest": lambda seed: _pipeline(
        RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=seed)
    ),
    "CNN": lambda seed: _pipeline(ConvNet(seed=seed)),
}
