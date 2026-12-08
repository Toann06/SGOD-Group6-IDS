"""Dependency-light local FL client core for W04 interface testing."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ClientSpec:
    client_id: str
    n_features: int = 18
    num_classes: int = 2
    model_version: str = "linear-softmax-prototype-v1"
    schema_version: str = "PROPOSED"


def validate_xy(x: np.ndarray, y: np.ndarray, spec: ClientSpec) -> None:
    if not isinstance(x, np.ndarray) or x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != spec.n_features:
        raise ValueError("X must be float32 with shape (N, n_features)")
    if not isinstance(y, np.ndarray) or y.dtype != np.int64 or y.ndim != 1 or y.shape[0] != x.shape[0]:
        raise ValueError("y must be int64 with shape (N,)")
    if not np.isfinite(x).all() or not np.isin(y, np.arange(spec.num_classes)).all():
        raise ValueError("X must be finite and y must be in class range")


class LocalSoftmaxClient:
    def __init__(self, x: np.ndarray, y: np.ndarray, spec: ClientSpec, learning_rate: float = 0.05, seed: int = 42):
        validate_xy(x, y, spec)
        self.x, self.y, self.spec, self.learning_rate = x, y, spec, learning_rate
        rng = np.random.default_rng(seed)
        self.weights = [rng.normal(0, 0.01, (spec.n_features, spec.num_classes)).astype(np.float32), np.zeros(spec.num_classes, dtype=np.float32)]

    def get_parameters(self):
        return [item.copy() for item in self.weights]

    def set_parameters(self, parameters) -> None:
        if not isinstance(parameters, (tuple, list)) or len(parameters) != 2:
            raise ValueError("parameters must be [W, b]")
        w, b = parameters
        if (not isinstance(w, np.ndarray) or not isinstance(b, np.ndarray) or w.dtype != np.float32 or b.dtype != np.float32 or w.shape != (self.spec.n_features, self.spec.num_classes) or b.shape != (self.spec.num_classes,)):
            raise ValueError("parameter shape/dtype incompatible with client spec")
        self.weights = [w.copy(), b.copy()]

    def _probs(self):
        z = self.x @ self.weights[0] + self.weights[1]
        z -= z.max(axis=1, keepdims=True)
        exponentials = np.exp(z)
        return exponentials / exponentials.sum(axis=1, keepdims=True)

    def _metrics(self):
        probabilities = self._probs()
        loss = -np.log(probabilities[np.arange(len(self.y)), self.y] + 1e-12).mean()
        accuracy = float((probabilities.argmax(axis=1) == self.y).mean())
        return float(loss), accuracy

    def fit(self, parameters=None, config=None):
        if parameters is not None:
            self.set_parameters(parameters)
        epochs = int((config or {}).get("local_epochs", 1))
        if epochs < 1:
            raise ValueError("local_epochs must be >= 1")
        for _ in range(epochs):
            probabilities = self._probs()
            probabilities[np.arange(len(self.y)), self.y] -= 1
            probabilities /= len(self.y)
            self.weights[0] -= self.learning_rate * (self.x.T @ probabilities).astype(np.float32)
            self.weights[1] -= self.learning_rate * probabilities.sum(axis=0).astype(np.float32)
        loss, accuracy = self._metrics()
        return self.get_parameters(), len(self.y), {"loss": loss, "accuracy": accuracy, "client_id": self.spec.client_id, "model_version": self.spec.model_version}

    def evaluate(self, parameters=None, config=None):
        if parameters is not None:
            self.set_parameters(parameters)
        loss, accuracy = self._metrics()
        return loss, len(self.y), {"accuracy": accuracy, "client_id": self.spec.client_id, "model_version": self.spec.model_version}


def decode_partition_keys(keys: np.ndarray):
    keys = np.asarray(keys, dtype=np.int64)
    return (keys >> 32).astype(np.uint8), (keys & 0xFFFFFFFF).astype(np.int64)
