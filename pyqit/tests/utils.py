import numpy as np
import pytest

import pyqit
from pyqit.core.losses import get_loss_fn
from pyqit.tests.scenarios import make_scenario
from pyqit.utils.utils import _to_numpy

BACKENDS = ["pennylane", "torch"]


def _require(backend):
    if backend == "torch":
        pytest.importorskip("torch")
        pytest.importorskip("lightning")
    pyqit.set_backend(backend)


def _data(n_samples=20, n_features=2):
    scenario = make_scenario(n_samples=n_samples, n_features=n_features, seed=0)
    return scenario["X"], scenario["y"]


def _rows(shape, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random(shape), (np.arange(shape[0]) % 2).astype(float)


def _as_input(X, backend):
    if backend != "torch":
        return X
    import torch

    return torch.as_tensor(X)


def _record_inputs(model):
    """Keep a copy of every batch ``model.forward`` is handed."""
    seen, forward = [], model.forward

    def recording(X, **kwargs):
        seen.append(np.array(_to_numpy(X)))
        return forward(X, **kwargs)

    model.forward = recording
    return seen


def _mse_gradient(model, X, y):
    """Flat MSE gradient of ``model`` at its current weights, either backend."""
    if any(type(w).__module__.startswith("torch") for w in model.weights.values()):
        import torch

        for param in model.weights.values():
            param.grad = None
        loss = get_loss_fn("mse", backend="torch")
        loss(model.forward(torch.as_tensor(X)), torch.as_tensor(y)).backward()
        return np.concatenate(
            [_to_numpy(p.grad).ravel() for p in model.weights.values()]
        )

    import pennylane as qml
    import pennylane.numpy as pnp

    loss = get_loss_fn("mse", backend="pennylane")
    keys = list(model.weights)

    def cost(*weights):
        preds = model.forward(
            pnp.array(X, requires_grad=False), **dict(zip(keys, weights))
        )
        return loss(preds, pnp.array(y, requires_grad=False))

    grads = qml.grad(cost)(
        *[pnp.array(model.weights[k], requires_grad=True) for k in keys]
    )
    return np.concatenate([np.asarray(g).ravel() for g in grads])
