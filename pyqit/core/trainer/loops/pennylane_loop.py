"""Hand-rolled training loop for the pennylane backend."""

from functools import partial
import time

import numpy as np
import pennylane as qml
import pennylane.numpy as pnp

from pyqit.core.losses import get_loss_fn
from pyqit.core.trainer.loops.base import BaseTrainingLoop
from pyqit.utils.utils import _hard_labels, _has_one_label_per_row, _is_classifier


class PennyLaneLoop(BaseTrainingLoop):
    """Functional training loop driven by ``qml`` optimizers.

    Weights are threaded through ``opt.step_and_cost`` as explicit arguments
    rather than mutated in place, which is what lets the same flat-kwargs
    routing serve both this loop and the barren-plateau sampler.
    """

    _tags = {"backend": "pennylane"}

    rejects = ("backend_kwargs",)
    warns = ("logger",)

    def _default_optimizer(self):
        return partial(qml.AdamOptimizer, beta2=0.999)

    def _optimizer_base(self) -> type:
        return qml.GradientDescentOptimizer

    def _from_class(self, cls, groups):
        return {name: cls(group["lr"]) for name, group in groups.items()}

    def _check_optimizer(self, optimizer, groups) -> None:
        if not (
            isinstance(optimizer, dict)
            and set(optimizer) == set(groups)
            and all(
                isinstance(o, qml.GradientDescentOptimizer) for o in optimizer.values()
            )
        ):
            raise ValueError(
                "On the pennylane backend the optimizer must be one "
                f"qml.GradientDescentOptimizer per layer, keyed {sorted(groups)}. "
                f"Got {optimizer!r}."
            )

    def fit(self, model, datamodule, state, callbacks: list) -> None:
        """Train ``model`` with a ``qml`` optimizer. See ``BaseTrainingLoop.fit``."""
        trainer = self.trainer
        loss_fn = get_loss_fn(trainer.loss_fn, backend="pennylane")

        groups = model.weight_groups()
        weight_keys = [k for group in groups.values() for k in group["keys"]]

        train_loader = datamodule.train_loader()
        val_loader = datamodule.val_loader(shuffle=False)
        is_classifier = _is_classifier(model)

        captured = {}

        def batch_cost(X_b, y_b, *weight_tensors):
            flat_kwargs = dict(zip(weight_keys, weight_tensors))
            preds = model.forward(X_b, **flat_kwargs)
            if preds.ndim == 0:
                preds = pnp.expand_dims(preds, axis=0)
            captured["preds"] = qml.math.unwrap(preds)
            return loss_fn(preds, y_b)

        self._emit(callbacks, "on_fit_start", state)

        opts = self._build_optimizer(model)
        for g, accumulation in (state.optimizer_state or {}).items():
            if g not in opts or not hasattr(opts[g], "accumulation"):
                raise ValueError(
                    f"The optimizer state holds a {g!r} layer, but this run "
                    f"trains {sorted(opts)}. Resume with the model and "
                    "optimizer that wrote it."
                )
            opts[g].accumulation = accumulation
        state.optimizer = opts
        current_weights = [
            pnp.array(model.weights[k], requires_grad=True) for k in weight_keys
        ]

        with self.reporter.progress() as progress:
            for epoch in range(len(state.history.train_loss), trainer.max_epochs):
                t0 = time.time()
                batch_losses, batch_sizes = [], []
                correct = total = 0

                for X_batch, y_batch in train_loader:
                    X_b = pnp.array(X_batch, requires_grad=False)
                    y_b = pnp.array(y_batch, requires_grad=False)

                    args = (X_b, y_b, *current_weights)
                    grad, batch_loss = qml.GradientDescentOptimizer.compute_grad(
                        batch_cost, args, {}
                    )
                    if batch_loss is None:
                        batch_loss = batch_cost(*args)
                    stepped, start = [], 0
                    for g, group in groups.items():
                        stop = start + len(group["keys"])
                        stepped += opts[g].apply_grad(
                            grad[start:stop], current_weights[start:stop]
                        )
                        start = stop
                    current_weights = stepped
                    batch_losses.append(float(batch_loss))
                    batch_sizes.append(len(y_batch))

                    if is_classifier and _has_one_label_per_row(y_batch):
                        y_true = np.asarray(y_batch).astype(int).flatten()
                        correct += np.sum(_hard_labels(captured["preds"]) == y_true)
                        total += len(y_true)

                model.update_weights(dict(zip(weight_keys, current_weights)))

                train_loss = float(np.average(batch_losses, weights=batch_sizes))
                train_acc = float(correct / total) if total else float("nan")
                val_loss, val_acc = self._evaluate(model, val_loader, loss_fn)

                state.epoch = epoch
                state.metrics = {
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "epoch_time": time.time() - t0,
                }
                self._emit(callbacks, "on_epoch_end", state)

                progress.update(
                    epoch, train_loss, val_loss, state.metrics["epoch_time"]
                )

                if state.stop:
                    break

            progress.finish()

        self._emit(callbacks, "on_fit_end", state)
        self.reporter.success("Training complete.")

    def evaluate(self, model, datamodule, split: str) -> dict:
        """Loss and accuracy on ``split``. See ``BaseTrainingLoop.evaluate``."""
        loss_fn = get_loss_fn(self.trainer.loss_fn, backend="pennylane")
        loader = getattr(datamodule, f"{split}_loader")(shuffle=False)
        loss, acc = self._evaluate(model, loader, loss_fn)
        return {f"{split}_loss": loss, f"{split}_acc": acc}

    @staticmethod
    def _evaluate(model, dataloader, loss_fn) -> tuple[float, float]:
        """Mean loss and hard-label accuracy over ``dataloader`` in one pass.

        Parameters
        ----------
        model : BaseModel
            Evaluated with its current weights.
        dataloader : iterable or None
            Yields ``(X, y)`` batches. ``None`` returns ``(nan, nan)``.
        loss_fn : callable
            Takes ``(preds, y)``.

        Returns
        -------
        tuple of (float, float)
            Mean loss and accuracy.
        """
        if dataloader is None:
            return float("nan"), float("nan")

        losses, sizes = [], []
        correct, total = 0, 0
        is_classifier = _is_classifier(model)

        for X_b, y_b in dataloader:
            preds = model.forward(X_b)
            losses.append(float(loss_fn(preds, pnp.array(y_b, requires_grad=False))))
            sizes.append(len(y_b))

            if is_classifier and _has_one_label_per_row(y_b):
                y_true = y_b.astype(int).flatten()
                correct += np.sum(_hard_labels(preds) == y_true)
                total += len(y_true)

        loss = float(np.average(losses, weights=sizes)) if losses else float("nan")
        accuracy = float(correct / total) if total > 0 else float("nan")
        return loss, accuracy
