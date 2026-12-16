"""The Trainer: configuration, orchestration and backend dispatch."""

from __future__ import annotations

from collections.abc import Callable
import logging
from typing import TYPE_CHECKING

import numpy as np
from skbase.base import BaseMetaObject
from skbase.utils.dependencies import _check_soft_dependencies

from pyqit.base.base_object import _PyQitObject
from pyqit.core.callbacks import HistoryCallback, LoopState, ModelCheckpoint
from pyqit.core.config import get_backend, set_seed
from pyqit.core.trainer._reporting import ModelReporter
from pyqit.core.trainer.history import TrainingHistory
from pyqit.core.trainer.loops import get_training_loop
from pyqit.data.datamodule import DataModule

if TYPE_CHECKING:
    from pyqit.models.base.base import BaseModel


class Trainer(_PyQitObject):
    """Orchestrates a training run and dispatches it to a backend loop.

    The Trainer trains nothing itself. It seeds, sets the DataModule up, prints
    the run summary, optionally runs the barren-plateau pre-flight, assembles
    the callback list, and hands off to the loop registered for the active
    backend.

    Its parameters are the ones that mean the same thing on every backend;
    anything backend-specific goes through ``backend_kwargs``.

    Parameters
    ----------
    max_epochs : int, default 30
    learning_rate : float or dict, default 0.01
        One rate for every weight, or a mapping such as
        ``{"classical": 0.005, "circuit": 0.05}``. Its keys name layers from
        ``model.weight_groups()``, the kinds ``"quantum"`` and
        ``"classical"``, or both. In a pipeline a layer takes its stage's
        name. A layer's own name wins over its kind, and every layer needs a
        rate.
    batch_size : int, optional
        Applied to the DataModule at ``setup``, overriding its own setting.
        ``None`` keeps the DataModule's.
    optimizer : type or callable, optional
        An optimizer class or a function. A class must come from the active
        backend's library, so a ``torch.optim.Optimizer`` subclass on torch or
        a ``qml.GradientDescentOptimizer`` subclass on pennylane. The loop
        builds it with the library's defaults at each layer's rate. A function
        takes the weight groups and returns the optimizer, the same as
        ``BaseModel.configure_optimizers``. Use one for weight decay or a
        different optimizer per layer. It replaces the model's own
        ``configure_optimizers``. ``None`` leaves the choice to the model,
        which trains with Adam unless it overrides that method.
    loss_fn : str or callable, default "mse"
        A name from ``loss_registry()``, or a callable taking ``(preds, y)``.
    callbacks : list of BaseCallback, optional
        Run on both backends. Lightning callbacks are not accepted.
    verbose : {0, 1, 2}, default 2
        ``0`` silent, ``1`` progress only, ``2`` progress plus the model table.
    seed : int, optional
        Seeded before anything stochastic runs. Weights are drawn at model
        construction, so reproducing them needs ``pyqit.set_seed`` before the
        model is built; this covers training and diagnostics only.
    enable_checkpointing : bool, default False
        Installs a default ``ModelCheckpoint``. For any other policy, pass your
        own through ``callbacks``.
    checkpoint_dir : str, optional
        Directory for the default checkpoint. Defaults to ``"checkpoints"``.
    logger : bool or object, default False
        Forwarded to Lightning on the torch backend; ignored on pennylane.
    check_bp : bool, default False
        Run the barren-plateau gradient-variance check before training.
    bp_samples : int, default 200
        Gradients sampled by the check. Each costs one circuit execution under
        backprop and ``1 + 2 * n_params`` under parameter-shift, which is what
        shot-based devices and hardware use. The result reports the count.
    backend_kwargs : dict, optional
        Forwarded verbatim to ``lightning.pytorch.Trainer`` on the torch
        backend. Rejected on pennylane, which has no underlying trainer.
    """

    _tags = {
        "object_type": "trainer",
    }

    def __init__(
        self,
        max_epochs: int = 30,
        learning_rate: float | dict = 0.01,
        batch_size: int | None = None,
        optimizer: type | Callable | None = None,
        loss_fn: str | Callable = "mse",
        callbacks: list | None = None,
        verbose: int = 2,
        seed: int | None = 42,
        enable_checkpointing: bool = False,
        checkpoint_dir: str | None = None,
        logger: bool | object = False,
        check_bp: bool = False,
        bp_samples: int = 200,
        backend_kwargs: dict | None = None,
    ):
        self.max_epochs = max_epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.callbacks = callbacks
        self.verbose = verbose
        self.seed = seed
        self.enable_checkpointing = enable_checkpointing
        self.checkpoint_dir = checkpoint_dir
        self.logger = logger
        self.check_bp = check_bp
        self.bp_samples = bp_samples
        self.backend_kwargs = backend_kwargs
        super().__init__()

        self.backend = get_backend()

    def fit(
        self, model: BaseModel | BaseMetaObject, datamodule: DataModule
    ) -> TrainingHistory | dict:
        """Train ``model`` on ``datamodule``.

        Parameters
        ----------
        model : BaseModel or BaseMetaObject
            Trained in place. A ``QuantumPipeline`` trains every trainable
            stage in turn with this Trainer.
        datamodule : DataModule
            Set up here if it is not already.

        Returns
        -------
        TrainingHistory or dict
            Per-epoch losses, accuracies and timings; for a pipeline, one
            ``TrainingHistory`` per trained stage keyed by stage name.
        """
        self._check_backends(model, datamodule)
        if isinstance(model, BaseMetaObject):
            return model._fit(datamodule, self)
        return self._fit_model(model, datamodule)

    def _check_backends(self, model, datamodule: DataModule) -> None:
        found = {"Trainer": self.backend, "DataModule": datamodule._backend}
        steps = getattr(model, "steps", None)
        if steps is None:
            found[type(model).__name__] = model.backend
        else:
            found.update({name: stage.model.backend for name, stage in steps})
        if len(set(found.values())) > 1:
            built = ", ".join(f"{name} under {b!r}" for name, b in found.items())
            raise RuntimeError(
                f"These objects were built under different backends: {built}. "
                "Each one reads the backend when it is built, so call "
                "pyqit.set_backend before building any of them."
            )

    def _fit_model(
        self, model, datamodule: DataModule, show_summary: bool = True
    ) -> TrainingHistory:
        """Train anything exposing ``weights``, ``forward`` and ``update_weights``.

        ``show_summary=False`` withholds the per-model table and banner;
        ``QuantumPipeline`` passes it and prints one summary for every stage.
        """
        if self.seed is not None:
            set_seed(self.seed)

        loop = self._loop(show_summary=show_summary)
        reporter = loop.reporter

        self._setup_data(model, datamodule, stage="fit")
        reporter.model_summary(
            model, datamodule, self.backend, self.optimizer, self.learning_rate
        )

        if self.check_bp:
            self._run_bp_diagnostic(model, datamodule)

        history = TrainingHistory()
        callbacks = self._build_callbacks(history)
        state = LoopState(
            model=model,
            datamodule=datamodule,
            history=history,
            reporter=reporter,
            max_epochs=self.max_epochs,
        )

        loop.fit(model, datamodule, state, callbacks)
        return history

    def validate(
        self, model: BaseModel | BaseMetaObject, datamodule: DataModule
    ) -> dict:
        """Evaluate ``model`` on the validation split of ``datamodule``.

        Parameters
        ----------
        model : BaseModel or BaseMetaObject
            Evaluated with its current weights, which are not touched.
        datamodule : DataModule
            Set up here if it is not already. Must hold a validation split.

        Returns
        -------
        dict
            ``val_loss`` and ``val_acc`` under ``loss_fn``, as floats.
        """
        return self._evaluate(model, datamodule, "val")

    def test(self, model: BaseModel | BaseMetaObject, datamodule: DataModule) -> dict:
        """Evaluate ``model`` on the test split of ``datamodule``.

        Parameters
        ----------
        model : BaseModel or BaseMetaObject
            Evaluated with its current weights, which are not touched.
        datamodule : DataModule
            Set up here if it is not already. Must hold a test split.

        Returns
        -------
        dict
            ``test_loss`` and ``test_acc`` under ``loss_fn``, as floats.
        """
        return self._evaluate(model, datamodule, "test")

    def _evaluate(self, model, datamodule: DataModule, split: str) -> dict:
        """Score one split. Raises rather than falling back like ``predict``."""
        self._check_backends(model, datamodule)
        loop = self._loop(show_summary=False)
        self._setup_data(model, datamodule, stage=split)
        if getattr(datamodule, f"X_{split}") is None:
            raise ValueError(
                f"This DataModule has no {split} split. Give DataModule(split=...) "
                "a non-zero fraction for it, or use Trainer.predict, which falls "
                "back to whichever split exists."
            )
        with self._inference_context():
            return loop.evaluate(model, datamodule, split)

    def _loop(self, show_summary: bool):
        reporter = ModelReporter(
            verbose=self.verbose, max_epochs=self.max_epochs, show_summary=show_summary
        )
        return get_training_loop(self.backend, trainer=self, reporter=reporter)

    def predict(
        self,
        model: BaseModel | BaseMetaObject,
        datamodule: DataModule,
        return_format: str = "auto",
    ) -> np.ndarray:
        """Run ``model`` over the most specific split ``datamodule`` holds.

        Parameters
        ----------
        model : BaseModel or BaseMetaObject
            Used for inference only; weights are not touched.
        datamodule : DataModule
            Test split if present, else validation, else train.
        return_format : {"auto", "numpy", "torch", "pennylane"}, default "auto"
            ``"auto"`` follows whatever the model emits. ``"pennylane"``
            returns a ``pennylane.numpy.tensor`` rather than a bare
            ``ndarray``, for callers composing the result into further
            pnp-based code (a custom cost function, ``utils.diagnostic``).

        Returns
        -------
        numpy.ndarray or torch.Tensor
            Predictions for every sample in the chosen split.
        """
        self._check_backends(model, datamodule)
        self._setup_data(model, datamodule, stage="predict")

        loader = self._predict_loader(datamodule)
        with self._inference_context():
            all_preds = [model.predict_step(X_batch) for X_batch, _ in loader]

        if not all_preds:
            return np.array([])

        return self._collect(all_preds, return_format)

    def _setup_data(self, model, datamodule: DataModule, stage: str) -> None:
        """Set the DataModule up with the shaping ``model`` implies.

        Every entry point shares this so they cannot disagree about the
        encoder, which drives quantum prescaling: omitting it leaves inputs
        unscaled without raising. ``setup`` is idempotent, so calling this on an
        already-set-up DataModule only re-applies ``batch_size``.
        """
        datamodule.setup(
            stage=stage,
            batch_size=self.batch_size,
            n_qubits=getattr(model, "n_qubits", None),
            encoder=self._encoder_class(model),
        )

    def _build_callbacks(self, history: TrainingHistory) -> list:
        """Built-ins first, then the user's.

        ``HistoryCallback`` leads so anything downstream reading
        ``state.history`` sees the current epoch already recorded, and the
        checkpoint precedes user callbacks so a user callback observing
        ``on_fit_end`` sees the restored weights.
        """
        callbacks = [HistoryCallback(history)]
        if self.enable_checkpointing:
            callbacks.append(ModelCheckpoint(dirpath=self.checkpoint_dir))
        callbacks.extend(self.callbacks or [])
        return callbacks

    @staticmethod
    def _encoder_class(model) -> type | None:
        """The embedding class that drives prescaling, or None.

        Reads the public ``embedding_obj``; a mismatch silently disables
        prescaling rather than raising, so the name must stay in step with
        ``QuantumPipeline`` and the model classes.
        """
        embedding = getattr(model, "embedding_obj", None)
        return type(embedding) if embedding is not None else None

    def _run_bp_diagnostic(self, model, datamodule) -> None:
        """Pre-flight gradient-variance check."""
        from pyqit.utils.diagnostic import check_barren_plateau

        result = check_barren_plateau(
            model=model,
            datamodule_or_X=datamodule,
            num_samples=self.bp_samples,
            loss_name=self.loss_fn,
            plot=False,
        )
        if self.verbose >= 1:
            print(result)
        elif result.is_barren:
            logging.getLogger("pyqit.trainer").warning(
                "Barren Plateau detected! Gradient variance is critically low."
            )

    @staticmethod
    def _predict_loader(datamodule: DataModule):
        """The most specific split's loader: test, else val, else train."""
        if datamodule.X_test is not None:
            return datamodule.test_loader(shuffle=False)
        if datamodule.X_val is not None:
            return datamodule.val_loader(shuffle=False)
        return datamodule.train_loader(shuffle=False, drop_last=False)

    def _inference_context(self):
        """A no-grad context on torch, a null context elsewhere."""
        from contextlib import nullcontext

        if self.backend == "torch":
            import torch

            return torch.no_grad()

        return nullcontext()

    @staticmethod
    def _collect(all_preds: list, return_format: str):
        """Concatenate per-batch predictions into one array of ``return_format``."""
        from pyqit.utils.utils import _is_torch

        target = return_format
        if return_format == "auto":
            target = "torch" if _is_torch(all_preds[0]) else "numpy"

        if target == "torch":
            if not _check_soft_dependencies("torch", severity="none"):
                raise ImportError(
                    "return_format='torch' requires torch, which is not "
                    "installed. Use return_format='numpy' or 'auto'."
                )

            import torch

            return torch.cat(
                [p if _is_torch(p) else torch.as_tensor(p) for p in all_preds], dim=0
            )
        elif target in ("numpy", "pennylane"):
            merged = np.concatenate(
                [
                    p.detach().cpu().numpy() if _is_torch(p) else np.asarray(p)
                    for p in all_preds
                ],
                axis=0,
            )

            if target == "pennylane":
                import pennylane.numpy as pnp

                return pnp.array(merged, requires_grad=False)

            return merged
        else:
            raise ValueError(
                f"Unknown return_format {return_format!r}; expected one of "
                "'auto', 'numpy', 'torch', 'pennylane'."
            )

    def __repr__(self) -> str:
        return (
            f"Trainer(backend={self.backend!r}, "
            f"max_epochs={self.max_epochs}, learning_rate={self.learning_rate})"
        )

    @classmethod
    def get_test_params(cls):
        """List constructor kwargs used to parametrize this class in the test suite."""
        return [{"max_epochs": 1, "verbose": 0}]
