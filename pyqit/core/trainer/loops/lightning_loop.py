"""Torch backend loop: delegates to ``lightning.pytorch.Trainer``."""

from contextlib import contextmanager, nullcontext
import logging

from pyqit.core.trainer.loops.base import BaseTrainingLoop


@contextmanager
def _lightning_log_level(level: int):
    """Hold the ``lightning.pytorch`` logger at ``level`` for the block."""
    lit_logger = logging.getLogger("lightning.pytorch")
    previous = lit_logger.level
    lit_logger.setLevel(level)
    try:
        yield
    finally:
        lit_logger.setLevel(previous)


class LightningLoop(BaseTrainingLoop):
    """Run the fit through a real Lightning Trainer.

    None of the training mechanics are reimplemented; the loop translates
    pyqit's Trainer settings into Lightning's constructor, forwards
    ``backend_kwargs`` unchanged, and bridges pyqit callbacks onto Lightning's
    hooks.
    """

    _tags = {"backend": "torch"}

    # Derived from Trainer settings in fit().
    reserved_backend_kwargs = (
        "max_epochs",
        "callbacks",
        "logger",
        "enable_checkpointing",
        "enable_progress_bar",
        "limit_val_batches",
    )

    DEFAULT_ACCELERATOR = "cpu"

    def _default_optimizer(self):
        import torch

        return torch.optim.Adam

    def _optimizer_base(self) -> type:
        import torch

        return torch.optim.Optimizer

    def _from_class(self, cls, groups):
        return cls(list(groups.values()))

    def _check_optimizer(self, optimizer, groups) -> None:
        import torch

        if not isinstance(optimizer, torch.optim.Optimizer):
            raise ValueError(
                "On the torch backend the optimizer must be one "
                f"torch.optim.Optimizer over the weight groups. Got {optimizer!r}."
            )
        covered = {id(p) for g in optimizer.param_groups for p in g["params"]}
        missing = sorted(
            name
            for name, group in groups.items()
            if any(id(p) not in covered for p in group["params"])
        )
        if missing:
            raise ValueError(
                f"The optimizer leaves the layers {missing} out, so they would "
                "never train. Build it over every group."
            )

    @staticmethod
    def _require_lightning() -> None:
        from skbase.utils.dependencies import _check_soft_dependencies

        if not _check_soft_dependencies(["lightning", "torch"], severity="none"):
            raise ImportError(
                "The PyTorch backend requires both lightning and torch, and at "
                "least one is not installed. Install them with "
                "`pip install pyqit[all_extras]`."
            )

    def _lightning_kwargs(self) -> dict:
        extra = self._resolve_backend_kwargs()
        extra.setdefault("accelerator", self.DEFAULT_ACCELERATOR)
        extra.setdefault("enable_model_summary", False)
        return extra

    def fit(self, model, datamodule, state, callbacks: list) -> None:
        """Fit through Lightning. See ``BaseTrainingLoop.fit``."""
        self._require_lightning()

        from lightning.pytorch import Trainer as LightningTrainer

        from pyqit.core.adapters.lightning import (
            _LightningModelAdapter,
            _PyQitCallbackShim,
        )
        from pyqit.core.losses import get_loss_fn

        trainer = self.trainer
        extra = self._lightning_kwargs()

        self._emit(callbacks, "on_fit_start", state)
        start_epoch = len(state.history.train_loss)

        loss_func = get_loss_fn(trainer.loss_fn, backend="torch")
        pl_model = _LightningModelAdapter(
            model,
            loss_func,
            build_optimizer=lambda: self._build_optimizer(model),
            optimizer_state=state.optimizer_state,
        )
        pl_data = datamodule.to_lightning()
        has_val = datamodule.X_val is not None

        quiet = self.reporter.summary_suppressed
        log_ctx = _lightning_log_level(logging.WARNING) if quiet else nullcontext()

        with log_ctx:
            pl_trainer = LightningTrainer(
                max_epochs=max(trainer.max_epochs - start_epoch, 0),
                callbacks=[_PyQitCallbackShim(callbacks, state, start_epoch)],
                logger=trainer.logger,
                enable_progress_bar=(self.reporter.verbose >= 1),
                enable_checkpointing=False,
                # val_dataloader() returns None without a validation split,
                # which Lightning rejects outright.
                limit_val_batches=0 if not has_val else 1.0,
                **extra,
            )
            pl_trainer.fit(pl_model, datamodule=pl_data)

        self.reporter.success("Training complete.")

    def evaluate(self, model, datamodule, split: str) -> dict:
        """Run Lightning's ``validate``/``test``. See ``BaseTrainingLoop.evaluate``."""
        self._require_lightning()

        from lightning.pytorch import Trainer as LightningTrainer

        from pyqit.core.adapters.lightning import _LightningModelAdapter
        from pyqit.core.losses import get_loss_fn

        trainer = self.trainer
        loss_func = get_loss_fn(trainer.loss_fn, backend="torch")
        pl_model = _LightningModelAdapter(model, loss_func)

        with _lightning_log_level(logging.WARNING):
            pl_trainer = LightningTrainer(
                logger=False,
                enable_progress_bar=False,
                enable_checkpointing=False,
                **self._lightning_kwargs(),
            )
            run = pl_trainer.validate if split == "val" else pl_trainer.test
            (metrics,) = run(
                pl_model, datamodule=datamodule.to_lightning(), verbose=False
            )
        return {k: float(metrics[k]) for k in (f"{split}_loss", f"{split}_acc")}
