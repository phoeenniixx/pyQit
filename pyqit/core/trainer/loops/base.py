"""Base class for backend training loops."""

from abc import abstractmethod
import warnings

from pyqit.base.base_object import _PyQitObject


class BaseTrainingLoop(_PyQitObject):
    """One backend's fit mechanics.

    The Trainer has already seeded, set the DataModule up, printed the summary
    and run any diagnostic before a loop is asked to do anything.

    Tags
    ----
    backend : str
        The ``pyqit.set_backend`` value this loop serves; the registry keys on it.

    Attributes
    ----------
    reserved_backend_kwargs : tuple of str
        Keys the loop derives from Trainer settings, so ``backend_kwargs`` may
        not set them.
    rejects : tuple of str
        Trainer parameters this backend cannot honour. Passing one a non-default
        value raises.
    warns : tuple of str
        Trainer parameters this backend ignores but still trains correctly
        without. Passing one a non-default value warns.

    Parameters
    ----------
    trainer : Trainer
        The Trainer whose settings this loop runs under.
    reporter : ModelReporter
        Console output for the run.
    """

    _tags = {
        "object_type": "training_loop",
        "backend": None,
    }

    rejects: tuple[str, ...] = ()
    warns: tuple[str, ...] = ()
    reserved_backend_kwargs: tuple[str, ...] = ()

    def __init__(self, trainer, reporter):
        self.trainer = trainer
        self.reporter = reporter
        super().__init__()

        self._validate_config()

    def _learning_rates(self, model) -> dict:
        """Learning rate per layer, from a float or a mapping of layers and kinds.

        A mapping may name layers, the kinds ``"quantum"`` and ``"classical"``,
        or both. A layer's own name wins over its kind.
        """
        groups = model.weight_groups()
        lr = self.trainer.learning_rate
        if not isinstance(lr, dict):
            return dict.fromkeys(groups, lr)
        kinds = {g["kind"] for g in groups.values()}
        unknown = sorted(set(lr) - set(groups) - kinds)
        if unknown:
            raise ValueError(
                f"learning_rate names {unknown}, but this model has no layer or "
                f"kind by that name. Its layers are {sorted(groups)} and its "
                f"kinds are {sorted(kinds)}."
            )
        missing = sorted(
            n for n, g in groups.items() if n not in lr and g["kind"] not in lr
        )
        if missing:
            raise ValueError(
                f"learning_rate gives no rate to the layers {missing}. Name each "
                "layer, or its kind."
            )
        return {n: lr.get(n, lr.get(g["kind"])) for n, g in groups.items()}

    def _build_optimizer(self, model):
        """Build the optimizer from the model's own choice, the Trainer's, or Adam."""
        weights = model.weights
        rates = self._learning_rates(model)
        groups = {
            name: {
                "params": [weights[k] for k in group["keys"]],
                "lr": rates[name],
                "kind": group["kind"],
            }
            for name, group in model.weight_groups().items()
        }
        chosen = self.trainer.optimizer
        configure = getattr(model, "configure_optimizers", None)
        own = configure(groups) if configure is not None else None
        if own is not None and chosen is not None:
            raise ValueError(
                f"{type(model).__name__}.configure_optimizers and "
                "Trainer(optimizer=...) both choose an optimizer. Drop one of them."
            )
        if own is not None:
            optimizer = own
        elif chosen is None or isinstance(chosen, type):
            optimizer = self._from_class(chosen or self._default_optimizer(), groups)
        else:
            optimizer = chosen(groups)
        self._check_optimizer(optimizer, groups)
        return optimizer

    def _is_set(self, param: str, defaults: dict) -> bool:
        """Whether the user moved ``param`` off its constructor default."""
        if not hasattr(self.trainer, param):
            return False
        return getattr(self.trainer, param) != defaults.get(param)

    def _validate_config(self) -> None:
        """Raise or warn on Trainer settings this backend cannot honour."""
        defaults = self.trainer.get_param_defaults()
        backend = self.get_tag("backend")

        chosen = self.trainer.optimizer
        base = self._optimizer_base()
        is_class = isinstance(chosen, type)
        if chosen is not None and (
            not callable(chosen) or (is_class and not issubclass(chosen, base))
        ):
            raise ValueError(
                f"Trainer(optimizer={chosen!r}) cannot run on the {backend!r} "
                f"backend. Pass a subclass of {base.__module__}.{base.__qualname__}, "
                "or a function that builds the optimizer from the weight groups."
            )

        for param in self.rejects:
            if self._is_set(param, defaults):
                raise ValueError(
                    f"Trainer({param}=...) is not supported on the {backend!r} backend."
                )

        for param in self.warns:
            if self._is_set(param, defaults):
                warnings.warn(
                    f"Trainer({param}=...) is ignored on the {backend!r} backend.",
                    UserWarning,
                    stacklevel=5,
                )

    @abstractmethod
    def _default_optimizer(self):
        """The optimizer class built when nothing chooses one."""

    @abstractmethod
    def _optimizer_base(self) -> type:
        """The class every optimizer this backend can run subclasses."""

    @abstractmethod
    def _from_class(self, cls, groups):
        """Build ``cls`` over ``groups``, in the shape this loop steps."""

    @abstractmethod
    def _check_optimizer(self, optimizer, groups) -> None:
        """Raise unless ``optimizer`` is one this loop can step over ``groups``."""

    def _resolve_backend_kwargs(self) -> dict:
        """``backend_kwargs`` after checking it sets no reserved key."""
        extra = dict(getattr(self.trainer, "backend_kwargs", None) or {})
        reserved = set(self.reserved_backend_kwargs)
        clashes = sorted(reserved & set(extra))
        if clashes:
            raise ValueError(
                f"backend_kwargs may not set {clashes}: the Trainer derives "
                f"{'them' if len(clashes) > 1 else 'it'} from its own settings. "
                f"Reserved keys: {sorted(reserved)}."
            )
        return extra

    @staticmethod
    def _emit(callbacks: list, hook: str, state) -> None:
        """Call ``hook`` on every callback with ``state``."""
        for callback in callbacks:
            getattr(callback, hook)(state)

    @abstractmethod
    def fit(self, model, datamodule, state, callbacks: list) -> None:
        """Train ``model``, calling ``callbacks`` on the shared hooks.

        Parameters
        ----------
        model : BaseModel
            The model to train, mutated in place.
        datamodule : DataModule
            Already set up by the Trainer.
        state : LoopState
            Shared state; the loop fills ``epoch`` and ``metrics`` each epoch
            and honours ``stop``.
        callbacks : list of BaseCallback
            Fired on ``on_fit_start``, ``on_epoch_end`` and ``on_fit_end``.
        """

    @abstractmethod
    def evaluate(self, model, datamodule, split: str) -> dict:
        """Evaluate ``model`` on one split without touching its weights.

        Parameters
        ----------
        model : BaseModel
            Evaluated with its current weights.
        datamodule : DataModule
            Already set up by the Trainer, holding ``split``.
        split : {"val", "test"}

        Returns
        -------
        dict
            ``<split>_loss`` and ``<split>_acc`` as floats.
        """

    @classmethod
    def get_test_params(cls):
        """List constructor kwargs used to parametrize this class in the test suite."""
        return []
