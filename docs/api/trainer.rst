=======
Trainer
=======

.. currentmodule:: pyqit.core

:class:`Trainer` orchestrates a run but trains nothing itself. It seeds the RNG,
calls ``setup()`` on the datamodule, prints the model table, optionally runs the
barren-plateau pre-flight, assembles the callback list, then hands off to a
training loop chosen by the active backend.

.. code-block:: python

   import pyqit

   trainer = pyqit.Trainer(max_epochs=30, learning_rate=0.05)
   history = trainer.fit(model, dm)

   print(history.best_epoch, history.best_score)
   trainer.validate(model, dm)             # {"val_loss": ..., "val_acc": ...}
   trainer.test(model, dm)                 # {"test_loss": ..., "test_acc": ...}
   preds = trainer.predict(model, dm)      # runs on the test split

:meth:`Trainer.fit` returns a :class:`TrainingHistory` holding ``train_loss``,
``val_loss``, ``train_acc``, ``val_acc`` and ``epoch_times``, one entry per
epoch.

``learning_rate`` is one float for every weight, or a mapping.
``model.weight_groups()`` lists a model's layers, one per circuit or dense
layer, each of kind ``"quantum"`` or ``"classical"``. In a pipeline a layer
takes its stage's name. A mapping can name layers, kinds, or both. A layer's
own name wins over its kind. A hybrid can therefore move its circuit angles
slower than its dense layers, or give one stage a rate of its own.

.. code-block:: python

   trainer = pyqit.Trainer(learning_rate={"quantum": 0.01, "classical": 0.1})
   trainer = pyqit.Trainer(learning_rate={"classical": 0.1, "encoder": 0.01})

Training uses Adam by default. To choose another optimizer, pass a class from
the active backend's library, or a function that builds the optimizer from
the layers. The function receives each layer as
``{"params": [...], "lr": ..., "kind": ...}``. On torch it returns one
optimizer. On pennylane it returns one ``qml`` optimizer per layer, because
``qml`` optimizers take no parameters. A model can set its own default by
overriding ``configure_optimizers`` with the same function. An optimizer
passed to the Trainer replaces that default.

.. code-block:: python

   import pennylane as qml
   import torch

   trainer = pyqit.Trainer(optimizer=torch.optim.SGD)
   trainer = pyqit.Trainer(
       optimizer=lambda groups: torch.optim.AdamW(groups.values(), weight_decay=1e-4)
   )
   trainer = pyqit.Trainer(
       optimizer=lambda groups: {
           name: qml.MomentumOptimizer(g["lr"], momentum=0.8)
           for name, g in groups.items()
       }
   )

A Trainer that names an optimizer runs on one backend only. The default runs
on both.

Seeding happens too late for weights
====================================

``Trainer(seed=...)`` covers training and the diagnostics, not weight
initialisation. Models draw their weights in ``__init__``, so seed before you
build one:

.. code-block:: python

   pyqit.set_seed(42)                      # first
   model = VQCClassifier(n_qubits=4)       # then

The same ordering applies to :func:`~pyqit.set_backend`, which each object reads
once in its own ``__init__``.

Settings a backend cannot honour
================================

Each loop declares what it cannot do, and :class:`Trainer` validates that when
the loop is built, before any data is split. The PennyLane loop rejects
``backend_kwargs``, because it has no Lightning trainer to forward them to, and
warns on ``logger``, because metrics still come back in the history. A rejected
setting raises. A warned one trains correctly.

Both checks measure against the signature defaults, so a Trainer built with
defaults never complains.

Passing Lightning settings
==========================

On the torch backend, ``backend_kwargs`` goes straight to
``lightning.pytorch.Trainer``:

.. code-block:: python

   pyqit.Trainer(
       max_epochs=50,
       backend_kwargs={"accelerator": "gpu", "devices": 1, "gradient_clip_val": 0.5},
   )

Lightning's constructor is not mirrored onto :class:`Trainer`. It carries roughly
forty parameters, most of which a PennyLane optimizer loop cannot honour, and it
holds none of ``learning_rate``, ``optimizer``, ``loss_fn`` or ``batch_size``
anyway. The accelerator defaults to ``"cpu"``, so a GPU runs only when you ask
for one.

Related
=======

:class:`Trainer` trains a :doc:`model <models>` against a :doc:`datamodule`.
:doc:`losses` covers ``loss_fn``, :doc:`callbacks` covers ``callbacks``, and
:doc:`config` covers the backend and seeding that must be set before you build
anything. ``check_bp`` runs the check described in :doc:`diagnostics`. The
:doc:`VQC tutorial </tutorials/vqc>` is a full run.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Trainer
   TrainingHistory
