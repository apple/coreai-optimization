# API Overview

## Vanilla K-means API

```python
import coreai_opt as opt
from coreai_opt.palettization import KMeansPalettizer, KMeansPalettizerConfig
import torch

model = MyModel().eval()
example_inputs = (torch.randn(1, 3, 224, 224),)

# define config
# here we use a config that applies 4-bit per-grouped-channel palettization to all supported layers.
# this can be done by using one of the several available "pre-defined" configs, accessible via the "presets" namespace.
config = KMeansPalettizerConfig.presets.w4()

# palettize weights in the model with the config
palettizer = KMeansPalettizer(model, config)
prepared_model = palettizer.prepare(example_inputs)

# ---------- validate --------------------
# use prepared_model to check accuracy on validation data.
# forward pass will include the effect of weight compression.
val_metric = validate(prepared_model, val_dataset)

# ----------- deployment ------------------
# same as with Quantizer:
# invoke the 'finalize' API to update the PyTorch model and make it compatible for conversion
# with either coreai or coremltools

finalized_model_for_coreai = palettizer.finalize(backend=opt.ExportBackend.CoreAI)
# OR
finalized_model_for_coreml = palettizer.finalize(backend=opt.ExportBackend.CoreML)
# OR, to run evaluations in PyTorch
finalized_model_for_torch = palettizer.finalize(backend=opt.ExportBackend.Torch)
```

See [Running PyTorch evaluations with compressed models](../introduction/torch_backend.md) for when to use the Torch backend, and [Checkpoints and workflows](../introduction/checkpoints.md) for how to reload a prepared model to finalize it for more than one backend.

## Sensitive K-means API

Sensitivity-based palettization uses calibration data to compute per-weight importance
scores (based on the [SqueezeLLM](https://arxiv.org/pdf/2306.07629) method).

```python
from coreai_opt.palettization import KMeansPalettizer, KMeansPalettizerConfig
import torch.nn.functional as F

model = MyModel().eval()
example_inputs = (torch.randn(1, 3, 224, 224),)

config = KMeansPalettizerConfig()  # defaults to 4 bit palettization for all weights
palettizer = KMeansPalettizer(model, config)
prepared_model = palettizer.prepare(example_inputs)

# compute the clusters/LUTs with weighted-kmeans
# weights of the prepared_model will get updated
with palettizer.calibration_mode(loss_fn=F.cross_entropy) as skm:
    for batch, target in calibration_dataloader:
        output = prepared_model(batch)
        skm.step(output, target)

# ---------- validate --------------------
# use prepared_model to check accuracy on validation data.
# forward pass will include the effect of weight compression.
val_metric = validate(prepared_model, val_dataset)

# ----------- deployment ------------------
# same as before
```

To save the importance-scores (aka sensitivities) for the weights to reuse later, specify a `sensitivity_path` argument in the `calibration_mode` context:

```python
# provide path to save weight sensitivities
with palettizer.calibration_mode(
    loss_fn=F.cross_entropy, sensitivity_path="sensitivities.pt"
) as skm:
    for batch, target in calibration_dataloader:
        output = prepared_model(batch)
        skm.step(output, target)
```

Precomputed sensitivities can be loaded during preparation in a future new run to avoid needing to recalibrate:

```python
prepared_model = palettizer.prepare(example_inputs, sensitivity_path="sensitivities.pt")

# ---------- validate --------------------
val_metric = validate(prepared_model, val_dataset)

# ----------- deployment ------------------
# same as before
```

Note that `Sensitive K-means` shares the same `KMeansPalettizer` and `KMeansPalettizerConfig` as `Vanilla K-means`. `Sensitive K-means` is achieved simply by passing representative data samples through the model while inside the `calibration_mode` context.

For more details on how to use {class}`~coreai_opt.palettization.config.KMeansPalettizerConfig`, {class}`~coreai_opt.palettization.config.ModuleKMeansPalettizerConfig` to apply different settings to different weights in the model, see [Palettization Config](config.md).

## Loading a Prepared Model

Preparing a model runs k-means clustering to compute each layer's codebook, which can be expensive for large models. If you have already prepared a model and saved its `state_dict`, reload it into a fresh palettizer with `prepare(..., state_dict=...)` to skip clustering:

```python
# ---- first run: prepare and save ----
palettizer = KMeansPalettizer(model, config)
prepared_model = palettizer.prepare(example_inputs)
torch.save(prepared_model.state_dict(), "palettized_state.pt")

# ---- later run: reload without re-clustering ----
state_dict = torch.load("palettized_state.pt", weights_only=True)
palettizer = KMeansPalettizer(MyModel().eval(), config)  # same config as the saved run
prepared_model = palettizer.prepare(example_inputs, state_dict=state_dict)
```

The `config` and model architecture must match the run that produced the state dict; a mismatch raises an error rather than loading a wrong codebook. Sensitivities are not part of the state dict — reload them separately via `prepare(..., sensitivity_path=...)` if a later re-clustering step needs them.

## Training a Palettized model

A `KMeansPalettizer` palettized model can still be fine-tuned in a training pipeline. As palettization is a hard assignment lookup, gradients cannot be propagated for palettized weights, meaning any parameter which is palettized will not update during `optimizer.step()` (the palettization codebook and index assignments will also be fixed).

Any parameters not being palettized can still update and learn so that one can fine-tune any non-palettized portion of the model while being palettization-aware, i.e. adapting to other parameters which are palettized.

Run the training loop inside `palettizer.training_mode()`, which places the model in train mode and restores its original train/eval state on exit:

```python
from coreai_opt.palettization import KMeansPalettizer, KMeansPalettizerConfig, ModuleKMeansPalettizerConfig, PalettizationSpec

kmeans_palettizer_config = KMeansPalettizerConfig(...)

palettizer = KMeansPalettizer(model, kmeans_palettizer_config)
prepared_model = palettizer.prepare(example_inputs)

with palettizer.training_mode():
    for ...
        # Perform whatever training forward pass / loss calculation / optimizer gradient application is desired
        ...
```

### Using PATSchedule

Users may also choose to enable palettization of parameters at a future point during training instead of right from the start. Weights which are marked for palettization, but have not yet had their palettizers enabled, will still be able to update during training. When a weight's palettizer is switched from disabled to enabled, its codebook and index assignments are recomputed using the most current weight values. `PATSchedule` applies to any training strategy, including [DKM](#differentiable-k-means-dkm-api).

Since palettizer enabling can be configured on a module by module basis, this gives users more flexibility on training to be palettization-aware by allowing weights to update in response to palettization noise from other palettized weights before themselves being palettized.

For example, users could choose to apply the following workflow:

1. Begin training with all parameters marked to be palettized but with all palettizers disabled
2. Fine-tune the model with no palettization noise for a few epochs
3. Enable a subset of palettizers while keeping the rest of the palettizers disabled
4. Fine-tune the model with palettization noise from the subset of enabled palettizers (with the default strategy, any weights with enabled palettizers will not update further, but any weights with palettizers not yet enabled will continue training)
5. Enable the rest of palettizers in the model and evaluate the final accuracy

Steps 3 and 4 can be repeated as many times as desired with more and more palettizers being enabled.

To achieve this, add a `PATSchedule` to the relevant module configs and call `palettizer.step()` inside the training loop to advance the schedule:

```python
from coreai_opt.palettization import KMeansPalettizer, KMeansPalettizerConfig, ModuleKMeansPalettizerConfig, PalettizationSpec
from coreai_opt.palettization.config import PATSchedule

# Create a KMeansPalettizer config with 2 modules being palettized using different PATSchedules
kmeans_palettizer_config = KMeansPalettizerConfig(
    global_config = ...,
    module_name_configs = {
        "module1": ModuleKMeansPalettizerConfig(
            ...,
            pat_schedule=PATSchedule(
                enable_fake_palettize=2
            )
        ),
        "module2": ModuleKMeansPalettizerConfig(
            ...,
            pat_schedule=PATSchedule(
                enable_fake_palettize=4
            )
        )
    }
)

palettizer = KMeansPalettizer(model, kmeans_palettizer_config)
prepared_model = palettizer.prepare(example_inputs)

# Track the palettizer's step count so palettizer state is managed
# in accordance with each module's PATSchedule.
with palettizer.training_mode():
    for ...
        # Perform whatever training forward pass / loss calculation / optimizer gradient application is desired
        ...

        # Call palettizer.step() to increase palettizer's step count by 1
        palettizer.step()
```

Each time `palettizer.step()` is called, the palettizer checks each module's `PATSchedule` to see whether any palettizer should be enabled. With the above config settings of `enable_fake_palettize` = 2 and 4 for `module1` and `module2` respectively, this results in both palettizers being disabled to start, `module1`'s palettizer enabled after `palettizer.step()` has been called twice, and `module2`'s palettizer enabled after `palettizer.step()` has been called 4 times in total.

Note that `palettizer.step()` can be called whenever the user desires, whether it be per-batch, per-epoch, or on some other cadence.

## Differentiable K-Means (DKM) API

DKM palettization allows the palettization codebook and cluster assignments to be learned through training, removing the inability for already palettized weights to update their codebook and index assignments. This is achieved through calculation of attention scores between all weights and all centroids, along with utilizing a soft-assignment instead of hard-assignment during training forward, allowing gradients to propagate through palettizers to the original weight parameters.

For more details on DKM, refer to [DKM (Cho et al., 2022)](https://arxiv.org/abs/2108.12659).

Enabling DKM simply requires setting `training_strategy_spec` of `PalettizationSpec` to the `DKMTrainingSpec` class. The same `KMeansPalettizer` class is used for palettization. For example, the below code shows enabling DKM for all weights in the model:

```python
from coreai_opt.palettization import (
    KMeansPalettizer,
    KMeansPalettizerConfig,
    ModuleKMeansPalettizerConfig,
    PalettizationSpec,
)
from coreai_opt.palettization.kmeans.dkm import DKMTrainingSpec

kmeans_palettizer_config = KMeansPalettizerConfig(
    global_config=ModuleKMeansPalettizerConfig(
        op_state_spec={
            "weight": PalettizationSpec(
                ..., training_strategy_spec=DKMTrainingSpec(...)
            )
        }
    )
)

palettizer = KMeansPalettizer(model, kmeans_palettizer_config)
prepared_model = palettizer.prepare(example_inputs)

with palettizer.training_mode():
    for i in range(...):
        # Perform whatever training forward pass / loss calculation / optimizer gradient application is desired
        ...

finalized_model = palettizer.finalize(...)
```

DKM works with `PATSchedule` as well. A schedule decides when a module's palettizer becomes active, while the training strategy decides what that palettizer's forward pass does once it is. For example, you can leave DKM modules unpalettized for the first few hundred steps and then turn on soft-assignment training. To do this, set `pat_schedule` on the module config and call `palettizer.step()` in the training loop as described in [Using PATSchedule](#using-patschedule). Unlike with the default strategy, a DKM weight keeps updating after its palettizer is enabled, because gradients flow through the soft assignment.

As `training_strategy_spec` is part of `PalettizationSpec`, which in turn can be configured on a per-op or module basis in `KMeansPalettizerConfig`, users may choose to enable DKM for a subset of palettized weights in the model while leaving another portion of palettized weights using non-DKM `Vanilla K-means`.

### Tuning `tau`

`tau` (the softmax temperature on `DKMTrainingSpec`) controls how "soft" or "hard" weight-to-centroid assignments are during DKM training. Its sweet spot depends on the model, weight scale, and palettization config (such as bit-width and scalar vs. vector clustering), and the default (`1e-4`) is often too large for LLMs — especially with scalar palettization.

```{figure} images/dkm_tau_assignment.svg
:alt: Illustration of how small, medium, and large tau distribute softmax assignment weightage across four centroids for a weight near c2
:align: center
:width: 100%
:class: imgnoborder

How `tau` controls the soft assignment weightage across centroids and the resulting soft-assigned weight `w̃`.
```

The core tradeoff is **learnability vs. fidelity to hard palettization**: a larger `tau` gives weights stronger, smoother gradients so they can adjust during training, but pulls the soft-assigned weights further away from the one-hot, hard-assigned weights used at evaluation and deployment. Conversely, a smaller `tau` stays close to hard palettization, but leaves most weights with little gradient signal to move.

- **If `tau` is too large:** Training blends weights across multiple centroids, so the model being trained looks very different from the hard-assigned model used at evaluation and deployment. Training can also pull the centroids away from a good hard-assignment codebook, causing evaluation loss and accuracy to degrade even while the training loss looks healthy.
- **If `tau` is too small:** DKM behaves almost like hard-assigned palettization. Training and evaluation losses match closely, but gradients vanish for almost all weights, so the model barely improves over training.

```{figure} images/dkm_tau_regimes.svg
:alt: Conceptual comparison of DKM soft training-mode vs. hard evaluation loss and task accuracy when tau is too small, just right, or too large
:align: center
:width: 100%
:class: imgnoborder

Typical DKM training dynamics across the three `tau` regimes.
```

**How to choose `tau`:** Aim for the **largest `tau` where the soft training loss and hard evaluation loss stay roughly aligned** as training progresses.

In practice, log periodic hard-mode evaluations (outside `palettizer.training_mode()`, or with the model in `eval()` mode) alongside your soft training loss (e.g., KL divergence in knowledge distillation):

1. Start with `1e-4` (or `1e-5` for LLMs).
2. If the soft training loss is noticeably lower than the hard evaluation loss — or if the hard loss rises while the soft loss drops — `tau` is too large. Reduce it (e.g., by 3x–10x) until the two losses track each other in magnitude.
3. Once the two losses track each other, prefer the largest `tau` in that range. If accuracy barely improves over training, `tau` may be too small — try increasing it while keeping the losses aligned.
