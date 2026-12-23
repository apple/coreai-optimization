# coreai_opt.quantization.spec.MSEQParamsCalculator

### *class* coreai_opt.quantization.spec.MSEQParamsCalculator(qformulation, \*\*kwargs)

Bases: [`StatefulQParamsCalculatorBase`](coreai_opt.quantization.spec.StatefulQParamsCalculatorBase.md#coreai_opt.quantization.spec.StatefulQParamsCalculatorBase)

Computes the scale and offset minimizing the squared quantization error of each
quantization block, instead of deriving them from the block’s min and max.

The grid fitted is the one the spec’s `qscheme` and `qformulation` produce at
quantization time (see `QuantizationSpec.qformulation`):

- asymmetric + MINVAL: free `scale` and `minval`.
- asymmetric + ZP: free `scale`, integer `zero_point`.
- symmetric: `scale` only; the offset follows from the formulation.

Like `StaticQParamsCalculator`, qparams come from the current tensor only, so this
is intended for weights. Requires an integer dtype, `scale_dtype=None` and
`float_range=[None, None]`.

Per block, the min/max grid is refined by 20 rounds of alternating least
squares (assign each weight to its nearest level, refit the grid in closed form).

The fit is skipped and the previous qparams are returned when the tensor’s fingerprint
matches that of the last fit.

This does not always outperform `StaticQParamsCalculator`; treat it as another option
to try when tuning a config.

* **Parameters:**
  **qformulation** ([*QuantizationFormulation*](coreai_opt.quantization.spec.QuantizationFormulation.md#coreai_opt.quantization.spec.QuantizationFormulation)) – Formulation of the spec this calculator serves (selects the fitted grid).

#### \_\_init_\_(qformulation, \*\*kwargs)

* **Parameters:**
  **qformulation** ([*QuantizationFormulation*](coreai_opt.quantization.spec.QuantizationFormulation.md#coreai_opt.quantization.spec.QuantizationFormulation))

### Methods

| [`compute_qparams`](#coreai_opt.quantization.spec.MSEQParamsCalculator.compute_qparams)(tensor, min_val, max_val)   | Fit the grid to `tensor` block by block; `min_val`/`max_val` are unused.   |
|---------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------|
| `extra_repr`()                                                                                                      | Return the extra representation of the module.                             |
| `forward`(tensor)                                                                                                   | Compute qparams from `tensor`; cache to buffers; return.                   |
| `get_class`(key)                                                                                                    |                                                                            |
| `get_qparams`()                                                                                                     | Return the computed scale, zero point and minval.                          |
| `list_registry_keys`()                                                                                              |                                                                            |
| `list_registry_values`()                                                                                            |                                                                            |
| `register`(key)                                                                                                     | Register a virtual subclass of an ABC.                                     |
| `resolve`(data)                                                                                                     | Resolve a string key or class type against this registry.                  |
| `set_export_mode`([enabled])                                                                                        |                                                                            |

#### compute_qparams(tensor, min_val, max_val)

Fit the grid to `tensor` block by block; `min_val`/`max_val` are unused.

* **Parameters:**
  * **tensor** (*Tensor*)
  * **min_val** (*Tensor*)
  * **max_val** (*Tensor*)
* **Return type:**
  tuple[*Tensor*, *Tensor* | None, *Tensor* | None]
