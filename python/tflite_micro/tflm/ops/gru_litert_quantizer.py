# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Lets the LiteRT quantizer quantize "tflm.gru" operations to int8.

The LiteRT quantizer (the litert-quantizer package) quantizes a float32 TFLite
model in two steps. Calibration runs the model on sample data, to find the
smallest and largest value of every tensor. Quantization then chooses the scales
and zero points, and rewrites the tensors. Neither step works for "tflm.gru"
without help, and this module adds what is missing:
  - Calibration has to run the "tflm.gru" kernel, but the quantizer creates its
    own LiteRT interpreters and has no way to give them a custom kernel.
    interpreter_with_tflm_gru() makes it use interpreters that have the kernel.
  - Quantization has to know the int8 format of the "tflm.gru" kernels, which
    differs from what the quantizer does by default: the initial state must
    have the scale of the output, and the biases are int32 with scales that
    depend on those of other tensors. _materialize_tflm_gru() is the function
    that says so. Importing this module registers it.

A recipe for such models needs a rule for the operation "CUSTOM_OP" with
"skip_checks" set in its "op_config". Without that, the quantizer refuses it:
int8 activations are not in its list of what custom operations support. For
example:
  with gru_litert_quantizer.interpreter_with_tflm_gru():
    ... calibrate and quantize as for any other model ...

Upgrading litert-quantizer: this was written for version 0.13.0, the one in
gru_notebook_requirements.in. It uses these parts of the package, which the
package's documentation does not mention and which could change without notice:
  - default_policy.QUANTIZABLE_CUSTOM_OPS, the list of the custom operations
    that the quantizer does not skip.
  - tfl_interpreter_utils creating every interpreter as tfl.Interpreter(...).
  - algorithm_manager.register_quantized_op(), which registers the functions for
    an operation. It is clearly meant for adding operations, so it is probably
    the least likely of these to change.
  - The functions that _register_tflm_gru() registers and that
    _materialize_tflm_gru() calls, and the arguments and result of the latter.
gru-notebook.py uses one more, in the calibration for this package:
  - qsv_utils.min_max_update(), which keeps the smallest and largest value over
    all samples.
After an upgrade, check that Section 27 of gru-notebook.py still works and that
its models are int8, because an operation that the quantizer skips stays
float32 without an error. Check also whether the package has gained a way to
give its interpreters a kernel, which would replace interpreter_with_tflm_gru().
"""

import contextlib
import dataclasses
import functools

from ai_edge_litert.interpreter import InterpreterWithCustomOps
from litert_quantizer import algorithm_manager, default_policy, qtyping
from litert_quantizer.algorithms.uniform_quantize import (
  naive_min_max_quantize,
  uniform_quantize_tensor,
)
from litert_quantizer.algorithms.utils import common_utils
from litert_quantizer.utils import (
  tfl_flatbuffer_utils,
  tfl_interpreter_utils,
)
from tflite_micro.python.tflite_micro.tflm.ops.gru import TFLM_OPS_REGISTERER

# The operation's name in a TFLite model.
_TFLM_GRU = "tflm.gru"

# The operation's inputs, in order, then its only output.
_NUM_INPUTS = 6
_NUM_OUTPUTS = 1


def _materialize_tflm_gru(
  op_info,
  graph_info,
  tensor_name_to_qsv,
  tensor_quant_params_cache,
):
  """Chooses the int8 or int32 format of each tensor of a "tflm.gru" operation.

  The quantizer calls this once for every custom operation it quantizes. It
  returns what to do with each tensor, and the quantizer then rewrites the
  model. Stacked layers need nothing special: the tensor between two operations
  gets the same format as the output of one and the input of the other, because
  both are chosen from the range of that tensor.

  The format is the one that the kernels require, described at the top of
  tensorflow/lite/micro/kernels/gru.cc:
    - input, initial state and output: int8 with a scale and zero point.
    - kernel and recurrent kernel: int8 with a scale.
    - biases: int32, with the scale of the product they are added to.
  The scales come from the quantizer's own functions, the same that it uses for
  its built-in operations. Only which tensor gets which scale is decided here.

  The initial state has to get the output's scale and zero point, because the
  kernels copy the hidden state between them without rescaling. Its own values
  cannot be used for it: they are all zeros in these models. The quantizer has
  the range of the output only, and not of the hidden states inside the
  operation. For a layer that returns sequences these are the same. For one that
  returns the last hidden state, the output's range does not include the earlier
  ones, and those outside it are limited to its ends.

  Args:
    op_info: the operation and its "op_config" from the recipe.
    graph_info: the model's tensors and their data.
    tensor_name_to_qsv: the smallest and largest value of each tensor, by name,
      from the calibration.
    tensor_quant_params_cache: not used. The quantizer passes it to every such
      function.

  Returns:
    A list with one qtyping.TensorTransformationParams for each tensor.

  Raises:
    ValueError: the operation does not have the tensors of a "tflm.gru".
  """
  del tensor_quant_params_cache
  op = op_info.op
  if len(op.inputs) != _NUM_INPUTS or len(op.outputs) != _NUM_OUTPUTS:
    raise ValueError(
      f"Expected a {_TFLM_GRU} operation with {_NUM_INPUTS} inputs and "
      f"{_NUM_OUTPUTS} output, got {len(op.inputs)} and {len(op.outputs)}"
    )
  tensors = [graph_info.subgraph_tensors[i] for i in [*op.inputs, *op.outputs]]
  names = [tfl_flatbuffer_utils.get_tensor_name(tensor) for tensor in tensors]
  # The data of the constant tensors, and None for the others.
  data = [
    tfl_flatbuffer_utils.get_tensor_data(tensor, graph_info.buffers)
    for tensor in tensors
  ]
  input_name, output_name = names[0], names[_NUM_INPUTS]
  _, initial_state, kernel, recurrent_kernel, input_bias, recurrent_bias, _ = (
    data
  )

  def activation_params(name):
    return naive_min_max_quantize.get_tensor_quant_params(
      op_info,
      op_info.op_quant_config.activation_tensor_config,
      tensor_qsv=tensor_name_to_qsv[name],
    )

  def weight_params(weights):
    return naive_min_max_quantize.get_tensor_quant_params(
      op_info,
      op_info.op_quant_config.weight_tensor_config,
      tensor_content=weights,
    )

  input_params = activation_params(input_name)
  output_params = activation_params(output_name)
  initial_state_params = dataclasses.replace(
    output_params,
    quantized_data=uniform_quantize_tensor.uniform_quantize(
      initial_state, output_params
    ),
  )
  kernel_params = weight_params(kernel)
  recurrent_kernel_params = weight_params(recurrent_kernel)
  # The hidden state is what the recurrent kernel is multiplied by.
  params = [
    input_params,
    initial_state_params,
    kernel_params,
    recurrent_kernel_params,
    uniform_quantize_tensor.symmetric_quantize_bias_tensor(
      input_bias, input_params, kernel_params
    ),
    uniform_quantize_tensor.symmetric_quantize_bias_tensor(
      recurrent_bias, output_params, recurrent_kernel_params
    ),
    output_params,
  ]
  return [
    common_utils.get_tensor_transformation_params(
      names[i],
      op_info,
      is_inbounding_tensor=i < _NUM_INPUTS,
      quant_params=params[i],
      is_constant=data[i] is not None,
    )
    for i in range(_NUM_INPUTS + _NUM_OUTPUTS)
  ]


def _register_tflm_gru():
  """Makes the quantizer use _materialize_tflm_gru() for "tflm.gru".

  The quantizer has two separate settings for this, neither of them enough
  alone. One is the list of the custom operations that it does not skip, by
  name. There is no function for adding to it. The other is the function for
  each kind of operation and algorithm, where all custom operations are one
  kind, CUSTOM_OP. Registering ours therefore replaces the one for "moe", the
  only custom operation that the quantizer supports itself, so a program that
  imports this module cannot quantize "moe" operations with this algorithm.

  The functions for the calibration are the ones that the quantizer uses for its
  built-in operations: they only record the values of an operation's tensors.
  """
  if _TFLM_GRU not in default_policy.QUANTIZABLE_CUSTOM_OPS:
    default_policy.QUANTIZABLE_CUSTOM_OPS.append(_TFLM_GRU)
  algorithm_manager.register_quantized_op(
    algorithm_manager.AlgorithmName.MIN_MAX_UNIFORM_QUANT,
    qtyping.TFLOperationName.CUSTOM_OP,
    naive_min_max_quantize.init_qsvs,
    calibration_func=naive_min_max_quantize.min_max_calibrate,
    materialize_func=_materialize_tflm_gru,
  )


_register_tflm_gru()


@contextlib.contextmanager
def interpreter_with_tflm_gru():
  """Makes the LiteRT quantizer's interpreters able to run "tflm.gru".

  To be used in a with statement around both the calibration and the
  quantization. The calibration runs the model. The quantization does not, but
  it also creates an interpreter for it, to list its tensors, which fails if an
  operation has no kernel.

  How: the quantizer creates its interpreters with the Interpreter class of the
  ai_edge_litert.interpreter module. That name is replaced with
  InterpreterWithCustomOps, which is a subclass of it, with the kernel plugin
  library that gru.py loads. The original is put back at the end, also after an
  error, so that code outside the with statement is not affected. Within it,
  other code that looks up the class in that module gets the replacement too,
  which only means that its interpreters can also run "tflm.gru".
  """
  interpreter_module = tfl_interpreter_utils.tfl
  original = interpreter_module.Interpreter
  interpreter_module.Interpreter = functools.partial(
    InterpreterWithCustomOps, custom_op_registerers=[TFLM_OPS_REGISTERER]
  )
  try:
    yield
  finally:
    interpreter_module.Interpreter = original
