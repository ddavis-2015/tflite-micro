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
"""Builds int8 quantized "tflm.gru" models, for testing and for the notebook.

Most of this file builds the models that gru_quant_test.py runs. Each model is a
TFLite flatbuffer with a single operation, "tflm.gru", in the int8 format that
the TFLM kernel (tensorflow/lite/micro/kernels/gru.cc) and the LiteRT plugin
kernel (python/tflite_micro/tflm/lite/kernels/gru.cc) support. There are two
sets:
  - build_quantized_models(): valid models, one for every combination of the
    GRU settings, with inputs to run them on and the outputs to expect.
  - build_unsupported_models(): copies of one valid model, each with one
    change to a type, scale or zero point that the kernels must refuse.

Why the models are not quantized by the TFLite converter: to choose the
scales, the converter's int8 quantization first runs the float32 model on
sample data. It does that with its own interpreter, which has no "tflm.gru"
kernel, so it fails with "unresolved custom ops". Instead, each model is built
in three steps:
  1. A Keras model with one fused CustomGRU layer (gru.py) is converted to a
     float32 TFLite model with tf.lite.TFLiteConverter.
  2. keras.layers.GRU, with the same weights, runs on the sample inputs. The
     smallest and largest hidden state it computes give the range that the
     int8 hidden states must cover. It is also the independent reference for
     the outputs to expect, as none of its code is shared with CustomGRU or
     with the kernels.
  3. quantize_gru_model() edits the float32 TFLite model with TFLM's model
     editor (tensorflow/lite/micro/tools/model_editor.py), giving every tensor
     its int8 or int32 type, scale, zero point and data.

Everything random comes from fixed seeds, so every run builds the same models.

Steps 2 and 3 are separate functions, gru_layer_states() and
quantize_gru_model(), which also work for models with several GRU layers.
gru-notebook.py, next to this file, uses them to quantize its own trained
models, as well as building the test models.
"""

import contextlib
import dataclasses
import io

import keras
import numpy as np
import tensorflow as tf
from tflite_micro.python.tflite_micro.tflm.ops.gru import CustomGRU
from tflite_micro.tensorflow.lite.micro.python import (
  schema_py_generated as tflite,
)
from tflite_micro.tensorflow.lite.micro.tools import model_editor

# Seeds of the sample inputs and of the initial weights.
_INPUT_SEED = 0
_WEIGHT_SEED = 1

# Shape of the models' input: (batch, timesteps, features). The four sizes,
# with _NUM_UNITS, are all different, so mixing up two dimensions cannot go
# unnoticed. With 20 steps, an error that builds up from step to step shows.
_INPUT_SHAPE = (2, 20, 8)
_NUM_UNITS = 16

# The activations that the "tflm.gru" kernels support, used for both the
# activation and the recurrent activation.
_ACTIVATIONS = ("linear", "relu", "sigmoid", "tanh")

# Factor for the kernel and recurrent kernel of models that use linear or
# relu. Those activations do not limit the hidden state, which with full-size
# weights can grow at every step, until the int8 scale that covers it is too
# coarse for a useful comparison.
_UNLIMITED_ACTIVATION_WEIGHT_FACTOR = 0.35

# The biases are drawn uniformly from [-_MAX_BIAS, _MAX_BIAS]. The Keras
# default, all zeros, would hide errors in how the kernels use them.
_MAX_BIAS = 0.3

# The tensors of a "tflm.gru" operation: its six inputs, then its two outputs.
_GRU_TENSOR_NAMES = (
  "input",
  "initial state",
  "kernel",
  "recurrent kernel",
  "input bias",
  "recurrent bias",
  "output",
  "final state",
)


@dataclasses.dataclass(frozen=True)
class QuantizedModel:
  """A valid int8 model, with inputs and the outputs to expect for them.

  Attributes:
    activation, recurrent_activation, reset_after, return_sequences: the GRU
      settings, as for keras.layers.GRU.
    tflite_model: the TFLite flatbuffer, as bytes. Its input and output are
      int8.
    inputs: float32 sample inputs, shape _INPUT_SHAPE, to be quantized with
      the scale and zero point of the model's input.
    expected_outputs: the float32 outputs of keras.layers.GRU for inputs, with
      the same settings and the weights before quantization.
  """

  activation: str
  recurrent_activation: str
  reset_after: bool
  return_sequences: bool
  tflite_model: bytes
  inputs: np.ndarray
  expected_outputs: np.ndarray


@dataclasses.dataclass(frozen=True)
class UnsupportedModel:
  """An int8 model that the kernels must refuse.

  Attributes:
    tensor_name: the changed tensor, one of _GRU_TENSOR_NAMES.
    change: what was changed, for printing.
    tflite_model: the TFLite flatbuffer, as bytes.
  """

  tensor_name: str
  change: str
  tflite_model: bytes


def build_quantized_models():
  """Builds one valid int8 model for every combination of GRU settings.

  The combinations are all pairs of _ACTIVATIONS, with reset_after and
  return_sequences each True and False: 64 models. All run on the same inputs.

  Returns:
    A list of QuantizedModel.
  """
  return [
    _build_quantized_model(
      activation, recurrent_activation, reset_after, return_sequences
    )
    for reset_after in (True, False)
    for return_sequences in (True, False)
    for activation in _ACTIVATIONS
    for recurrent_activation in _ACTIVATIONS
  ]


def build_unsupported_models():
  """Builds the int8 models that the kernels must refuse.

  Each is a copy of one valid model (the keras.layers.GRU default settings,
  with return_sequences=True) with a single change. The kernels rely on the
  rules that these changes break, so a kernel that accepted one of the models
  would compute wrong results without any error:
    - "scale x 1.01" and "zero point - 1": the initial state, output and final
      state must have the same scale and zero point, because the kernels copy
      hidden states between them. The scale of a bias must be the product of
      the scales of the two tensors it is added to the product of. 1% is far
      more than the rounding errors the kernels must tolerate.
    - "zero point 1": the kernels ignore the zero points of the weights and
      biases, so they must be 0.
    - "per-channel": the kernels use one scale for each tensor.
    - "no quantization": an int8 or int32 tensor without scale.
    - "int16": a type that is not supported for that tensor. Constant data is
      converted too, so that its size still fits the tensor's shape. LiteRT
      would otherwise refuse the model itself, before asking the kernel.
    - "scale x 1e4": an input scale so large that the input projection does
      not fit the kernels' fixed-point formats. The input bias scale is
      changed to match, so that this is the only thing wrong.

  Returns:
    A list of UnsupportedModel.
  """
  valid_model = _build_quantized_model(
    "tanh", "sigmoid", reset_after=True, return_sequences=True
  ).tflite_model

  def multiply_scale(tensor, factor):
    tensor.quantization.scales = [factor * tensor.quantization.scales[0]]

  def decrease_zero_point(tensor):
    tensor.quantization.zero_points = [tensor.quantization.zero_points[0] - 1]

  def set_zero_point_1(tensor):
    tensor.quantization.zero_points = [1]

  def make_per_channel(tensor):
    # The same scale for every channel, so only the format is unsupported.
    num_channels = tensor.shape[-1]
    tensor.quantization = model_editor.Quantization(
      scales=tensor.quantization.scales * num_channels,
      zero_points=tensor.quantization.zero_points * num_channels,
      axis=len(tensor.shape) - 1,
    )

  def remove_quantization(tensor):
    # Empty lists, because the editor keeps the scales that a tensor was read
    # with when its quantization is None.
    tensor.quantization = model_editor.Quantization(scales=[], zero_points=[])

  def make_int16(tensor):
    # Only constant tensors have data. The buffer of the others is empty.
    values = tensor.array if tensor.buffer else None
    tensor.dtype = tflite.TensorType.INT16
    if values is not None:
      tensor.array = values.astype(np.int16)

  # (description, function that changes a tensor, the tensors to change)
  changes = (
    (
      "scale x 1.01",
      lambda tensor: multiply_scale(tensor, 1.01),
      (
        "initial state",
        "input bias",
        "recurrent bias",
        "output",
        "final state",
      ),
    ),
    (
      "zero point - 1",
      decrease_zero_point,
      ("initial state", "output", "final state"),
    ),
    (
      "zero point 1",
      set_zero_point_1,
      ("kernel", "recurrent kernel", "input bias", "recurrent bias"),
    ),
    ("per-channel", make_per_channel, _GRU_TENSOR_NAMES),
    ("no quantization", remove_quantization, _GRU_TENSOR_NAMES),
    ("int16", make_int16, _GRU_TENSOR_NAMES),
  )

  models = []
  for change, change_tensor, tensor_names in changes:
    for tensor_name in tensor_names:
      model = model_editor.read(valid_model)
      change_tensor(_gru_tensors(model)[0][tensor_name])
      models.append(UnsupportedModel(tensor_name, change, bytes(model.build())))

  model = model_editor.read(valid_model)
  tensors = _gru_tensors(model)[0]
  multiply_scale(tensors["input"], 1e4)
  multiply_scale(tensors["input bias"], 1e4)
  models.append(UnsupportedModel("input", "scale x 1e4", bytes(model.build())))
  return models


def gru_layer_states(model, inputs):
  """Computes every hidden state of a model's GRU layers.

  Runs each layer as a keras.layers.GRU with the same settings and weights that
  returns every hidden state, even if the layer itself returns only the last,
  because the int8 scale of the hidden states must cover them all.

  Args:
    model: a keras.Model of GRU layers (CustomGRU or keras.layers.GRU), each
      with the output of the layer before it as its input. The hidden states
      start from zero, so stateful layers are not supported.
    inputs: float32 inputs, shape (batch, timesteps, features). The batch size
      does not have to be the model's.

  Returns:
    A list with one float32 array for each GRU layer, in order, of shape (batch,
    timesteps, units).
  """
  layer_states = []
  for layer in model.layers:
    if isinstance(layer, keras.layers.InputLayer):
      continue
    states_layer = keras.layers.GRU(
      units=layer.units,
      activation=layer.activation,
      recurrent_activation=layer.recurrent_activation,
      use_bias=layer.use_bias,
      reset_after=layer.reset_after,
      return_sequences=True,
    )
    states_layer.build(inputs.shape)
    states_layer.set_weights(layer.get_weights())
    inputs = keras.ops.convert_to_numpy(states_layer(inputs))
    layer_states.append(inputs)
  return layer_states


def quantize_gru_model(float_model, input_range, state_ranges):
  """Converts a float32 model of "tflm.gru" operations to int8.

  Rewrites the eight tensors of each operation in the format that the kernels
  support:
    - input: int8. For the first operation, with the scale and zero point that
      cover input_range. For the others it is the output of the operation
      before, so it already has a scale and zero point.
    - initial state, output and final state: int8, all with the same scale and
      zero point, which cover the operation's state range.
    - kernel and recurrent kernel: int8, zero point 0, each with the smallest
      scale at which its largest weight fits in [-127, 127].
    - input bias: int32, zero point 0, scale = input scale * kernel scale.
    - recurrent bias: int32, zero point 0, scale = state scale * recurrent
      kernel scale.
  The input and output of the whole model become int8 as well: no QUANTIZE or
  DEQUANTIZE operations are added.

  Args:
    float_model: the TFLite flatbuffer, as bytes. All its operations must be
      "tflm.gru", with constant weights, biases and initial state, and each
      must have the output of the operation before as its input.
    input_range: (smallest, largest) input value.
    state_ranges: a list with the (smallest, largest) hidden state value of
      each operation, in order. gru_layer_states() computes the hidden states.

  Returns:
    The int8 TFLite flatbuffer, as bytes.

  Raises:
    ValueError: float_model is not such a model, or state_ranges does not have
      one range for each of its operations.
  """
  model = model_editor.read(float_model)
  operators = _gru_operators(model)
  if len(operators) != len(state_ranges):
    raise ValueError(
      f"The model has {len(operators)} tflm.gru operations, but there are "
      f"{len(state_ranges)} state ranges"
    )
  (layer_input,) = model.subgraphs[0].inputs
  input_scale, input_zero_point = _asymmetric_int8_quantization(*input_range)
  for operator, state_range in zip(operators, state_ranges, strict=True):
    if operator.inputs[0] is not layer_input:
      raise ValueError("The tflm.gru operations must follow each other")
    _separate_shared_constants(operator, operators)
    # The hidden states of this operation are the input of the next.
    input_scale, input_zero_point = _quantize_gru_operator(
      operator, input_scale, input_zero_point, state_range
    )
    layer_input = operator.outputs[0]
  # Leave the float32 weights out of the int8 model.
  model_editor.prune_buffers(model)
  return bytes(model.build())


def _separate_shared_constants(operator, operators):
  """Gives an operation its own copy of constants that others use too.

  The converter stores equal constants once. The initial states of stacked
  layers, all zeros, are therefore usually one tensor, but each operation needs
  it with its own scale. The last operation to be separated is by then the only
  user of the original tensor, and keeps it.

  Args:
    operator: the model_editor.Operator whose inputs to separate. Its first
      input is not constant and is left alone.
    operators: all operations of the model.
  """
  for i, tensor in enumerate(operator.inputs[1:], start=1):
    num_uses = sum(
      used is tensor for other in operators for used in other.inputs
    )
    if num_uses > 1:
      # A new tensor is added after the existing ones when the model is built,
      # so the numbers of those do not change. The model's signature refers to
      # its input and output by number.
      operator.inputs[i] = tensor.copy(f"{tensor.name}/{operator.index}_{i}")


def _quantize_gru_operator(
  operator, input_scale, input_zero_point, state_range
):
  """Rewrites the tensors of one "tflm.gru" operation as int8 and int32.

  Args:
    operator: the model_editor.Operator. No other operation may use its
      constant inputs.
    input_scale, input_zero_point: the int8 quantization of its input.
    state_range: (smallest, largest) hidden state value.

  Returns:
    The (scale, zero point) of its hidden states.
  """
  tensors = _operator_tensors(operator)
  # Read all constants before changing any, as tensors may share a buffer.
  constants = {
    name: tensors[name].array
    for name in (
      "initial state",
      "kernel",
      "recurrent kernel",
      "input bias",
      "recurrent bias",
    )
  }

  state_scale, state_zero_point = _asymmetric_int8_quantization(*state_range)
  kernel_scale = _symmetric_int8_scale(constants["kernel"])
  recurrent_kernel_scale = _symmetric_int8_scale(constants["recurrent kernel"])

  int8 = tflite.TensorType.INT8
  int32 = tflite.TensorType.INT32
  formats = {
    "input": (int8, input_scale, input_zero_point),
    "initial state": (int8, state_scale, state_zero_point),
    "kernel": (int8, kernel_scale, 0),
    "recurrent kernel": (int8, recurrent_kernel_scale, 0),
    "input bias": (int32, input_scale * kernel_scale, 0),
    "recurrent bias": (int32, state_scale * recurrent_kernel_scale, 0),
    "output": (int8, state_scale, state_zero_point),
    "final state": (int8, state_scale, state_zero_point),
  }
  for name, (dtype, scale, zero_point) in formats.items():
    tensor = tensors[name]
    tensor.dtype = dtype
    tensor.quantization = model_editor.Quantization(float(scale), zero_point)
    if name in constants:
      limits = np.iinfo(tensor.numpy_dtype)
      values = np.round(constants[name] / scale) + zero_point
      values = np.clip(values, limits.min, limits.max)
      # A new buffer, as the float32 one may be shared with another tensor.
      tensor.buffer = model_editor.Buffer(
        values.astype(tensor.numpy_dtype).tobytes()
      )
  return state_scale, state_zero_point


def _build_quantized_model(
  activation, recurrent_activation, reset_after, return_sequences
):
  """Builds the QuantizedModel with the given GRU settings.

  Follows the three steps of the module docstring. The weights are drawn as
  the GRU layers draw them by default (Glorot uniform kernel, orthogonal
  recurrent kernel), and scaled down for linear and relu; the biases are
  uniform.
  """
  settings = {
    "units": _NUM_UNITS,
    "activation": activation,
    "recurrent_activation": recurrent_activation,
    "reset_after": reset_after,
  }
  layer = CustomGRU(
    **settings,
    kernel_initializer=keras.initializers.GlorotUniform(seed=_WEIGHT_SEED),
    recurrent_initializer=keras.initializers.Orthogonal(seed=_WEIGHT_SEED),
    bias_initializer=keras.initializers.RandomUniform(
      -_MAX_BIAS, _MAX_BIAS, seed=_WEIGHT_SEED
    ),
    return_sequences=return_sequences,
    fused=True,
  )
  model_input = keras.Input(shape=_INPUT_SHAPE[1:], batch_size=_INPUT_SHAPE[0])
  model = keras.Model(model_input, layer(model_input))
  if {activation, recurrent_activation} & {"linear", "relu"}:
    for weight in (layer.kernel, layer.recurrent_kernel):
      weight.assign(weight * _UNLIMITED_ACTIVATION_WEIGHT_FACTOR)

  converter = tf.lite.TFLiteConverter.from_keras_model(model)
  converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
  # The converter prints several lines about each model, which would bury the
  # script's own output. Errors are still raised as exceptions.
  with contextlib.redirect_stdout(io.StringIO()):
    float_model = converter.convert()

  inputs = (
    np.random.default_rng(_INPUT_SEED)
    .uniform(-1.0, 1.0, _INPUT_SHAPE)
    .astype(np.float32)
  )
  (states,) = gru_layer_states(model, inputs)

  return QuantizedModel(
    activation=activation,
    recurrent_activation=recurrent_activation,
    reset_after=reset_after,
    return_sequences=return_sequences,
    tflite_model=quantize_gru_model(
      float_model,
      input_range=(inputs.min(), inputs.max()),
      state_ranges=[(states.min(), states.max())],
    ),
    inputs=inputs,
    expected_outputs=states if return_sequences else states[:, -1],
  )


def _gru_operators(model):
  """Returns the operations of a model, which must all be "tflm.gru".

  Args:
    model: a model_editor.Model.

  Raises:
    ValueError: the model has other operations, or none.
  """
  operators = [op for graph in model.subgraphs for op in graph.operators]
  if {op.custom_code for op in operators} != {"tflm.gru"}:
    raise ValueError("The operations of the model must all be tflm.gru")
  return operators


def _operator_tensors(operator):
  """Returns a dict from each of _GRU_TENSOR_NAMES to its tensor."""
  return dict(
    zip(_GRU_TENSOR_NAMES, operator.inputs + operator.outputs, strict=True)
  )


def _gru_tensors(model):
  """Returns the _operator_tensors() of each of a model's operations."""
  return [_operator_tensors(operator) for operator in _gru_operators(model)]


def _asymmetric_int8_quantization(smallest, largest):
  """Returns the int8 (scale, zero point) that cover a range of values.

  The range is extended to include 0 if needed, so that 0 has an exact int8
  value. That matters for the initial state, which is all zeros.
  """
  smallest = min(float(smallest), 0.0)
  largest = max(float(largest), 0.0)
  scale = np.float32((largest - smallest) / 255)
  zero_point = int(np.clip(round(-128 - smallest / scale), -128, 127))
  return scale, zero_point


def _symmetric_int8_scale(weights):
  """Returns the scale at which the largest weight becomes 127 or -127."""
  return np.float32(np.abs(weights).max() / 127)
