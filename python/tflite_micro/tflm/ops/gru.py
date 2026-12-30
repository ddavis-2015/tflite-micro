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
"""CustomGRU: a Keras GRU layer that can be fused as the "tflm.gru" op.

CustomGRU is a Keras layer that re-implements keras.layers.GRU using only
standard Keras and TensorFlow operations (matmul, split, activations and a
tf.while_loop over the time axis), so the GRU math is explicit.

Weights use the same layout as keras.layers.GRU, so weights can be copied
between the two layers with get_weights()/set_weights():
  kernel:           (input_dim, 3 * units), gate order [z, r, h]
  recurrent_kernel: (units, 3 * units),     gate order [z, r, h]
  bias:             (2, 3 * units) when reset_after=True (row 0 is the input
                    bias, row 1 the recurrent bias), else (3 * units,)
All weights and biases are trainable.

Supported keras.layers.GRU parameters (those whose default is not None):
  units, activation, recurrent_activation, use_bias, kernel_initializer,
  recurrent_initializer, bias_initializer, dropout, recurrent_dropout,
  return_sequences, return_state, stateful, reset_after
Not supported: use_cudnn, unroll, go_backwards, and the parameters whose
default is None (regularizers, constraints, seed).
Added parameter: fused (default False), described below.

All computation over the time steps (the input projection, the time-major
transposes and the tf.while_loop with each step's GRU math) is in one
method, _gru_sequence(), which receives the weights as tensor arguments
rather than reading the layer's variables. When the layer is created with
fused=True, its _fuse_if_enabled() method wraps that method in
  tf.function(experimental_implements=(
      'name: "tflm.gru" attr {key: "tfl_fusable_op" value { b: true } } ...'))
so that the TFLite converter can turn it into one "tflm.gru" operation,
whose six inputs are the input sequence, initial hidden state, kernel,
recurrent kernel, input bias and recurrent bias. The recurrent dropout mask
is not one of them: recurrent dropout applies only during training, so
training with recurrent dropout calls the unwrapped _gru_sequence() with the
mask instead, and the converted (inference) model never needs it.

The operation has a single output: the output of the layer. The final hidden
state, which return_state and stateful require, does not need an output of its
own. With return_sequences, it is the last time step of the output; otherwise,
it is the entire output. In both cases, call() extracts it from the output.
A separate output for the final hidden state would go unused in most models,
and the LiteRT quantizer cannot quantize a tensor that is never used.

The layer's activation, recurrent_activation and reset_after are further
attributes in that string, which the converter stores as the operation's
custom options for the kernels to read. The kernels support the linear, relu,
sigmoid and tanh activations, so a fused layer accepts only those.

fused is saved in the layer's config, so a model saved and loaded again
keeps it.

The layer is used by gru-notebook.py and build_test_models.py, next to this
file. Converted models with "tflm.gru" operations run with the TFLM kernel
(tensorflow/lite/micro/kernels/gru.cc) and the LiteRT plugin kernel
(python/tflite_micro/tflm/lite/kernels/gru.cc).

Importing this module loads the LiteRT plugin library, so that converted
models can then be run with
  ai_edge_litert.interpreter.InterpreterWithCustomOps(
      ..., custom_op_registerers=[TFLM_OPS_REGISTERER])
The import fails if the installed LiteRT is not the version that the plugin
was built for.
"""

import ctypes
import importlib.metadata
import os

# Not used by name: importing it loads the libLiteRt.so library that provides
# the LiteRT runtime functions the plugin library calls.
import ai_edge_litert  # noqa: F401
import keras
import tensorflow as tf

# The activations that the "tflm.gru" kernels support, with the values that the
# operation's attributes store them as: those of the TfLiteFusedActivation enum
# (tensorflow/lite/micro/builtin_op_data.h). The kernels' list of them is
# IsSupportedGruActivation() in tensorflow/lite/micro/kernels/gru_helper.cc.
_FUSED_ACTIVATIONS = {
  keras.activations.linear: 0,  # kTfLiteActNone
  keras.activations.relu: 1,  # kTfLiteActRelu
  keras.activations.tanh: 4,  # kTfLiteActTanh
  keras.activations.sigmoid: 6,  # kTfLiteActSigmoid
}

# Name of the function in the plugin library that adds the "tflm.gru" kernel to
# a LiteRT interpreter's op resolver, for InterpreterWithCustomOps'
# custom_op_registerers.
TFLM_OPS_REGISTERER = "RegisterTflmGru"

# Plugin library with the LiteRT kernel for the "tflm.gru" custom operation
# (python/tflite_micro/tflm/lite/kernels, built by Bazel as a data dependency
# of the targets that use this module).
_TFLM_OPS_PLUGIN = os.path.join(
  os.path.dirname(os.path.abspath(__file__)),
  "../lite/kernels/libtflm_ops_plugin.so",
)

# The LiteRT version that the plugin's headers (third_party/litert_c_headers)
# are from.
_TFLM_OPS_LITERT_VERSION = "2.5.0"


def _load_tflm_ops_plugin():
  """Loads the plugin library, after checking the LiteRT version.

  The plugin adds its kernel to an object that belongs to LiteRT, so it works
  only with the LiteRT version its headers are from, and could corrupt memory
  with any other. The library is loaded with RTLD_GLOBAL so that the LiteRT
  interpreter can find the TFLM_OPS_REGISTERER function by name.

  Raises:
    RuntimeError: the installed LiteRT is not _TFLM_OPS_LITERT_VERSION.
  """
  litert_version = importlib.metadata.version("ai-edge-litert")
  if litert_version != _TFLM_OPS_LITERT_VERSION:
    raise RuntimeError(
      f"{os.path.basename(_TFLM_OPS_PLUGIN)} needs ai-edge-litert "
      f"{_TFLM_OPS_LITERT_VERSION}, but {litert_version} is installed"
    )
  ctypes.CDLL(_TFLM_OPS_PLUGIN, mode=ctypes.RTLD_GLOBAL)


_load_tflm_ops_plugin()


@keras.saving.register_keras_serializable(package="tflm_custom_gru")
class CustomGRU(keras.layers.Layer):
  """Gated Recurrent Unit layer built from standard TensorFlow operations.

  Inputs have shape (batch, timesteps, features). The output is the last
  hidden state, shape (batch, units), or the full hidden state sequence,
  shape (batch, timesteps, units), when return_sequences=True. When
  return_state=True the layer returns [output, final_state].

  The layer is called as layer(inputs, initial_state=None, training=None).
  """

  def __init__(
    self,
    units,
    activation="tanh",
    recurrent_activation="sigmoid",
    use_bias=True,
    kernel_initializer="glorot_uniform",
    recurrent_initializer="orthogonal",
    bias_initializer="zeros",
    dropout=0.0,
    recurrent_dropout=0.0,
    return_sequences=False,
    return_state=False,
    stateful=False,
    reset_after=True,
    fused=False,
    **kwargs,
  ):
    super().__init__(**kwargs)
    if units <= 0:
      raise ValueError(f"units must be a positive integer, got {units}")
    self.units = int(units)
    self.activation = keras.activations.get(activation)
    self.recurrent_activation = keras.activations.get(recurrent_activation)
    self.use_bias = use_bias
    self.kernel_initializer = keras.initializers.get(kernel_initializer)
    self.recurrent_initializer = keras.initializers.get(recurrent_initializer)
    self.bias_initializer = keras.initializers.get(bias_initializer)
    # Clamp the dropout rates to [0, 1], as keras.layers.GRU does.
    self.dropout = min(1.0, max(0.0, dropout))
    self.recurrent_dropout = min(1.0, max(0.0, recurrent_dropout))
    self.return_sequences = return_sequences
    self.return_state = return_state
    self.stateful = stateful
    self.reset_after = reset_after
    self.fused = fused
    self.input_spec = keras.layers.InputSpec(ndim=3)
    # _gru_sequence() without a recurrent dropout mask, wrapped as the
    # fusable "tflm.gru" op when fused.
    self._gru_sequence_fn = self._fuse_if_enabled(
      self._gru_sequence_without_dropout
    )

  def build(self, input_shape):
    input_dim = input_shape[-1]
    self.kernel = self.add_weight(
      name="kernel",
      shape=(input_dim, 3 * self.units),
      initializer=self.kernel_initializer,
      trainable=True,
    )
    self.recurrent_kernel = self.add_weight(
      name="recurrent_kernel",
      shape=(self.units, 3 * self.units),
      initializer=self.recurrent_initializer,
      trainable=True,
    )
    if self.use_bias:
      if self.reset_after:
        bias_shape = (2, 3 * self.units)
      else:
        bias_shape = (3 * self.units,)
      self.bias = self.add_weight(
        name="bias",
        shape=bias_shape,
        initializer=self.bias_initializer,
        trainable=True,
      )
    else:
      self.bias = None
    if self.stateful:
      batch_size = input_shape[0]
      if batch_size is None:
        raise ValueError(
          "A stateful CustomGRU needs a fixed batch size, e.g. "
          "keras.Input(shape=..., batch_size=...)."
        )
      # The hidden state carried from one batch to the next. It is layer
      # state, not a weight, so it is not trainable.
      self.hidden_state = self.add_weight(
        name="hidden_state",
        shape=(batch_size, self.units),
        initializer="zeros",
        trainable=False,
      )
    self.built = True

  def _step(self, x_t, h_tm1, recurrent_kernel, recurrent_bias, rec_dp_mask):
    """Computes one GRU time step.

    Args:
      x_t: input projection for this step, x @ kernel + input bias, with
        shape (batch, 3 * units) and gate order [z, r, h].
      h_tm1: hidden state from the previous step, shape (batch, units).
      recurrent_kernel: recurrent weights, shape (units, 3 * units).
      recurrent_bias: recurrent bias, shape (3 * units,), or None.
      rec_dp_mask: recurrent dropout mask, shape (batch, units), or None.

    Returns:
      The new hidden state, shape (batch, units).
    """
    h_rec = h_tm1 if rec_dp_mask is None else h_tm1 * rec_dp_mask
    x_z, x_r, x_h = tf.split(x_t, 3, axis=-1)

    if self.reset_after:
      # The reset gate is applied after the recurrent matmul.
      rec = tf.matmul(h_rec, recurrent_kernel)
      if recurrent_bias is not None:
        rec = rec + recurrent_bias
      rec_z, rec_r, rec_h = tf.split(rec, 3, axis=-1)
      z = self.recurrent_activation(x_z + rec_z)
      r = self.recurrent_activation(x_r + rec_r)
      hh = self.activation(x_h + r * rec_h)
    else:
      # The reset gate is applied to the hidden state before the matmul.
      rec_zr = tf.matmul(h_rec, recurrent_kernel[:, : 2 * self.units])
      rec_z, rec_r = tf.split(rec_zr, 2, axis=-1)
      z = self.recurrent_activation(x_z + rec_z)
      r = self.recurrent_activation(x_r + rec_r)
      rec_h = tf.matmul(r * h_rec, recurrent_kernel[:, 2 * self.units :])
      hh = self.activation(x_h + rec_h)

    return z * h_tm1 + (1.0 - z) * hh

  def _fuse_if_enabled(self, gru_sequence_fn):
    """Wraps gru_sequence_fn as the fusable "tflm.gru" op when self.fused.

    Called once, from __init__(), with the bound method
    self._gru_sequence_without_dropout; the result is stored as
    self._gru_sequence_fn, which call() uses whenever there is no recurrent
    dropout mask. Each layer gets its own wrapped function, so fused and
    unfused layers, and fused layers with different settings, can be mixed.

    The layer settings that the "tflm.gru" kernels cannot tell from the
    operation's tensors are attributes of the operation. The TFLite converter
    stores every attribute but tfl_fusable_op in the operation's custom
    options, a flexbuffer map with the attribute names as its keys. The TFLM
    kernel reads the options by their position in the alphabetical order of the
    names, so it must be updated if an attribute is added or renamed.

    Raises:
      ValueError: an activation is not one that the kernels support.
    """
    if not self.fused:
      return gru_sequence_fn
    activation = self._fused_activation("activation")
    recurrent_activation = self._fused_activation("recurrent_activation")
    reset_after = "true" if self.reset_after else "false"
    return tf.function(
      experimental_implements=(
        'name: "tflm.gru" '
        'attr {key: "tfl_fusable_op" value { b: true } } '
        f'attr {{key: "activation" value {{ i: {activation} }} }} '
        'attr {key: "recurrent_activation" '
        f"value {{ i: {recurrent_activation} }} }} "
        f'attr {{key: "reset_after" value {{ b: {reset_after} }} }}'
      )
    )(gru_sequence_fn)

  def _fused_activation(self, name):
    """Returns the _FUSED_ACTIVATIONS value of the activation attribute name."""
    activation = getattr(self, name)
    if activation not in _FUSED_ACTIVATIONS:
      supported = ", ".join(sorted(f.__name__ for f in _FUSED_ACTIVATIONS))
      raise ValueError(
        f"CustomGRU with fused=True supports only these activations: "
        f"{supported}; got {name}={keras.activations.serialize(activation)}"
      )
    return _FUSED_ACTIVATIONS[activation]

  def _gru_sequence_without_dropout(
    self, inputs, h0, kernel, recurrent_kernel, input_bias, recurrent_bias
  ):
    """Calls _gru_sequence() with no recurrent dropout mask.

    This is the function wrapped as the fusable "tflm.gru" operation, so its
    six arguments are the operation's six inputs. Every argument of that
    function must be a tensor (None is not allowed), which is why the mask is
    left out of the signature rather than passed as None.
    """
    return self._gru_sequence(
      inputs, h0, kernel, recurrent_kernel, input_bias, recurrent_bias
    )

  def _gru_sequence(
    self,
    inputs,
    h0,
    kernel,
    recurrent_kernel,
    input_bias,
    recurrent_bias,
    rec_dp_mask=None,
  ):
    """Runs the GRU over all time steps of inputs.

    Holds all of the layer's computation that involves the time steps and the
    loop over them, so that it can be wrapped as the "tflm.gru" fusable
    operation (see _fuse_if_enabled()). All weights arrive as tensor
    arguments; nothing here reads the layer's variables.

    Args:
      inputs: input sequences, shape (batch, timesteps, input_dim), with any
        input dropout already applied.
      h0: initial hidden state, shape (batch, units).
      kernel: input weights, shape (input_dim, 3 * units).
      recurrent_kernel: recurrent weights, shape (units, 3 * units).
      input_bias: input bias, shape (3 * units,), or None.
      recurrent_bias: recurrent bias, shape (3 * units,), or None.
      rec_dp_mask: recurrent dropout mask, shape (batch, units), or None.
        Only given when training with recurrent dropout, and never to the
        fused function.

    Returns:
      The hidden state sequence, shape (batch, timesteps, units), when
      return_sequences=True, else the last hidden state, shape (batch, units).
    """
    # Project the inputs for all time steps at once, then make the result
    # time-major: (timesteps, batch, 3 * units).
    x_proj = tf.matmul(inputs, kernel)
    if input_bias is not None:
      x_proj = x_proj + input_bias
    x_proj = tf.transpose(x_proj, [1, 0, 2])
    timesteps = tf.shape(x_proj)[0]

    def step(t, h_tm1):
      return self._step(
        x_proj[t], h_tm1, recurrent_kernel, recurrent_bias, rec_dp_mask
      )

    if self.return_sequences:
      # A declared element shape lets the TFLite converter lower the
      # TensorArray to builtin TFLite operations when the batch size is fixed.
      outputs_ta = tf.TensorArray(
        inputs.dtype, size=timesteps, element_shape=h0.shape
      )

      def body(t, h_tm1, ta):
        h = step(t, h_tm1)
        return t + 1, h, ta.write(t, h)

      _, _, outputs_ta = tf.while_loop(
        lambda t, h, ta: t < timesteps,
        body,
        (tf.constant(0), h0, outputs_ta),
      )
      # Back to batch-major: (batch, timesteps, units).
      output = tf.transpose(outputs_ta.stack(), [1, 0, 2])
      # The TensorArray's size is the dynamic timesteps tensor, so the
      # stacked output loses its static time dimension. Restore the static
      # shape from inputs and h0, so the converted model stores the output of a
      # fused "tflm.gru" operation as (batch, timesteps, units), not with an
      # unknown time dimension: TFLM sizes tensors from the model and cannot
      # resize them. tf.ensure_shape() is used rather than set_shape()
      # because it adds an operation whose result type the TFLite converter
      # sees; set_shape() only changes the shape known to Python.
      output = tf.ensure_shape(
        output, [inputs.shape[0], inputs.shape[1], h0.shape[-1]]
      )
    else:
      _, output = tf.while_loop(
        lambda t, h: t < timesteps,
        lambda t, h: (t + 1, step(t, h)),
        (tf.constant(0), h0),
      )

    return output

  def call(self, inputs, initial_state=None, training=None):
    inputs = tf.convert_to_tensor(inputs)
    dtype = inputs.dtype
    batch_size = tf.shape(inputs)[0]

    # Initial hidden state: an explicit initial_state wins, then the carried
    # state of a stateful layer, then zeros.
    if initial_state is not None:
      if isinstance(initial_state, (list, tuple)):
        initial_state = initial_state[0]
      h0 = tf.cast(initial_state, dtype)
    elif self.stateful:
      h0 = tf.cast(tf.convert_to_tensor(self.hidden_state), dtype)
    else:
      h0 = tf.zeros([batch_size, self.units], dtype=dtype)

    # Dropout masks are drawn once per call and reused at every time step.
    if training and 0.0 < self.dropout < 1.0:
      dp_mask = tf.nn.dropout(tf.ones_like(inputs[:, 0, :]), rate=self.dropout)
      inputs = inputs * tf.expand_dims(dp_mask, axis=1)
    rec_dp_mask = None
    if training and 0.0 < self.recurrent_dropout < 1.0:
      rec_dp_mask = tf.nn.dropout(tf.ones_like(h0), rate=self.recurrent_dropout)

    kernel = tf.cast(tf.convert_to_tensor(self.kernel), dtype)
    recurrent_kernel = tf.cast(
      tf.convert_to_tensor(self.recurrent_kernel), dtype
    )
    input_bias = None
    recurrent_bias = None
    if self.use_bias:
      bias = tf.cast(tf.convert_to_tensor(self.bias), dtype)
      if self.reset_after:
        input_bias, recurrent_bias = bias[0], bias[1]
      else:
        input_bias = bias

    if rec_dp_mask is not None:
      # Training with recurrent dropout: the mask is applied at every time
      # step, so it must reach the loop. Run the unwrapped _gru_sequence(),
      # which the fused "tflm.gru" operation never sees.
      output = self._gru_sequence(
        inputs,
        h0,
        kernel,
        recurrent_kernel,
        input_bias,
        recurrent_bias,
        rec_dp_mask,
      )
    else:
      if self.fused:
        # Every argument of the fusable "tflm.gru" function must be a
        # tensor, so missing biases are replaced by zeros. This keeps the
        # fused operation's inputs the same in every configuration.
        bias_shape = [3 * self.units]
        if input_bias is None:
          input_bias = tf.zeros(bias_shape, dtype=dtype)
        if recurrent_bias is None:
          recurrent_bias = tf.zeros(bias_shape, dtype=dtype)
      output = self._gru_sequence_fn(
        inputs,
        h0,
        kernel,
        recurrent_kernel,
        input_bias,
        recurrent_bias,
      )

    # The last hidden state is the last time step of the output, or all of it. A
    # model that does not use it gets no operation for it: the TFLite converter
    # removes the slice.
    h_last = output[:, -1, :] if self.return_sequences else output

    if self.stateful:
      self.hidden_state.assign(tf.cast(h_last, self.hidden_state.dtype))

    if self.return_state:
      return [output, h_last]
    return output

  def compute_output_shape(self, input_shape):
    batch_size = input_shape[0]
    state_shape = (batch_size, self.units)
    if self.return_sequences:
      output_shape = (batch_size, input_shape[1], self.units)
    else:
      output_shape = state_shape
    if self.return_state:
      return [output_shape, state_shape]
    return output_shape

  def reset_state(self):
    """Resets the carried hidden state of a stateful layer to zeros."""
    if self.stateful and self.built:
      self.hidden_state.assign(tf.zeros_like(self.hidden_state))

  def reset_states(self):
    """Alias for reset_state(), the Keras 2 name."""
    self.reset_state()

  def get_config(self):
    config = super().get_config()
    config.update(
      {
        "units": self.units,
        "activation": keras.activations.serialize(self.activation),
        "recurrent_activation": keras.activations.serialize(
          self.recurrent_activation
        ),
        "use_bias": self.use_bias,
        "kernel_initializer": keras.initializers.serialize(
          self.kernel_initializer
        ),
        "recurrent_initializer": keras.initializers.serialize(
          self.recurrent_initializer
        ),
        "bias_initializer": keras.initializers.serialize(self.bias_initializer),
        "dropout": self.dropout,
        "recurrent_dropout": self.recurrent_dropout,
        "return_sequences": self.return_sequences,
        "return_state": self.return_state,
        "stateful": self.stateful,
        "reset_after": self.reset_after,
        "fused": self.fused,
      }
    )
    return config
