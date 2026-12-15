# ==============================================================================
# Section 1: Imports and global settings
#
# Imports the modules used by the script and defines the global settings
# shared by the sections below.
# ==============================================================================

import ctypes
import os

import keras
import numpy as np
import tensorflow as tf
from tensorflow.lite.python.interpreter import InterpreterWithCustomOps
from tflite_micro.python.tflite_micro import runtime as tflm_runtime

# Seed for the random number generator that creates the example data
# (Section 6), so the data is the same on every run. Also seeds the Keras
# random state before the models are built (below), so the initial weights
# (Sections 4 and 5) are the same on every run, and again before each training
# run (Sections 7 and 8), so both models see the training batches in the same
# order.
RNG_SEED = 42

# Make TensorFlow operations deterministic, so repeated runs give the same
# results and the two example models can be compared value for value.
tf.config.experimental.enable_op_determinism()

# Seed the Python, numpy, TensorFlow and Keras random states, so the weight
# initializers of the example models (Sections 4 and 5) draw the same initial
# weights on every run.
keras.utils.set_random_seed(RNG_SEED)

# Number of stacked GRU layers in the example models (Sections 4 and 5).
NUM_GRU_LAYERS = 2

# Batch size of the example models' input (Sections 4 and 5), fixed into the
# models when they are built. 1 matches how models run on microcontrollers.
MODEL_BATCH_SIZE = 1

# Shape of one example model input sample: (timesteps, features).
NUM_TIMESTEPS = 10
NUM_INPUT_FEATURES = 8

# Number of samples in each example data set (Section 6).
NUM_TRAIN_SAMPLES = 1024
NUM_VALIDATION_SAMPLES = 256
NUM_TEST_SAMPLES = 256

# Training settings shared by both example models (Sections 7 and 8).
NUM_EPOCHS = 3
TRAINING_BATCH_SIZE = 32
LEARNING_RATE = 0.001

# Fixed files in /tmp that the trained models are saved to with model.save()
# before they are converted to TFLite (Section 10).
CUSTOM_GRU_MODEL_FILE = "/tmp/custom_gru_model.keras"
KERAS_GRU_MODEL_FILE = "/tmp/keras_gru_model.keras"

# Passed as fused= to the CustomGRU layers of the example model (Section 4),
# the only place it is read. When True, the part of each CustomGRU layer that
# loops over the time steps (Section 3) is wrapped in a tf.function marked
# with experimental_implements as the fusable operation "tflm.gru", so the
# TFLite converter can replace it with a single "tflm.gru" custom operation.
# A model converted with fused layers needs a "tflm.gru" kernel to run: the
# TFLite runs (Sections 15 and 17) get it from the TFLM_OPS_PLUGIN library,
# and the TFLM runs (Sections 19 and 21) from TFLM's own GRU kernel
# (tensorflow/lite/micro/kernels/gru.cc), which the TFLM Python interpreter
# registers.
FUSED = True

# Plugin library with the TFLite kernel for the "tflm.gru" custom operation
# (python/tflite_micro/tflm/lite/kernels, built by Bazel as a data dependency
# of this script), and the name of the function in it that adds the kernel to
# a TFLite interpreter's op resolver. The library is loaded with RTLD_GLOBAL,
# so the interpreter (Section 2, run_with_tflite()) can find the function by
# name, and after TensorFlow, whose libtensorflow_cc.so.2 provides the TFLite
# runtime functions the plugin calls.
TFLM_OPS_PLUGIN = os.path.join(
  os.path.dirname(os.path.abspath(__file__)),
  "../lite/kernels/libtflm_ops_plugin.so",
)
TFLM_OPS_REGISTERER = "RegisterTflmGru"
ctypes.CDLL(TFLM_OPS_PLUGIN, mode=ctypes.RTLD_GLOBAL)

# Parameters given to every GRU layer of the example models. These are the
# keras.layers.GRU defaults, spelled out so they are easy to change. Each
# layer's return_sequences is set by the model builder instead: every layer
# except the last returns the full sequence, so the next layer can use it.
GRU_LAYER_PARAMS = {
  "units": 16,
  "activation": "tanh",
  "recurrent_activation": "sigmoid",
  "use_bias": True,
  "kernel_initializer": "glorot_uniform",
  "recurrent_initializer": "orthogonal",
  "bias_initializer": "zeros",
  "dropout": 0.0,
  "recurrent_dropout": 0.0,
  "return_state": False,
  "stateful": False,
  "reset_after": True,
}

# Batch size used for training and prediction in Keras (Sections 7 to 9). A
# stateful GRU's carried state has MODEL_BATCH_SIZE rows, so stateful models
# must be trained and run with MODEL_BATCH_SIZE; otherwise TRAINING_BATCH_SIZE
# is used.
KERAS_BATCH_SIZE = (
  MODEL_BATCH_SIZE if GRU_LAYER_PARAMS["stateful"] else TRAINING_BATCH_SIZE
)


# ==============================================================================
# Section 2: Helper functions
#
# Defines every helper function used by the sections below:
#   - build_gru_model(): builds an example model of NUM_GRU_LAYERS stacked GRU
#     layers of a given class (Sections 4 and 5).
#   - reset_gru_states(): resets the carried hidden state of a model's
#     stateful GRU layers to zeros.
#   - make_data_set(): creates one synthetic data set (Section 6).
#   - train_model(): compiles and trains a model (Sections 7 and 8).
#   - convert_to_tflite() and convert_keras_model_to_tflite(): convert a model
#     to TFLite with from_concrete_functions() and from_keras_model().
#   - save_and_convert(): saves a model to a file, loads it back and converts
#     it both ways (Section 10).
#   - run_in_batches(): runs the samples of a data set in batches of a
#     model's fixed batch size, for run_with_tflite() and run_with_tflm().
#   - run_with_tflite(): runs a converted model with the TFLite interpreter
#     (Sections 15 to 18).
#   - run_with_tflm(): runs a converted model with the TFLM interpreter
#     (Sections 19 to 22).
#   - print_interpreter_comparison(): reports the difference between an
#     interpreter's outputs and Keras predictions (Sections 15 to 22).
# The helpers read only the Section 1 globals; anything created by a later
# section (the random number generator, the data sets) is passed to them as
# an argument.
# ==============================================================================


def build_gru_model(gru_layer_class, model_name, **extra_layer_params):
  """Builds a model of NUM_GRU_LAYERS stacked GRU layers.

  Each layer is configured with GRU_LAYER_PARAMS plus extra_layer_params,
  which holds parameters only some layer classes accept (such as CustomGRU's
  fused). Every layer except the last
  returns its full output sequence, which becomes the input of the next
  layer. The model input has shape (MODEL_BATCH_SIZE, NUM_TIMESTEPS,
  NUM_INPUT_FEATURES).

  Args:
    gru_layer_class: the GRU layer class to use, e.g. CustomGRU or
      keras.layers.GRU.
    model_name: the name of the model; layers are named <model_name>_gru_<i>.
    **extra_layer_params: more parameters passed to every GRU layer.

  Returns:
    A keras.Model whose output is the output of the last GRU layer (plus its
    final state when GRU_LAYER_PARAMS sets return_state).
  """
  inputs = keras.Input(
    shape=(NUM_TIMESTEPS, NUM_INPUT_FEATURES),
    batch_size=MODEL_BATCH_SIZE,
    name=f"{model_name}_input",
  )
  x = inputs
  outputs = None
  for i in range(NUM_GRU_LAYERS):
    is_last_layer = i == NUM_GRU_LAYERS - 1
    layer = gru_layer_class(
      **GRU_LAYER_PARAMS,
      **extra_layer_params,
      return_sequences=not is_last_layer,
      name=f"{model_name}_gru_{i}",
    )
    outputs = layer(x)
    # With return_state=True a layer returns [output, state]; only the output
    # feeds the next layer.
    x = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
  return keras.Model(inputs=inputs, outputs=outputs, name=model_name)


def reset_gru_states(model):
  """Resets the carried state of model's stateful GRU layers to zeros.

  Both CustomGRU and keras.layers.GRU provide reset_state(); for layers that
  are not stateful it does nothing.
  """
  for layer in model.layers:
    if getattr(layer, "stateful", False):
      layer.reset_state()


def make_data_set(random_generator, projection, num_samples):
  """Returns (inputs, targets) for num_samples random samples.

  Each input is a random sequence of NUM_TIMESTEPS steps of
  NUM_INPUT_FEATURES values. Each target is
    tanh(mean over time of (input @ projection))

  Why the projection: the models output `units` values per sample, but each
  input step has NUM_INPUT_FEATURES values, so the targets need a fixed rule
  that maps NUM_INPUT_FEATURES input values to `units` target values. A
  random (NUM_INPUT_FEATURES, units) matrix is the simplest such rule: every
  target value is a different weighted mix of all the input features, so the
  task cannot be solved by copying one input through. Because it is a linear
  map, a GRU can learn it within a few epochs. The same projection must be
  used for the training, validation and test sets, or they would describe
  different tasks.

  Args:
    random_generator: the numpy random Generator the inputs are drawn from.
    projection: the fixed (NUM_INPUT_FEATURES, units) projection matrix.
    num_samples: the number of samples to create.

  Returns:
    (inputs, targets): inputs has shape (num_samples, NUM_TIMESTEPS,
    NUM_INPUT_FEATURES) and targets has shape (num_samples, units); both are
    float32.
  """
  inputs = random_generator.uniform(
    -1.0, 1.0, size=(num_samples, NUM_TIMESTEPS, NUM_INPUT_FEATURES)
  ).astype(np.float32)
  targets = np.tanh(np.mean(inputs @ projection, axis=1))
  return inputs, targets.astype(np.float32)


def train_model(
  model, train_inputs, train_targets, validation_inputs, validation_targets
):
  """Compiles and trains model on the given training and validation data.

  Compiles the model with the Adam optimizer (LEARNING_RATE), mean squared
  error loss and a mean absolute error metric, then fits it to the training
  data for NUM_EPOCHS epochs in batches of KERAS_BATCH_SIZE, reporting the
  validation loss after each epoch. The Keras random seed is reset to
  RNG_SEED, and any stateful GRU state to zeros, before training, so every
  model sees the training batches in the same shuffled order from the same
  starting state.

  Args:
    model: the model to train.
    train_inputs, train_targets: the training data.
    validation_inputs, validation_targets: the validation data.

  Returns:
    The keras.callbacks.History of the training run.
  """
  model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="mse",
    metrics=["mae"],
  )
  keras.utils.set_random_seed(RNG_SEED)
  reset_gru_states(model)
  history = model.fit(
    train_inputs,
    train_targets,
    batch_size=KERAS_BATCH_SIZE,
    epochs=NUM_EPOCHS,
    validation_data=(validation_inputs, validation_targets),
    shuffle=True,
    verbose=2,
  )
  print(
    f"{model.name}: final training loss "
    f"{history.history['loss'][-1]:.6f}, final validation loss "
    f"{history.history['val_loss'][-1]:.6f}"
  )
  return history


def convert_to_tflite(model):
  """Converts model to a TFLite flatbuffer and returns it as bytes.

  Uses tf.lite.TFLiteConverter.from_concrete_functions() (float32, builtin
  TFLite operations only). The model is traced as a tf.function with the
  model's own input shape, whose batch size is fixed (MODEL_BATCH_SIZE), so
  every tensor shape in the converted model is fixed.
  """
  model_fn = tf.function(
    lambda inputs: model(inputs, training=False),
    input_signature=[
      tf.TensorSpec(shape=model.inputs[0].shape, dtype=tf.float32)
    ],
  )
  # The converter needs a trackable object that tracks the TensorFlow
  # variables behind the model's weights. It saves the concrete function with
  # that object as a SavedModel, then freezes the saved weights into
  # constants; this path also keeps a fused "tflm.gru" function intact.
  #   - Without a trackable object, the converter falls back to a deprecated
  #     path that inlines every function, so "tflm.gru" is never fused.
  #   - The Keras model itself does not work as the trackable object: Keras 3
  #     variables are not TensorFlow trackables, so the weights are not saved
  #     and stay uninitialized TFLite variables (VAR_HANDLE/READ_VARIABLE).
  # A tf.Module holding the tf.Variables that the traced function uses
  # provides what the converter needs. They are taken from the traced graph
  # rather than from model.variables, because a stateful keras.layers.GRU
  # keeps its carried state in variables that model.variables does not list.
  concrete_fn = model_fn.get_concrete_function()
  variables_module = tf.Module()
  variables_module.model_variables = list(concrete_fn.graph.variables)
  converter = tf.lite.TFLiteConverter.from_concrete_functions(
    [concrete_fn], variables_module
  )
  converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
  # Lower each GRU loop's per-step output write to a DYNAMIC_UPDATE_SLICE
  # operation.
  converter._experimental_enable_dynamic_update_slice = True
  return converter.convert()


def convert_keras_model_to_tflite(model):
  """Converts model with TFLiteConverter.from_keras_model().

  Float32, builtin TFLite operations only. The model's input batch size is
  fixed (MODEL_BATCH_SIZE), which the converter needs to lower the GRU loops
  to builtin TFLite operations.

  Returns:
    The TFLite flatbuffer, as bytes.
  """
  converter = tf.lite.TFLiteConverter.from_keras_model(model)
  converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
  # Lower each GRU loop's per-step output write to a DYNAMIC_UPDATE_SLICE
  # operation.
  converter._experimental_enable_dynamic_update_slice = True
  return converter.convert()


def save_and_convert(model, model_file):
  """Saves model to model_file, loads it back and converts it two ways.

  Returns:
    (from_concrete_functions flatbuffer, from_keras_model flatbuffer), both
    as bytes, converted from the model loaded from model_file.
  """
  # A stateful CustomGRU saves its carried state with its weights, and the
  # converted model starts from the saved state; start it from zeros, like
  # the Keras predictions of Section 9.
  reset_gru_states(model)
  model.save(model_file)
  print(f"{model.name}: saved to {model_file}")
  loaded_model = keras.models.load_model(model_file)
  tflite_model = convert_to_tflite(loaded_model)
  keras_tflite_model = convert_keras_model_to_tflite(loaded_model)
  print(
    f"{model.name}: converted from {model_file}: "
    f"from_concrete_functions() {len(tflite_model)} bytes, "
    f"from_keras_model() {len(keras_tflite_model)} bytes"
  )
  return tflite_model, keras_tflite_model


def run_in_batches(run_batch, batch_size, inputs):
  """Runs inputs through a model in batches of its fixed batch size.

  Args:
    run_batch: a function that runs the model on one batch, an array of
      batch_size samples, and returns the model's output for it.
    batch_size: the model's fixed input batch size.
    inputs: a float32 array of shape (num_samples, NUM_TIMESTEPS,
      NUM_INPUT_FEATURES). A final partial batch is padded with zeros, and
      the outputs for the padding are discarded.

  Returns:
    The model's outputs for all samples, stacked into one numpy array.
  """
  outputs = []
  for start in range(0, len(inputs), batch_size):
    batch = inputs[start : start + batch_size]
    num_samples = len(batch)
    if num_samples < batch_size:
      padding = np.zeros(
        (batch_size - num_samples,) + batch.shape[1:], dtype=batch.dtype
      )
      batch = np.concatenate([batch, padding])
    outputs.append(run_batch(batch)[:num_samples])
  return np.concatenate(outputs)


def run_with_tflite(tflite_model, inputs):
  """Runs tflite_model on inputs with the TFLite interpreter.

  The interpreter is TensorFlow's TFLite interpreter (TensorFlow is pinned to
  2.20 in python/python_requirements.in), created as InterpreterWithCustomOps
  with the TFLM_OPS_REGISTERER function of the TFLM_OPS_PLUGIN library, so it
  can also run models with "tflm.gru" custom operations.

  Args:
    tflite_model: a TFLite flatbuffer, as bytes.
    inputs: the samples to run, as for run_in_batches().

  Returns:
    The model's outputs for all samples, stacked into one numpy array.
  """
  interpreter = InterpreterWithCustomOps(
    model_content=tflite_model, custom_op_registerers=[TFLM_OPS_REGISTERER]
  )
  interpreter.allocate_tensors()
  input_details = interpreter.get_input_details()[0]
  input_index = input_details["index"]
  output_index = interpreter.get_output_details()[0]["index"]

  def run_batch(batch):
    interpreter.set_tensor(input_index, batch)
    interpreter.invoke()
    return interpreter.get_tensor(output_index)

  return run_in_batches(run_batch, input_details["shape"][0], inputs)


def run_with_tflm(tflite_model, inputs):
  """Runs tflite_model on inputs with the TFLM interpreter.

  The interpreter is TFLM's Python interpreter (python/tflite_micro/
  runtime.py), whose op resolver has TFLM's "tflm.gru" kernel, so it can also
  run models with "tflm.gru" custom operations. Its tensor arena has the
  runtime's default size, 10 times the model size.

  Args:
    tflite_model: a TFLite flatbuffer, as bytes.
    inputs: the samples to run, as for run_in_batches().

  Returns:
    The model's outputs for all samples, stacked into one numpy array.
  """
  interpreter = tflm_runtime.Interpreter.from_bytes(tflite_model)

  def run_batch(batch):
    interpreter.set_input(batch, 0)
    interpreter.invoke()
    return interpreter.get_output(0)

  return run_in_batches(
    run_batch, interpreter.get_input_details(0)["shape"][0], inputs
  )


def print_interpreter_comparison(
  interpreter_name,
  tflite_model_name,
  input_data_name,
  interpreter_outputs,
  predictions_name,
  predictions,
):
  """Prints the max and mean absolute difference between two sets of outputs.

  Args:
    interpreter_name: name of the interpreter that ran the converted model,
      "TFLite" or "TFLM".
    tflite_model_name: name of the converted model that the interpreter ran,
      e.g. "custom_gru_tflite".
    input_data_name: name of the input data it ran on, e.g. "x_test".
    interpreter_outputs: the interpreter's outputs.
    predictions_name: name of the Keras predictions compared against, e.g.
      "custom_gru_predictions".
    predictions: the Keras predictions, for the same input data.
  """
  differences = np.abs(interpreter_outputs - predictions)
  print(
    f"{interpreter_name} {tflite_model_name}({input_data_name}) vs. "
    f"{predictions_name}, over {differences.size} outputs: "
    f"max {differences.max():.6e}, mean {differences.mean():.6e}"
  )


# ==============================================================================
# Section 3: CustomGRU layer
#
# CustomGRU is a Keras layer that re-implements keras.layers.GRU using only
# standard Keras and TensorFlow operations (matmul, split, activations and a
# tf.while_loop over the time axis), so the GRU math is explicit.
#
# Weights use the same layout as keras.layers.GRU, so weights can be copied
# between the two layers with get_weights()/set_weights():
#   kernel:           (input_dim, 3 * units), gate order [z, r, h]
#   recurrent_kernel: (units, 3 * units),     gate order [z, r, h]
#   bias:             (2, 3 * units) when reset_after=True (row 0 is the input
#                     bias, row 1 the recurrent bias), else (3 * units,)
# All weights and biases are trainable.
#
# Supported keras.layers.GRU parameters (those whose default is not None):
#   units, activation, recurrent_activation, use_bias, kernel_initializer,
#   recurrent_initializer, bias_initializer, dropout, recurrent_dropout,
#   return_sequences, return_state, stateful, reset_after
# Not supported: use_cudnn, unroll, go_backwards, and the parameters whose
# default is None (regularizers, constraints, seed).
# Added parameter: fused (default False), described below.
#
# All computation over the time steps (the input projection, the time-major
# transposes and the tf.while_loop with each step's GRU math) is in one
# method, _gru_sequence(), which receives the weights as tensor arguments
# rather than reading the layer's variables. When the layer is created with
# fused=True, its _fuse_if_enabled() method wraps that method in
#   tf.function(experimental_implements=(
#       'name: "tflm.gru" attr {key: "tfl_fusable_op" value { b: true } }'))
# so that the TFLite converter can turn it into one "tflm.gru" operation,
# whose six inputs are the input sequence, initial hidden state, kernel,
# recurrent kernel, input bias and recurrent bias. The recurrent dropout mask
# is not one of them: recurrent dropout applies only during training, so
# training with recurrent dropout calls the unwrapped _gru_sequence() with the
# mask instead, and the converted (inference) model never needs it.
# fused is saved in the layer's config, so a model saved and loaded again
# (Section 10) keeps it.
# ==============================================================================


@keras.saving.register_keras_serializable(package="gru_notebook")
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
    unfused layers can be mixed.
    """
    if not self.fused:
      return gru_sequence_fn
    return tf.function(
      experimental_implements=(
        'name: "tflm.gru" attr {key: "tfl_fusable_op" value { b: true } }'
      )
    )(gru_sequence_fn)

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
      (output, h_last): output is the hidden state sequence, shape
      (batch, timesteps, units), when return_sequences=True, else the last
      hidden state; h_last is the last hidden state, shape (batch, units).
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

      _, h_last, outputs_ta = tf.while_loop(
        lambda t, h, ta: t < timesteps,
        body,
        (tf.constant(0), h0, outputs_ta),
      )
      # Back to batch-major: (batch, timesteps, units).
      output = tf.transpose(outputs_ta.stack(), [1, 0, 2])
      # The TensorArray's size is the dynamic timesteps tensor, so the
      # stacked output loses its static time dimension. Restore the static
      # shape from inputs and h0, so the converted model stores output 0 of a
      # fused "tflm.gru" operation as (batch, timesteps, units), not with an
      # unknown time dimension: TFLM sizes tensors from the model and cannot
      # resize them. tf.ensure_shape() is used rather than set_shape()
      # because it adds an operation whose result type the TFLite converter
      # sees; set_shape() only changes the shape known to Python.
      output = tf.ensure_shape(
        output, [inputs.shape[0], inputs.shape[1], h0.shape[-1]]
      )
    else:
      _, h_last = tf.while_loop(
        lambda t, h: t < timesteps,
        lambda t, h: (t + 1, step(t, h)),
        (tf.constant(0), h0),
      )
      output = h_last

    return output, h_last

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
      output, h_last = self._gru_sequence(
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
      output, h_last = self._gru_sequence_fn(
        inputs,
        h0,
        kernel,
        recurrent_kernel,
        input_bias,
        recurrent_bias,
      )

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


# ==============================================================================
# Section 4: Example model built from CustomGRU layers
#
# Builds the example model from CustomGRU layers with build_gru_model()
# (Section 2): NUM_GRU_LAYERS stacked layers configured with
# GRU_LAYER_PARAMS, plus fused=FUSED, with input shape (MODEL_BATCH_SIZE,
# NUM_TIMESTEPS, NUM_INPUT_FEATURES). The two example models (Sections 4 and
# 5) are the only models the script builds.
# ==============================================================================

custom_gru_model = build_gru_model(CustomGRU, "custom_gru_model", fused=FUSED)
custom_gru_model.summary()


# ==============================================================================
# Section 5: Example model built from keras.layers.GRU layers
#
# Builds the same example model as Section 4, with the same number of layers,
# layer parameters and input shape, but from the standard keras.layers.GRU
# layer instead of CustomGRU. The CustomGRU model's initial trainable weights
# are then copied into it (the two layers use the same weight layout), so both
# models start training from identical weights and can be compared value for
# value. Only the trainable weights are copied: a stateful CustomGRU also
# holds its carried hidden state as a non-trainable weight, which
# keras.layers.GRU keeps outside its weights.
# ==============================================================================

keras_gru_model = build_gru_model(keras.layers.GRU, "keras_gru_model")
for keras_weight, custom_weight in zip(
  keras_gru_model.trainable_weights,
  custom_gru_model.trainable_weights,
  strict=True,
):
  keras_weight.assign(custom_weight)
keras_gru_model.summary()


# ==============================================================================
# Section 6: Training, validation and test data
#
# Creates synthetic training, validation and test data sets for the example
# models with make_data_set() (Section 2), from one numpy random number
# generator, rng, seeded with RNG_SEED. The generator first draws the target
# projection, then the training, validation and test sets, in that order.
#
# The target projection is a fixed (NUM_INPUT_FEATURES, units) matrix, units
# from GRU_LAYER_PARAMS, drawn from a normal distribution with standard
# deviation 1 / sqrt(NUM_INPUT_FEATURES), so each projected value has about
# the variance of one input value. All three data sets share it, so they
# describe the same task (see make_data_set() for why it is used).
#
# Each input is a random sequence of shape (NUM_TIMESTEPS,
# NUM_INPUT_FEATURES), drawn uniformly from [-1, 1). Each target has shape
# (units,), the shape of the models' output when return_state is False, and
# is computed from its input as
#   target = tanh(mean over time of (input @ target_projection))
# so it depends on the whole input sequence. Targets lie inside (-1, 1), the
# output range of a tanh GRU, but averaging over NUM_TIMESTEPS steps shrinks
# them: with the default settings their standard deviation is about 0.14 and
# none exceeds about 0.6 in magnitude. All three sets come from the same
# distribution.
# ==============================================================================

rng = np.random.default_rng(RNG_SEED)

target_projection = rng.normal(
  scale=1.0 / np.sqrt(NUM_INPUT_FEATURES),
  size=(NUM_INPUT_FEATURES, GRU_LAYER_PARAMS["units"]),
).astype(np.float32)

x_train, y_train = make_data_set(rng, target_projection, NUM_TRAIN_SAMPLES)
x_validation, y_validation = make_data_set(
  rng, target_projection, NUM_VALIDATION_SAMPLES
)
x_test, y_test = make_data_set(rng, target_projection, NUM_TEST_SAMPLES)

print(f"training data:   inputs {x_train.shape}, targets {y_train.shape}")
print(
  f"validation data: inputs {x_validation.shape}, targets {y_validation.shape}"
)
print(f"test data:       inputs {x_test.shape}, targets {y_test.shape}")


# ==============================================================================
# Section 7: Train the CustomGRU model
#
# Trains the CustomGRU model from Section 4 on the Section 6 data with
# train_model() (Section 2): Adam optimizer (LEARNING_RATE), mean squared
# error loss and a mean absolute error metric, NUM_EPOCHS epochs in batches of
# KERAS_BATCH_SIZE, with the Keras random seed reset to RNG_SEED and any
# stateful GRU state reset to zeros first.
# ==============================================================================

custom_gru_history = train_model(
  custom_gru_model, x_train, y_train, x_validation, y_validation
)


# ==============================================================================
# Section 8: Train the keras.layers.GRU model
#
# Trains the keras.layers.GRU model from Section 5 with train_model()
# (Section 2), so it uses the same optimizer, loss, data and training settings
# as the CustomGRU model.
# ==============================================================================

keras_gru_history = train_model(
  keras_gru_model, x_train, y_train, x_validation, y_validation
)


# ==============================================================================
# Section 9: Compare the trained models on the test data
#
# Runs both trained models on the same test data (Section 6) and reports:
#   - each model's error against the test targets: the maximum and mean
#     absolute error over all test outputs;
#   - the difference between the two models' errors, which equals the
#     difference between their outputs, (custom - target) - (keras - target):
#     its maximum and mean absolute value over all test outputs.
#
# Any stateful GRU state is reset to zeros before each model's predictions,
# so both models (and the TFLite and TFLM runs of Sections 15 to 22, which
# start from zero state) process the test samples in order from the same
# state.
# ==============================================================================

reset_gru_states(custom_gru_model)
custom_gru_predictions = custom_gru_model.predict(
  x_test, batch_size=KERAS_BATCH_SIZE, verbose=0
)
reset_gru_states(keras_gru_model)
keras_gru_predictions = keras_gru_model.predict(
  x_test, batch_size=KERAS_BATCH_SIZE, verbose=0
)

custom_gru_errors = np.abs(custom_gru_predictions - y_test)
keras_gru_errors = np.abs(keras_gru_predictions - y_test)
model_differences = np.abs(custom_gru_predictions - keras_gru_predictions)

print(f"Test data: {x_test.shape[0]} samples, {y_test.size} output values")
print(f"{'':28}{'max':>14}{'mean':>14}")
for label, values in (
  ("custom_gru_model error", custom_gru_errors),
  ("keras_gru_model error", keras_gru_errors),
  ("difference between models", model_differences),
):
  print(f"{label:28}{values.max():14.6e}{values.mean():14.6e}")


# ==============================================================================
# Section 10: Save both trained models and convert them to TFLite
#
# Saves each trained model with model.save() to its fixed file in /tmp
# (CUSTOM_GRU_MODEL_FILE, KERAS_GRU_MODEL_FILE), then loads the model back
# from that file and converts the loaded model to TFLite flatbuffers (float32,
# builtin TFLite operations only, the models' fixed MODEL_BATCH_SIZE input
# batch size) in two ways, with save_and_convert() (Section 2):
#   - convert_to_tflite() traces the model as a tf.function and converts it
#     with tf.lite.TFLiteConverter.from_concrete_functions(). Its results,
#     custom_gru_tflite and keras_gru_tflite, are analyzed in Sections 11 and
#     12, run with TFLite in Sections 15 and 16 and run with TFLM in Sections
#     19 and 20.
#   - convert_keras_model_to_tflite() converts the model with the converter's
#     Keras entry point, tf.lite.TFLiteConverter.from_keras_model(). Its
#     results, custom_gru_keras_tflite and keras_gru_keras_tflite, are
#     analyzed in Sections 13 and 14, run with TFLite in Sections 17 and 18
#     and run with TFLM in Sections 21 and 22.
# ==============================================================================

custom_gru_tflite, custom_gru_keras_tflite = save_and_convert(
  custom_gru_model, CUSTOM_GRU_MODEL_FILE
)
keras_gru_tflite, keras_gru_keras_tflite = save_and_convert(
  keras_gru_model, KERAS_GRU_MODEL_FILE
)


# ==============================================================================
# Section 11: Analyze the converted CustomGRU model
#
# Prints the structure of the CustomGRU model converted with
# from_concrete_functions(), custom_gru_tflite (Section 10), with
# tf.lite.experimental.Analyzer: its subgraphs (the main graph plus a
# condition and a body subgraph for each GRU layer's WHILE loop), the TFLite
# operations in each subgraph with their input and output tensors, and the
# model's tensor and buffer sizes.
# ==============================================================================

tf.lite.experimental.Analyzer.analyze(model_content=custom_gru_tflite)


# ==============================================================================
# Section 12: Analyze the converted keras.layers.GRU model
#
# Prints the structure of the keras.layers.GRU model converted with
# from_concrete_functions(), keras_gru_tflite (Section 10), with
# tf.lite.experimental.Analyzer, in the same form as Section 11.
# ==============================================================================

tf.lite.experimental.Analyzer.analyze(model_content=keras_gru_tflite)


# ==============================================================================
# Section 13: Analyze the from_keras_model() CustomGRU model
#
# Prints the structure of the CustomGRU model converted with
# tf.lite.TFLiteConverter.from_keras_model(), custom_gru_keras_tflite
# (Section 10), with tf.lite.experimental.Analyzer, in the same form as
# Section 11.
# ==============================================================================

tf.lite.experimental.Analyzer.analyze(model_content=custom_gru_keras_tflite)


# ==============================================================================
# Section 14: Analyze the from_keras_model() keras.layers.GRU model
#
# Prints the structure of the keras.layers.GRU model converted with
# tf.lite.TFLiteConverter.from_keras_model(), keras_gru_keras_tflite
# (Section 10), with tf.lite.experimental.Analyzer, in the same form as
# Section 11.
# ==============================================================================

tf.lite.experimental.Analyzer.analyze(model_content=keras_gru_keras_tflite)


# ==============================================================================
# Section 15: Run the CustomGRU model with the TFLite interpreter
#
# Runs the CustomGRU model converted with from_concrete_functions(),
# custom_gru_tflite (Section 10), on the test data x_test (Section 6) with
# run_with_tflite() (Section 2), and reports with print_interpreter_comparison()
# (Section 2) the maximum and mean absolute difference between the TFLite
# outputs and the CustomGRU model's own Keras predictions for x_test,
# custom_gru_predictions (Section 9).
#
# When the CustomGRU model has fused layers (FUSED, Section 1), the converted
# model contains "tflm.gru" custom operations, which run with the kernel from
# the TFLM_OPS_PLUGIN library (Section 1).
# ==============================================================================

custom_gru_tflite_outputs = run_with_tflite(custom_gru_tflite, x_test)
print_interpreter_comparison(
  interpreter_name="TFLite",
  tflite_model_name="custom_gru_tflite",
  input_data_name="x_test",
  interpreter_outputs=custom_gru_tflite_outputs,
  predictions_name="custom_gru_predictions",
  predictions=custom_gru_predictions,
)


# ==============================================================================
# Section 16: Run the keras.layers.GRU model with the TFLite interpreter
#
# Runs the keras.layers.GRU model converted with from_concrete_functions(),
# keras_gru_tflite (Section 10), on the test data x_test with the TFLite
# interpreter, using the helpers from Section 2, and reports the maximum and
# mean absolute difference between the TFLite outputs and the
# keras.layers.GRU model's own Keras predictions for x_test,
# keras_gru_predictions (Section 9).
# ==============================================================================

keras_gru_tflite_outputs = run_with_tflite(keras_gru_tflite, x_test)
print_interpreter_comparison(
  interpreter_name="TFLite",
  tflite_model_name="keras_gru_tflite",
  input_data_name="x_test",
  interpreter_outputs=keras_gru_tflite_outputs,
  predictions_name="keras_gru_predictions",
  predictions=keras_gru_predictions,
)


# ==============================================================================
# Section 17: Run the from_keras_model() CustomGRU model with TFLite
#
# Runs the CustomGRU model converted with tf.lite.TFLiteConverter.
# from_keras_model(), custom_gru_keras_tflite (Section 10), on the test data
# x_test with the TFLite interpreter, using the helpers from Section 2, and
# reports the maximum and mean absolute difference between the TFLite outputs
# and the CustomGRU model's own Keras predictions for x_test,
# custom_gru_predictions (Section 9).
#
# Fused layers run with the TFLM_OPS_PLUGIN kernel, as in Section 15.
# ==============================================================================

custom_gru_keras_tflite_outputs = run_with_tflite(
  custom_gru_keras_tflite, x_test
)
print_interpreter_comparison(
  interpreter_name="TFLite",
  tflite_model_name="custom_gru_keras_tflite",
  input_data_name="x_test",
  interpreter_outputs=custom_gru_keras_tflite_outputs,
  predictions_name="custom_gru_predictions",
  predictions=custom_gru_predictions,
)


# ==============================================================================
# Section 18: Run the from_keras_model() keras.layers.GRU model with TFLite
#
# Runs the keras.layers.GRU model converted with tf.lite.TFLiteConverter.
# from_keras_model(), keras_gru_keras_tflite (Section 10), on the test data
# x_test with the TFLite interpreter, using the helpers from Section 2, and
# reports the maximum and mean absolute difference between the TFLite outputs
# and the keras.layers.GRU model's own Keras predictions for x_test,
# keras_gru_predictions (Section 9).
# ==============================================================================

keras_gru_keras_tflite_outputs = run_with_tflite(keras_gru_keras_tflite, x_test)
print_interpreter_comparison(
  interpreter_name="TFLite",
  tflite_model_name="keras_gru_keras_tflite",
  input_data_name="x_test",
  interpreter_outputs=keras_gru_keras_tflite_outputs,
  predictions_name="keras_gru_predictions",
  predictions=keras_gru_predictions,
)


# ==============================================================================
# Section 19: Run the CustomGRU model with the TFLM interpreter
#
# Runs the CustomGRU model converted with from_concrete_functions(),
# custom_gru_tflite (Section 10), on the test data x_test (Section 6) with
# run_with_tflm() (Section 2), and reports with print_interpreter_comparison()
# (Section 2) the maximum and mean absolute difference between the TFLM
# outputs and the CustomGRU model's own Keras predictions for x_test,
# custom_gru_predictions (Section 9).
#
# When the CustomGRU model has fused layers (FUSED, Section 1), the converted
# model contains "tflm.gru" custom operations, which run with TFLM's own GRU
# kernel (tensorflow/lite/micro/kernels/gru.cc).
# ==============================================================================

custom_gru_tflm_outputs = run_with_tflm(custom_gru_tflite, x_test)
print_interpreter_comparison(
  interpreter_name="TFLM",
  tflite_model_name="custom_gru_tflite",
  input_data_name="x_test",
  interpreter_outputs=custom_gru_tflm_outputs,
  predictions_name="custom_gru_predictions",
  predictions=custom_gru_predictions,
)


# ==============================================================================
# Section 20: Run the keras.layers.GRU model with the TFLM interpreter
#
# Runs the keras.layers.GRU model converted with from_concrete_functions(),
# keras_gru_tflite (Section 10), on the test data x_test with the TFLM
# interpreter, using the helpers from Section 2, and reports the maximum and
# mean absolute difference between the TFLM outputs and the keras.layers.GRU
# model's own Keras predictions for x_test, keras_gru_predictions (Section 9).
# ==============================================================================

keras_gru_tflm_outputs = run_with_tflm(keras_gru_tflite, x_test)
print_interpreter_comparison(
  interpreter_name="TFLM",
  tflite_model_name="keras_gru_tflite",
  input_data_name="x_test",
  interpreter_outputs=keras_gru_tflm_outputs,
  predictions_name="keras_gru_predictions",
  predictions=keras_gru_predictions,
)


# ==============================================================================
# Section 21: Run the from_keras_model() CustomGRU model with TFLM
#
# Runs the CustomGRU model converted with tf.lite.TFLiteConverter.
# from_keras_model(), custom_gru_keras_tflite (Section 10), on the test data
# x_test with the TFLM interpreter, using the helpers from Section 2, and
# reports the maximum and mean absolute difference between the TFLM outputs
# and the CustomGRU model's own Keras predictions for x_test,
# custom_gru_predictions (Section 9).
#
# Fused layers run with TFLM's own GRU kernel, as in Section 19.
# ==============================================================================

custom_gru_keras_tflm_outputs = run_with_tflm(custom_gru_keras_tflite, x_test)
print_interpreter_comparison(
  interpreter_name="TFLM",
  tflite_model_name="custom_gru_keras_tflite",
  input_data_name="x_test",
  interpreter_outputs=custom_gru_keras_tflm_outputs,
  predictions_name="custom_gru_predictions",
  predictions=custom_gru_predictions,
)


# ==============================================================================
# Section 22: Run the from_keras_model() keras.layers.GRU model with TFLM
#
# Runs the keras.layers.GRU model converted with tf.lite.TFLiteConverter.
# from_keras_model(), keras_gru_keras_tflite (Section 10), on the test data
# x_test with the TFLM interpreter, using the helpers from Section 2, and
# reports the maximum and mean absolute difference between the TFLM outputs
# and the keras.layers.GRU model's own Keras predictions for x_test,
# keras_gru_predictions (Section 9).
# ==============================================================================

keras_gru_keras_tflm_outputs = run_with_tflm(keras_gru_keras_tflite, x_test)
print_interpreter_comparison(
  interpreter_name="TFLM",
  tflite_model_name="keras_gru_keras_tflite",
  input_data_name="x_test",
  interpreter_outputs=keras_gru_keras_tflm_outputs,
  predictions_name="keras_gru_predictions",
  predictions=keras_gru_predictions,
)
