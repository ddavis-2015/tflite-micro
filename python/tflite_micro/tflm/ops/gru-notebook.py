# ==============================================================================
# Section 1: Imports and global settings
#
# Imports the modules used by the script and defines the global settings
# shared by the sections below.
# ==============================================================================

import sys

import keras
import numpy as np
import tensorflow as tf
from ai_edge_litert.interpreter import InterpreterWithCustomOps
from litert_quantizer.calibrator import CalibrationInterpreter, CalibrationMode
from litert_quantizer.quantizer import Quantizer
from litert_quantizer.utils.qsv_utils import min_max_update
from tflite_micro.python.tflite_micro import runtime as tflm_runtime
from tflite_micro.python.tflite_micro.tflm.ops import (
  build_test_models,
  gru_litert_quantizer,
  gru_quant_test,
)
from tflite_micro.python.tflite_micro.tflm.ops.gru import (
  TFLM_OPS_REGISTERER as GRU_REGISTRATION,
  CustomGRU,
)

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

# Fixed files in /tmp that the converted TFLite models are saved to (Section
# 10), one per model and conversion, named after the variable that holds the
# converted model (custom_gru_concrete_tflite is saved to
# custom_gru_concrete.tflite, and so on). The Analyzer runs (Sections 11 to 14)
# analyze these files.
CUSTOM_GRU_CONCRETE_TFLITE_FILE = "/tmp/custom_gru_concrete.tflite"
CUSTOM_GRU_KERAS_TFLITE_FILE = "/tmp/custom_gru_keras.tflite"
KERAS_GRU_CONCRETE_TFLITE_FILE = "/tmp/keras_gru_concrete.tflite"
KERAS_GRU_KERAS_TFLITE_FILE = "/tmp/keras_gru_keras.tflite"

# Fixed files in /tmp that the int8 versions of the four converted models are
# saved to (Sections 25 to 27), also named after the variables that hold them.
# There are two of each CustomGRU model: "litert" in the name means that it was
# quantized with the LiteRT quantizer.
CUSTOM_GRU_CONCRETE_INT8_TFLITE_FILE = "/tmp/custom_gru_concrete_int8.tflite"
CUSTOM_GRU_KERAS_INT8_TFLITE_FILE = "/tmp/custom_gru_keras_int8.tflite"
CUSTOM_GRU_CONCRETE_LITERT_INT8_TFLITE_FILE = (
  "/tmp/custom_gru_concrete_litert_int8.tflite"
)
CUSTOM_GRU_KERAS_LITERT_INT8_TFLITE_FILE = (
  "/tmp/custom_gru_keras_litert_int8.tflite"
)
KERAS_GRU_CONCRETE_INT8_TFLITE_FILE = "/tmp/keras_gru_concrete_int8.tflite"
KERAS_GRU_KERAS_INT8_TFLITE_FILE = "/tmp/keras_gru_keras_int8.tflite"

# Number of training samples used to find the range of values that the int8
# scales of the quantized models must cover (Sections 25 to 27).
NUM_CALIBRATION_SAMPLES = 256

# How the LiteRT quantizer turns a float32 operation into an int8 one, as an
# "op_config" of its recipe format: activations are int8 with a scale and zero
# point, weights are int8 with a scale only, and there is one of each for a
# whole tensor. Both are fixed in the model, so the operation computes with
# integers only.
INT8_OP_CONFIG = {
  "activation_tensor_config": {
    "num_bits": 8,
    "symmetric": False,
    "granularity": "TENSORWISE",
    "dtype": "INT",
  },
  "weight_tensor_config": {
    "num_bits": 8,
    "symmetric": True,
    "granularity": "TENSORWISE",
    "dtype": "INT",
  },
  "compute_precision": "INTEGER",
  "explicit_dequantize": False,
}

# The LiteRT quantizer's recipe for the keras.layers.GRU models (Section 25).
#
# Each converted keras.layers.GRU layer is a WHILE operation, whose loop body
# computes one time step. The quantizer does not know WHILE, so it leaves the
# operation's inputs and outputs float32: the hidden state, the input sequence
# and the output sequence. The body's own inputs and outputs are the same
# values, so they must stay float32 too, or the model would be invalid. The
# recipe therefore quantizes only the operations inside the body that compute
# the GRU, and the quantizer adds the conversions to and from float32 around
# them. A recipe that quantizes everything, like the quantizer's own
# static_wi8_ai8, does not work for these models.
#
# Each rule applies to the operations whose output tensor names match "regex".
# "INPUT" and "OUTPUT" stand for the inputs and outputs of a graph: the model or
# a loop body. If several rules match, the last one counts. Operations that no
# rule matches stay float32.
KERAS_GRU_INT8_RECIPE = [
  # The GRU computation in the loop bodies.
  {
    "regex": "/while/gru_cell/",
    "operation": "*",
    "algorithm_key": "min_max_uniform_quantize",
    "op_config": INT8_OP_CONFIG,
  },
  # The inputs and outputs of the loop bodies. The outputs match the rule above
  # as well, because one of them is the hidden state that the GRU computes.
  {
    "regex": "while_body_arg",
    "operation": "INPUT",
    "algorithm_key": "no_quantize",
  },
  {
    "regex": "while_body_arg",
    "operation": "OUTPUT",
    "algorithm_key": "no_quantize",
  },
  # The input and output of the model.
  {
    "regex": "^serving_default_",
    "operation": "INPUT",
    "algorithm_key": "min_max_uniform_quantize",
    "op_config": INT8_OP_CONFIG,
  },
  {
    "regex": "^StatefulPartitionedCall",
    "operation": "OUTPUT",
    "algorithm_key": "min_max_uniform_quantize",
    "op_config": INT8_OP_CONFIG,
  },
]

# The LiteRT quantizer's recipe for the CustomGRU models (Section 27), in the
# same format. These models have no loops, so everything is quantized: the
# "tflm.gru" operations, and the input and output of the model.
#
# "skip_checks" is needed because INT8_OP_CONFIG is not in the quantizer's list
# of what custom operations support, so it would refuse the rule. It is right
# for "tflm.gru" because gru_litert_quantizer.py tells the quantizer which scale
# each of the operation's tensors gets.
CUSTOM_GRU_INT8_RECIPE = [
  {
    "regex": ".*",
    "operation": "CUSTOM_OP",
    "algorithm_key": "min_max_uniform_quantize",
    "op_config": {**INT8_OP_CONFIG, "skip_checks": True},
  },
  {
    "regex": ".*",
    "operation": "INPUT",
    "algorithm_key": "min_max_uniform_quantize",
    "op_config": INT8_OP_CONFIG,
  },
  {
    "regex": ".*",
    "operation": "OUTPUT",
    "algorithm_key": "min_max_uniform_quantize",
    "op_config": INT8_OP_CONFIG,
  },
]

# Passed as fused= to the CustomGRU layers of the example model (Section 4),
# the only place it is read. When True, the part of each CustomGRU layer that
# loops over the time steps (gru.py, Section 3) is wrapped in a tf.function
# marked with experimental_implements as the fusable operation "tflm.gru", so
# the TFLite converter can replace it with a single "tflm.gru" custom
# operation.
# A model converted with fused layers needs a "tflm.gru" kernel to run: the
# LiteRT runs (Sections 15 and 17) get it from the kernel plugin library that
# importing gru.py loads, and the TFLM runs (Sections 19 and 21) from TFLM's
# own GRU kernel (tensorflow/lite/micro/kernels/gru.cc), which the TFLM Python
# interpreter registers.
# FUSED must be True for Sections 26 and 27, which quantize "tflm.gru"
# operations.
FUSED = True

# Parameters given to every GRU layer of the example models. These are the
# keras.layers.GRU defaults, spelled out so they are easy to change. Each
# layer's return_sequences is set by the model builder instead: every layer
# except the last returns the full sequence, so the next layer can use it.
# Fused CustomGRU layers (FUSED, above) support only the linear, relu, sigmoid
# and tanh activations.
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
#   - save_and_convert(): saves a model to a file, loads it back, converts it
#     both ways and saves both converted models to files (Section 10).
#   - run_in_batches(): runs the samples of a data set in batches of a
#     model's fixed batch size, for run_with_litert() and run_with_tflm().
#   - quantize_to_int8() and dequantize_from_int8(): convert the inputs and
#     outputs of int8 models, for run_with_litert() and run_with_tflm().
#   - run_with_litert(): runs a converted model with the LiteRT interpreter
#     (Sections 15 to 18 and 28).
#   - run_with_tflm(): runs a converted model with the TFLM interpreter
#     (Sections 19 to 22 and 29).
#   - quantize_with_litert_quantizer(): quantizes a converted model to int8 with
#     the LiteRT quantizer (Section 25).
#   - quantize_custom_gru_with_litert_quantizer(): does the same for a model of
#     "tflm.gru" operations (Section 27).
#   - save_tflite_model(): saves a converted model to a file.
#   - print_interpreter_comparison_header() and
#     print_interpreter_comparison(): print the column headings and one row
#     of a table of the differences between an interpreter's outputs and
#     Keras predictions (Sections 15 to 22, 28 and 29).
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
    [concrete_fn], trackable_obj=variables_module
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


def save_and_convert(model, model_file, tflite_file, keras_tflite_file):
  """Saves model to model_file, loads it back and converts it two ways.

  Args:
    model: the trained Keras model.
    model_file: the .keras file to save the model to and load it from.
    tflite_file: the file to save the from_concrete_functions() conversion to.
    keras_tflite_file: the file to save the from_keras_model() conversion to.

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
  for converted_model, converted_file in (
    (tflite_model, tflite_file),
    (keras_tflite_model, keras_tflite_file),
  ):
    save_tflite_model(model.name, converted_model, converted_file)
  return tflite_model, keras_tflite_model


def save_tflite_model(name, tflite_model, tflite_file):
  """Saves a TFLite flatbuffer to a file and prints where.

  Args:
    name: the name to print for the model.
    tflite_model: the TFLite flatbuffer, as bytes.
    tflite_file: the file to save it to.
  """
  with open(tflite_file, "wb") as f:
    f.write(tflite_model)
  print(f"{name}: saved converted model to {tflite_file}")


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


def quantize_to_int8(values, scale, zero_point):
  """Returns float32 values as int8, with the given scale and zero point."""
  quantized = np.round(values / scale) + zero_point
  return np.clip(quantized, -128, 127).astype(np.int8)


def dequantize_from_int8(values, scale, zero_point):
  """Returns int8 values, with the given scale and zero point, as float32."""
  return ((values.astype(np.float32) - zero_point) * scale).astype(np.float32)


def run_with_litert(tflite_model, inputs):
  """Runs tflite_model on inputs with the LiteRT interpreter.

  The interpreter is LiteRT's (ai_edge_litert, pinned to 2.5.0 in
  gru_notebook_requirements.in), created as InterpreterWithCustomOps with the
  GRU_REGISTRATION function of the kernel plugin library that importing gru.py
  loads, so it can also run models with "tflm.gru" custom operations.

  The inputs and outputs of this function are always float32. If the model's
  input or output is int8, they are converted with the scale and zero point that
  the interpreter reports for it.

  Args:
    tflite_model: a TFLite flatbuffer, as bytes.
    inputs: the samples to run, as for run_in_batches().

  Returns:
    The model's outputs for all samples, stacked into one numpy array.
  """
  interpreter = InterpreterWithCustomOps(
    model_content=tflite_model, custom_op_registerers=[GRU_REGISTRATION]
  )
  interpreter.allocate_tensors()
  input_details = interpreter.get_input_details()[0]
  output_details = interpreter.get_output_details()[0]

  def run_batch(batch):
    if input_details["dtype"] == np.int8:
      batch = quantize_to_int8(batch, *input_details["quantization"])
    interpreter.set_tensor(input_details["index"], batch)
    interpreter.invoke()
    outputs = interpreter.get_tensor(output_details["index"])
    if output_details["dtype"] == np.int8:
      outputs = dequantize_from_int8(outputs, *output_details["quantization"])
    return outputs

  return run_in_batches(run_batch, input_details["shape"][0], inputs)


def run_with_tflm(tflite_model_name, tflite_model, inputs):
  """Runs tflite_model on inputs with the TFLM interpreter.

  The interpreter is TFLM's Python interpreter (python/tflite_micro/
  runtime.py), whose op resolver has TFLM's "tflm.gru" kernel, so it can also
  run models with "tflm.gru" custom operations. Its tensor arena has the
  runtime's default size, 10 times the model size.

  The inputs and outputs of this function are always float32. If the model's
  input or output is int8, they are converted with the scale and zero point that
  the interpreter reports for it.

  After the run, prints how much of the arena the interpreter used to stderr,
  after a line with the model's name. "Tail" is the memory that is in use for as
  long as the interpreter exists, such as the kernels' data, and "head" is the
  memory for tensors and scratch buffers that is reused from one operation to
  the next. The sizes are those of this 64-bit build, whose pointers are larger
  than a microcontroller's, and include the memory for recording them.

  Args:
    tflite_model_name: the name to print for the model.
    tflite_model: a TFLite flatbuffer, as bytes.
    inputs: the samples to run, as for run_in_batches().

  Returns:
    The model's outputs for all samples, stacked into one numpy array.
  """
  interpreter = tflm_runtime.Interpreter.from_bytes(tflite_model)
  input_details = interpreter.get_input_details(0)
  output_details = interpreter.get_output_details(0)

  def get_quantization(details):
    parameters = details["quantization_parameters"]
    return parameters["scales"][0], parameters["zero_points"][0]

  def run_batch(batch):
    if input_details["dtype"] == np.int8:
      batch = quantize_to_int8(batch, *get_quantization(input_details))
    interpreter.set_input(batch, 0)
    interpreter.invoke()
    outputs = interpreter.get_output(0)
    if output_details["dtype"] == np.int8:
      outputs = dequantize_from_int8(outputs, *get_quantization(output_details))
    return outputs

  outputs = run_in_batches(run_batch, input_details["shape"][0], inputs)
  print(
    f"TFLM arena use of {tflite_model_name}:",
    file=sys.stderr,
    flush=True,
  )
  interpreter.print_allocations()
  return outputs


def quantize_with_litert_quantizer(tflite_model, recipe, calibration_inputs):
  """Quantizes a converted float32 model to int8 with the LiteRT quantizer.

  The quantizer is the litert-quantizer package. It first runs the float32 model
  on calibration_inputs to find the smallest and largest value of every tensor,
  which give the int8 scales and zero points.
  Two of the settings for that are not the defaults:
    - CALIBRATION_PROFILER_BASED: the default mode does not record the tensors
      in the bodies of WHILE loops, which hold all of a GRU's computation. This
      mode records them, for every time step.
    - min_max_update: keeps the smallest and largest value over all samples. The
      default is a moving average, which depends on the order of the samples
      and mostly reflects the last few dozen.

  Args:
    tflite_model: a float32 TFLite flatbuffer, as bytes.
    recipe: the quantizer's recipe, which says what to quantize and how.
    calibration_inputs: the samples to run, as for run_in_batches().

  Returns:
    The quantized TFLite flatbuffer, as bytes.
  """
  calibrator = CalibrationInterpreter(
    tflite_model,
    mode=CalibrationMode.CALIBRATION_PROFILER_BASED,
    qsv_update_func=min_max_update,
    quantization_recipe=recipe,
  )
  run_model = calibrator.get_signature_runner()
  ((input_name, input_details),) = run_model.get_input_details().items()

  def run_batch(batch):
    (outputs,) = run_model(**{input_name: batch}).values()
    return outputs

  run_in_batches(run_batch, input_details["shape"][0], calibration_inputs)
  result = Quantizer(tflite_model, recipe).quantize(
    calibrator.get_calibration_results(), enable_progress_report=False
  )
  return bytes(result.quantized_model)


def quantize_custom_gru_with_litert_quantizer(tflite_model, calibration_inputs):
  """Quantizes a converted CustomGRU model to int8 with the LiteRT quantizer.

  Calls quantize_with_litert_quantizer() with CUSTOM_GRU_INT8_RECIPE, while the
  interpreters that the quantizer creates can run "tflm.gru" operations.

  Args:
    tflite_model: a float32 TFLite flatbuffer, as bytes, whose operations are
      all "tflm.gru".
    calibration_inputs: the samples to run, as for run_in_batches().

  Returns:
    The quantized TFLite flatbuffer, as bytes.
  """
  with gru_litert_quantizer.interpreter_with_tflm_gru():
    return quantize_with_litert_quantizer(
      tflite_model, CUSTOM_GRU_INT8_RECIPE, calibration_inputs
    )


def format_comparison_row(
  interpreter, model, input_data, predictions, outputs, max_diff, mean_diff
):
  """Formats one row of the interpreter comparison table as aligned columns.

  The text columns are left-aligned and the numeric columns right-aligned, in
  widths that fit the names used in Sections 15 to 22, 28 and 29.
  """
  return (
    f"{interpreter:<13}{model:<40}{input_data:<8}{predictions:<24}"
    f"{outputs:>8}{max_diff:>14}{mean_diff:>14}"
  )


def print_interpreter_comparison_header():
  """Prints the column headings of the interpreter comparison table.

  The columns are: the interpreter, the converted model it ran, the input
  data, the Keras predictions compared against, the number of outputs
  compared, and the maximum and mean absolute difference between the
  interpreter's outputs and the predictions.
  """
  print(
    format_comparison_row(
      "interpreter",
      "model",
      "input",
      "compared with",
      "outputs",
      "max |diff|",
      "mean |diff|",
    )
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

  Prints one row of the table whose column headings
  print_interpreter_comparison_header() prints.

  Args:
    interpreter_name: name of the interpreter that ran the converted model,
      "LiteRT" or "TFLM".
    tflite_model_name: name of the converted model that the interpreter ran,
      e.g. "custom_gru_concrete_tflite".
    input_data_name: name of the input data it ran on, e.g. "x_test".
    interpreter_outputs: the interpreter's outputs.
    predictions_name: name of the Keras predictions compared against, e.g.
      "custom_gru_predictions".
    predictions: the Keras predictions, for the same input data.
  """
  differences = np.abs(interpreter_outputs - predictions)
  print(
    format_comparison_row(
      interpreter_name,
      tflite_model_name,
      input_data_name,
      predictions_name,
      f"{differences.size}",
      f"{differences.max():.6e}",
      f"{differences.mean():.6e}",
    )
  )


# ==============================================================================
# Section 3: CustomGRU layer
#
# CustomGRU, the GRU layer of the CustomGRU example model (Section 4), is
# defined in gru.py, next to this script, and imported in Section 1. It
# re-implements keras.layers.GRU with standard TensorFlow operations and the
# same weight layout. With fused=True (FUSED, Section 1), its loop over the
# time steps is wrapped as the fusable "tflm.gru" operation, whose six inputs
# are the input sequence, initial hidden state, kernel, recurrent kernel,
# input bias and recurrent bias. The gru.py module docstring describes the
# layer in detail.
# ==============================================================================


# ==============================================================================
# Section 4: Example model built from CustomGRU layers
#
# Builds the example model from CustomGRU layers with build_gru_model()
# (Section 2): NUM_GRU_LAYERS stacked layers configured with
# GRU_LAYER_PARAMS, plus fused=FUSED, with input shape (MODEL_BATCH_SIZE,
# NUM_TIMESTEPS, NUM_INPUT_FEATURES). The two example models (Sections 4 and
# 5) are the only models the script trains; the small models of Section 23 are
# only for testing the int8 kernels.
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
# so both models (and the LiteRT and TFLM runs of Sections 15 to 22, which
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
#   - convert_to_tflite() traces the model as a tf.function and converts it with
#     tf.lite.TFLiteConverter.from_concrete_functions(). Its results,
#     custom_gru_concrete_tflite and keras_gru_concrete_tflite, are analyzed in
#     Sections 11 and 12, run with LiteRT in Sections 15 and 16 and run with
#     TFLM in Sections 19 and 20.
#   - convert_keras_model_to_tflite() converts the model with the converter's
#     Keras entry point, tf.lite.TFLiteConverter.from_keras_model(). Its
#     results, custom_gru_keras_tflite and keras_gru_keras_tflite, are
#     analyzed in Sections 13 and 14, run with LiteRT in Sections 17 and 18
#     and run with TFLM in Sections 21 and 22.
# Each converted model is also saved to its own fixed file in /tmp
# (CUSTOM_GRU_CONCRETE_TFLITE_FILE, CUSTOM_GRU_KERAS_TFLITE_FILE,
# KERAS_GRU_CONCRETE_TFLITE_FILE, KERAS_GRU_KERAS_TFLITE_FILE), which the
# Analyzer runs read.
# ==============================================================================

custom_gru_concrete_tflite, custom_gru_keras_tflite = save_and_convert(
  custom_gru_model,
  CUSTOM_GRU_MODEL_FILE,
  CUSTOM_GRU_CONCRETE_TFLITE_FILE,
  CUSTOM_GRU_KERAS_TFLITE_FILE,
)
keras_gru_concrete_tflite, keras_gru_keras_tflite = save_and_convert(
  keras_gru_model,
  KERAS_GRU_MODEL_FILE,
  KERAS_GRU_CONCRETE_TFLITE_FILE,
  KERAS_GRU_KERAS_TFLITE_FILE,
)


# ==============================================================================
# Section 11: Analyze the converted CustomGRU model
#
# Prints the name of the file that the CustomGRU model converted with
# from_concrete_functions(), custom_gru_concrete_tflite, was saved to
# (CUSTOM_GRU_CONCRETE_TFLITE_FILE, Section 10), then the structure of the model
# in that file, with tf.lite.experimental.Analyzer: its subgraphs (the main
# graph plus a condition and a body subgraph for each GRU layer's WHILE loop, or
# a single subgraph when the layers are fused), the TFLite operations in each
# subgraph with their input and output tensors, and the model's tensor and
# buffer sizes.
# ==============================================================================

print(f"Analyzing {CUSTOM_GRU_CONCRETE_TFLITE_FILE}")
tf.lite.experimental.Analyzer.analyze(
  model_path=CUSTOM_GRU_CONCRETE_TFLITE_FILE
)


# ==============================================================================
# Section 12: Analyze the converted keras.layers.GRU model
#
# Prints the name of the file that the keras.layers.GRU model converted with
# from_concrete_functions(), keras_gru_concrete_tflite, was saved to
# (KERAS_GRU_CONCRETE_TFLITE_FILE, Section 10), then the structure of the model
# in that file, with tf.lite.experimental.Analyzer, in the same form as Section
# 11.
# ==============================================================================

print(f"Analyzing {KERAS_GRU_CONCRETE_TFLITE_FILE}")
tf.lite.experimental.Analyzer.analyze(model_path=KERAS_GRU_CONCRETE_TFLITE_FILE)


# ==============================================================================
# Section 13: Analyze the from_keras_model() CustomGRU model
#
# Prints the name of the file that the CustomGRU model converted with
# tf.lite.TFLiteConverter.from_keras_model(), custom_gru_keras_tflite, was
# saved to (CUSTOM_GRU_KERAS_TFLITE_FILE, Section 10), then the structure of
# the model in that file, with tf.lite.experimental.Analyzer, in the same form
# as Section 11.
# ==============================================================================

print(f"Analyzing {CUSTOM_GRU_KERAS_TFLITE_FILE}")
tf.lite.experimental.Analyzer.analyze(model_path=CUSTOM_GRU_KERAS_TFLITE_FILE)


# ==============================================================================
# Section 14: Analyze the from_keras_model() keras.layers.GRU model
#
# Prints the name of the file that the keras.layers.GRU model converted with
# tf.lite.TFLiteConverter.from_keras_model(), keras_gru_keras_tflite, was
# saved to (KERAS_GRU_KERAS_TFLITE_FILE, Section 10), then the structure of
# the model in that file, with tf.lite.experimental.Analyzer, in the same form
# as Section 11.
# ==============================================================================

print(f"Analyzing {KERAS_GRU_KERAS_TFLITE_FILE}")
tf.lite.experimental.Analyzer.analyze(model_path=KERAS_GRU_KERAS_TFLITE_FILE)


# ==============================================================================
# Section 15: Run the CustomGRU model with the LiteRT interpreter
#
# Runs the CustomGRU model converted with from_concrete_functions(),
# custom_gru_concrete_tflite (Section 10), on the test data x_test (Section 6)
# with run_with_litert() (Section 2), and reports with
# print_interpreter_comparison() (Section 2) the maximum and mean absolute
# difference between the LiteRT outputs and the CustomGRU model's own Keras
# predictions for x_test, custom_gru_predictions (Section 9). The column
# headings printed first, with print_interpreter_comparison_header() (Section
# 2), head the table of the LiteRT runs that Sections 16 to 18 add rows to.
#
# When the CustomGRU model has fused layers (FUSED, Section 1), the converted
# model contains "tflm.gru" custom operations, which run with the kernel from
# the plugin library loaded by gru.py (Section 1).
# ==============================================================================

custom_gru_concrete_litert_outputs = run_with_litert(
  custom_gru_concrete_tflite, x_test
)
print_interpreter_comparison_header()
print_interpreter_comparison(
  interpreter_name="LiteRT",
  tflite_model_name="custom_gru_concrete_tflite",
  input_data_name="x_test",
  interpreter_outputs=custom_gru_concrete_litert_outputs,
  predictions_name="custom_gru_predictions",
  predictions=custom_gru_predictions,
)


# ==============================================================================
# Section 16: Run the keras.layers.GRU model with the LiteRT interpreter
#
# Runs the keras.layers.GRU model converted with from_concrete_functions(),
# keras_gru_concrete_tflite (Section 10), on the test data x_test with the
# LiteRT interpreter, using the helpers from Section 2, and reports the maximum
# and mean absolute difference between the LiteRT outputs and the
# keras.layers.GRU model's own Keras predictions for x_test,
# keras_gru_predictions (Section 9).
# ==============================================================================

keras_gru_concrete_litert_outputs = run_with_litert(
  keras_gru_concrete_tflite, x_test
)
print_interpreter_comparison(
  interpreter_name="LiteRT",
  tflite_model_name="keras_gru_concrete_tflite",
  input_data_name="x_test",
  interpreter_outputs=keras_gru_concrete_litert_outputs,
  predictions_name="keras_gru_predictions",
  predictions=keras_gru_predictions,
)


# ==============================================================================
# Section 17: Run the from_keras_model() CustomGRU model with LiteRT
#
# Runs the CustomGRU model converted with tf.lite.TFLiteConverter.
# from_keras_model(), custom_gru_keras_tflite (Section 10), on the test data
# x_test with the LiteRT interpreter, using the helpers from Section 2, and
# reports the maximum and mean absolute difference between the LiteRT outputs
# and the CustomGRU model's own Keras predictions for x_test,
# custom_gru_predictions (Section 9).
#
# Fused layers run with the plugin library's kernel, as in Section 15.
# ==============================================================================

custom_gru_keras_litert_outputs = run_with_litert(
  custom_gru_keras_tflite, x_test
)
print_interpreter_comparison(
  interpreter_name="LiteRT",
  tflite_model_name="custom_gru_keras_tflite",
  input_data_name="x_test",
  interpreter_outputs=custom_gru_keras_litert_outputs,
  predictions_name="custom_gru_predictions",
  predictions=custom_gru_predictions,
)


# ==============================================================================
# Section 18: Run the from_keras_model() keras.layers.GRU model with LiteRT
#
# Runs the keras.layers.GRU model converted with tf.lite.TFLiteConverter.
# from_keras_model(), keras_gru_keras_tflite (Section 10), on the test data
# x_test with the LiteRT interpreter, using the helpers from Section 2, and
# reports the maximum and mean absolute difference between the LiteRT outputs
# and the keras.layers.GRU model's own Keras predictions for x_test,
# keras_gru_predictions (Section 9).
# ==============================================================================

keras_gru_keras_litert_outputs = run_with_litert(keras_gru_keras_tflite, x_test)
print_interpreter_comparison(
  interpreter_name="LiteRT",
  tflite_model_name="keras_gru_keras_tflite",
  input_data_name="x_test",
  interpreter_outputs=keras_gru_keras_litert_outputs,
  predictions_name="keras_gru_predictions",
  predictions=keras_gru_predictions,
)


# ==============================================================================
# Section 19: Run the CustomGRU model with the TFLM interpreter
#
# Runs the CustomGRU model converted with from_concrete_functions(),
# custom_gru_concrete_tflite (Section 10), on the test data x_test (Section 6)
# with run_with_tflm() (Section 2), and reports with
# print_interpreter_comparison() (Section 2) the maximum and mean absolute
# difference between the TFLM outputs and the CustomGRU model's own Keras
# predictions for x_test, custom_gru_predictions (Section 9). The column
# headings printed first, with print_interpreter_comparison_header() (Section
# 2), head the table of the TFLM runs that Sections 20 to 22 add rows to.
#
# When the CustomGRU model has fused layers (FUSED, Section 1), the converted
# model contains "tflm.gru" custom operations, which run with TFLM's own GRU
# kernel (tensorflow/lite/micro/kernels/gru.cc).
# ==============================================================================

custom_gru_concrete_tflm_outputs = run_with_tflm(
  "custom_gru_concrete_tflite", custom_gru_concrete_tflite, x_test
)
print_interpreter_comparison_header()
print_interpreter_comparison(
  interpreter_name="TFLM",
  tflite_model_name="custom_gru_concrete_tflite",
  input_data_name="x_test",
  interpreter_outputs=custom_gru_concrete_tflm_outputs,
  predictions_name="custom_gru_predictions",
  predictions=custom_gru_predictions,
)


# ==============================================================================
# Section 20: Run the keras.layers.GRU model with the TFLM interpreter
#
# Runs the keras.layers.GRU model converted with from_concrete_functions(),
# keras_gru_concrete_tflite (Section 10), on the test data x_test with the TFLM
# interpreter, using the helpers from Section 2, and reports the maximum and
# mean absolute difference between the TFLM outputs and the keras.layers.GRU
# model's own Keras predictions for x_test, keras_gru_predictions (Section 9).
# ==============================================================================

keras_gru_concrete_tflm_outputs = run_with_tflm(
  "keras_gru_concrete_tflite", keras_gru_concrete_tflite, x_test
)
print_interpreter_comparison(
  interpreter_name="TFLM",
  tflite_model_name="keras_gru_concrete_tflite",
  input_data_name="x_test",
  interpreter_outputs=keras_gru_concrete_tflm_outputs,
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

custom_gru_keras_tflm_outputs = run_with_tflm(
  "custom_gru_keras_tflite", custom_gru_keras_tflite, x_test
)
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

keras_gru_keras_tflm_outputs = run_with_tflm(
  "keras_gru_keras_tflite", keras_gru_keras_tflite, x_test
)
print_interpreter_comparison(
  interpreter_name="TFLM",
  tflite_model_name="keras_gru_keras_tflite",
  input_data_name="x_test",
  interpreter_outputs=keras_gru_keras_tflm_outputs,
  predictions_name="keras_gru_predictions",
  predictions=keras_gru_predictions,
)


# ==============================================================================
# Section 23: Build the int8 test models
#
# Builds the models that Section 24 tests the int8 "tflm.gru" kernels with,
# using build_test_models.py, next to this script. They are separate from the
# example models of the sections above: small models with one fused CustomGRU
# layer each and random, untrained weights, converted to float32 TFLite models
# and then quantized to int8 by editing them with TFLM's model editor.
#   - quantized_test_models: a valid model for every combination of
#     activation, recurrent activation, reset_after and return_sequences, with
#     sample inputs and the keras.layers.GRU outputs for them.
#   - unsupported_test_models: models with a type, scale or zero point that
#     the kernels do not support.
# The build_test_models.py module docstring describes how and why the models
# are built this way.
# ==============================================================================

quantized_test_models = build_test_models.build_quantized_models()
unsupported_test_models = build_test_models.build_unsupported_models()
print(
  f"Built {len(quantized_test_models)} int8 test models and "
  f"{len(unsupported_test_models)} unsupported int8 test models"
)


# ==============================================================================
# Section 24: Test the int8 kernels with the LiteRT and TFLM interpreters
#
# Runs the Section 23 models with both interpreters, using gru_quant_test.py,
# next to this script, and prints a table for each test:
#   - test_quantized_models(): the LiteRT and TFLM outputs of every valid model
#     must be exactly equal, and close to the keras.layers.GRU outputs.
#   - test_unsupported_models(): both interpreters must refuse every
#     unsupported model. The error messages printed here are expected.
# A test that fails raises AssertionError, which stops the script.
# ==============================================================================

gru_quant_test.test_quantized_models(quantized_test_models)
gru_quant_test.test_unsupported_models(unsupported_test_models)


# ==============================================================================
# Section 25: Quantize the keras.layers.GRU models with the LiteRT quantizer
#
# Makes an int8 version of both converted keras.layers.GRU models,
# keras_gru_concrete_tflite and keras_gru_keras_tflite (Section 10), with
# quantize_with_litert_quantizer() (Section 2), and saves each to its own file
# in /tmp (KERAS_GRU_CONCRETE_INT8_TFLITE_FILE,
# KERAS_GRU_KERAS_INT8_TFLITE_FILE).
#
# The TFLite converter could quantize a model while converting it, but not one
# with WHILE loops, which these models have: it crashes when it runs the model
# to find the ranges of its values. The LiteRT quantizer works on the converted
# float32 model instead, with a recipe for models with such loops,
# KERAS_GRU_INT8_RECIPE (Section 1).
#
# The GRU computation, and the input and output of the model, are int8. The
# hidden state and the sequences that pass between the layers are float32, and
# are converted at every time step. The models of Sections 26 and 27 are int8
# throughout, so the sizes and speeds of the two are not directly comparable.
#
# The scales are chosen from the first NUM_CALIBRATION_SAMPLES training samples,
# here and in Sections 26 and 27. The test data is not used for it, so that the
# comparisons of Sections 28 and 29 include any values outside those ranges.
# ==============================================================================

x_calibration = x_train[:NUM_CALIBRATION_SAMPLES]

keras_gru_concrete_int8_tflite = quantize_with_litert_quantizer(
  keras_gru_concrete_tflite, KERAS_GRU_INT8_RECIPE, x_calibration
)
save_tflite_model(
  "keras_gru_concrete_int8_tflite",
  keras_gru_concrete_int8_tflite,
  KERAS_GRU_CONCRETE_INT8_TFLITE_FILE,
)
keras_gru_keras_int8_tflite = quantize_with_litert_quantizer(
  keras_gru_keras_tflite, KERAS_GRU_INT8_RECIPE, x_calibration
)
save_tflite_model(
  "keras_gru_keras_int8_tflite",
  keras_gru_keras_int8_tflite,
  KERAS_GRU_KERAS_INT8_TFLITE_FILE,
)


# ==============================================================================
# Section 26: Quantize the CustomGRU models with quantize_gru_model()
#
# Makes an int8 version of both converted CustomGRU models,
# custom_gru_concrete_tflite and custom_gru_keras_tflite (Section 10), with
# quantize_gru_model() from build_test_models.py, next to this script, and saves
# each to its own file in /tmp (CUSTOM_GRU_CONCRETE_INT8_TFLITE_FILE,
# CUSTOM_GRU_KERAS_INT8_TFLITE_FILE). It rewrites the "tflm.gru" operations in
# the int8 format of the "tflm.gru" kernels, so the layers must be fused (FUSED,
# Section 1). The converter does not know that format. Section 27 quantizes the
# same models with the LiteRT quantizer.
#
# gru_layer_states(), also from build_test_models.py, computes the hidden states
# of each layer for the calibration samples of Section 25. Their smallest and
# largest value give the scale of that layer's hidden states.
# ==============================================================================

custom_gru_state_ranges = [
  (states.min(), states.max())
  for states in build_test_models.gru_layer_states(
    custom_gru_model, x_calibration
  )
]
calibration_input_range = (x_calibration.min(), x_calibration.max())

custom_gru_concrete_int8_tflite = build_test_models.quantize_gru_model(
  custom_gru_concrete_tflite, calibration_input_range, custom_gru_state_ranges
)
save_tflite_model(
  "custom_gru_concrete_int8_tflite",
  custom_gru_concrete_int8_tflite,
  CUSTOM_GRU_CONCRETE_INT8_TFLITE_FILE,
)
custom_gru_keras_int8_tflite = build_test_models.quantize_gru_model(
  custom_gru_keras_tflite, calibration_input_range, custom_gru_state_ranges
)
save_tflite_model(
  "custom_gru_keras_int8_tflite",
  custom_gru_keras_int8_tflite,
  CUSTOM_GRU_KERAS_INT8_TFLITE_FILE,
)


# ==============================================================================
# Section 27: Quantize the CustomGRU models with the LiteRT quantizer
#
# Makes a second int8 version of both converted CustomGRU models,
# custom_gru_concrete_tflite and custom_gru_keras_tflite (Section 10), with
# quantize_custom_gru_with_litert_quantizer() (Section 2), and saves each to its
# own file in /tmp (CUSTOM_GRU_CONCRETE_LITERT_INT8_TFLITE_FILE,
# CUSTOM_GRU_KERAS_LITERT_INT8_TFLITE_FILE). As in Section 26, the layers must
# be fused (FUSED, Section 1).
#
# The LiteRT quantizer does not support custom operations that it does not know.
# gru_litert_quantizer.py, next to this script, adds what it needs for
# "tflm.gru": the kernel, to run the model on the calibration samples of Section
# 25, and the int8 format of the operation's tensors.
#
# The models have the same format as those of Section 26. What differs is where
# the scale of the hidden states comes from. Here it is the range that the
# quantizer sees, which is that of the operation's output. For the last layer,
# that is only the hidden state after the last time step. Hidden states of the
# earlier time steps that are outside that range are limited to its ends, which
# can make the results less accurate. Section 26 uses the range of the hidden
# states of all time steps.
# ==============================================================================

custom_gru_concrete_litert_int8_tflite = (
  quantize_custom_gru_with_litert_quantizer(
    custom_gru_concrete_tflite, x_calibration
  )
)
save_tflite_model(
  "custom_gru_concrete_litert_int8_tflite",
  custom_gru_concrete_litert_int8_tflite,
  CUSTOM_GRU_CONCRETE_LITERT_INT8_TFLITE_FILE,
)
custom_gru_keras_litert_int8_tflite = quantize_custom_gru_with_litert_quantizer(
  custom_gru_keras_tflite, x_calibration
)
save_tflite_model(
  "custom_gru_keras_litert_int8_tflite",
  custom_gru_keras_litert_int8_tflite,
  CUSTOM_GRU_KERAS_LITERT_INT8_TFLITE_FILE,
)


# ==============================================================================
# Section 28: Run the int8 models with the LiteRT interpreter
#
# Runs the six int8 models of Sections 25 to 27 on the test data x_test
# (Section 6) with run_with_litert() (Section 2), and prints a table like that
# of Sections 15 to 18. Each model is compared with the predictions of the Keras
# model it was made from (Section 9), which are float32, so the differences are
# the total effect of quantization.
# ==============================================================================

# (model name, int8 model, name of the Keras predictions, Keras predictions)
int8_models = (
  (
    "custom_gru_concrete_int8_tflite",
    custom_gru_concrete_int8_tflite,
    "custom_gru_predictions",
    custom_gru_predictions,
  ),
  (
    "custom_gru_concrete_litert_int8_tflite",
    custom_gru_concrete_litert_int8_tflite,
    "custom_gru_predictions",
    custom_gru_predictions,
  ),
  (
    "keras_gru_concrete_int8_tflite",
    keras_gru_concrete_int8_tflite,
    "keras_gru_predictions",
    keras_gru_predictions,
  ),
  (
    "custom_gru_keras_int8_tflite",
    custom_gru_keras_int8_tflite,
    "custom_gru_predictions",
    custom_gru_predictions,
  ),
  (
    "custom_gru_keras_litert_int8_tflite",
    custom_gru_keras_litert_int8_tflite,
    "custom_gru_predictions",
    custom_gru_predictions,
  ),
  (
    "keras_gru_keras_int8_tflite",
    keras_gru_keras_int8_tflite,
    "keras_gru_predictions",
    keras_gru_predictions,
  ),
)

print_interpreter_comparison_header()
for model_name, int8_model, predictions_name, predictions in int8_models:
  print_interpreter_comparison(
    interpreter_name="LiteRT",
    tflite_model_name=model_name,
    input_data_name="x_test",
    interpreter_outputs=run_with_litert(int8_model, x_test),
    predictions_name=predictions_name,
    predictions=predictions,
  )


# ==============================================================================
# Section 29: Run the int8 models with the TFLM interpreter
#
# Runs the same six int8 models as Section 28 on x_test, but with
# run_with_tflm() (Section 2), and prints the same table for TFLM.
# ==============================================================================

print_interpreter_comparison_header()
for model_name, int8_model, predictions_name, predictions in int8_models:
  print_interpreter_comparison(
    interpreter_name="TFLM",
    tflite_model_name=model_name,
    input_data_name="x_test",
    interpreter_outputs=run_with_tflm(model_name, int8_model, x_test),
    predictions_name=predictions_name,
    predictions=predictions,
  )
