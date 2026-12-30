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
"""Tests of the int8 "tflm.gru" kernels, run through their interpreters.

Two kernels implement the operation: TFLM's (tensorflow/lite/micro/kernels/
gru.cc), run here with TFLM's Python interpreter, and the LiteRT plugin's
(python/tflite_micro/tflm/lite/kernels/gru.cc), run with LiteRT's interpreter.
The unit tests in gru_test.cc and gru_helper_test.cc cover the TFLM kernel and
the arithmetic that both share, on tensors made by hand. These tests add what
those cannot: complete TFLite models, the LiteRT kernel, and a comparison of
the two.

The models come from build_test_models.py. There are two tests, each of which
prints a table with one row for each model, and raises AssertionError at the
end if any model failed:
  - test_quantized_models(): valid models must give the right outputs.
  - test_unsupported_models(): models that the kernels do not support must be
    refused.

Called by gru-notebook.py, next to this file. It has no Bazel test target of
its own, because only the notebook depends on TensorFlow.
"""

import numpy as np
from ai_edge_litert.interpreter import InterpreterWithCustomOps
from tflite_micro.python.tflite_micro import runtime as tflm_runtime
from tflite_micro.python.tflite_micro.tflm.ops.gru import TFLM_OPS_REGISTERER

# The largest difference allowed between an int8 output and the Keras float32
# output, in steps of the int8 output, i.e. in multiples of its scale. Rounding
# the final result alone costs up to 0.5. The rest is for the rounded inputs,
# weights and earlier hidden states.
_MAX_ERROR_STEPS = 2.0

# Part of the interpreters' error text when a kernel refuses a model.
_REFUSED_BY_LITERT = "(tflm.gru) failed to prepare"
_REFUSED_BY_TFLM = "TFLM failed to allocate tensors"


def test_quantized_models(models):
  """Checks the outputs of valid int8 models in both interpreters.

  For each model, the sample inputs are quantized with the scale and zero
  point that the interpreter reports for the model's input, and run. The
  checks are:
    - The LiteRT and TFLM outputs are int8 and exactly equal. The kernels
      share their arithmetic, so any difference means that one of them passes
      it the wrong tensors, sizes or settings.
    - No output is further than _MAX_ERROR_STEPS from the Keras float32
      output. This finds errors that both kernels have in common.

  Args:
    models: a list of build_test_models.QuantizedModel.

  Raises:
    AssertionError: a model failed a check, or models is empty.
  """
  assert models, "No models to test"
  row = "{:<12}{:<22}{:<13}{:<18}{:>11}{:>12}{:>13}  {}"
  print(
    row.format(
      "activation",
      "recurrent_activation",
      "reset_after",
      "return_sequences",
      "max error",
      "mean error",
      "LiteRT=TFLM",
      "result",
    )
  )
  num_failed = 0
  for model in models:
    litert_outputs, scale, zero_point = _run_with_litert(
      model.tflite_model, model.inputs
    )
    tflm_outputs = _run_with_tflm(model.tflite_model, model.inputs)
    identical = (
      litert_outputs.dtype == tflm_outputs.dtype == np.int8
      and np.array_equal(litert_outputs, tflm_outputs)
    )
    # The shapes must match before subtracting: numpy could otherwise repeat
    # one of the arrays to fit the other.
    if litert_outputs.shape == model.expected_outputs.shape:
      # In int8 steps, without rounding the expected outputs.
      errors = np.abs(
        litert_outputs.astype(np.float64)
        - zero_point
        - model.expected_outputs / scale
      )
    else:
      errors = np.array([np.inf])
    passed = identical and errors.max() <= _MAX_ERROR_STEPS
    num_failed += not passed
    print(
      row.format(
        model.activation,
        model.recurrent_activation,
        str(model.reset_after),
        str(model.return_sequences),
        f"{errors.max():.3f}",
        f"{errors.mean():.3f}",
        "yes" if identical else "NO",
        "ok" if passed else "FAILED",
      )
    )
  print(
    f"{len(models)} int8 models, {num_failed} failed (errors in int8 steps, "
    f"compared with Keras; at most {_MAX_ERROR_STEPS} allowed)"
  )
  if num_failed:
    raise AssertionError(f"{num_failed} int8 tflm.gru models failed")


def test_unsupported_models(models):
  """Checks that both interpreters refuse the unsupported int8 models.

  A kernel refuses a model by returning an error when the interpreter prepares
  it, which the interpreter turns into a RuntimeError. Only the text of that
  error (_REFUSED_BY_LITERT, _REFUSED_BY_TFLM) counts as refused, so a model
  that fails in some other way does not pass the test. LiteRT's text names the
  "tflm.gru" operation. TFLM's does not, but its kernel prints the reason to
  stderr, among the lines that appear between the rows of the table.

  Args:
    models: a list of build_test_models.UnsupportedModel.

  Raises:
    AssertionError: a model was not refused, or models is empty.
  """
  assert models, "No models to test"
  row = "{:<18}{:<17}{:<10}{:<10}{}"
  print(row.format("tensor", "change", "LiteRT", "TFLM", "result"))
  num_failed = 0
  for model in models:
    litert_refused = _is_refused(
      _make_litert_interpreter, model.tflite_model, _REFUSED_BY_LITERT
    )
    tflm_refused = _is_refused(
      tflm_runtime.Interpreter.from_bytes, model.tflite_model, _REFUSED_BY_TFLM
    )
    passed = litert_refused and tflm_refused
    num_failed += not passed
    print(
      row.format(
        model.tensor_name,
        model.change,
        "refused" if litert_refused else "ACCEPTED",
        "refused" if tflm_refused else "ACCEPTED",
        "ok" if passed else "FAILED",
      )
    )
  print(f"{len(models)} unsupported int8 models, {num_failed} failed")
  if num_failed:
    raise AssertionError(
      f"{num_failed} unsupported int8 tflm.gru models were not refused"
    )


def _is_refused(make_interpreter, tflite_model, refused_text):
  """Returns whether make_interpreter(tflite_model) fails with refused_text.

  A RuntimeError with any other text is raised again.
  """
  try:
    make_interpreter(tflite_model)
  except RuntimeError as error:
    if refused_text not in str(error):
      raise
    return True
  return False


def _make_litert_interpreter(tflite_model):
  """Returns a LiteRT interpreter with the plugin kernel, ready to run."""
  interpreter = InterpreterWithCustomOps(
    model_content=tflite_model, custom_op_registerers=[TFLM_OPS_REGISTERER]
  )
  interpreter.allocate_tensors()
  return interpreter


def _run_with_litert(tflite_model, inputs):
  """Runs an int8 model on float32 inputs with LiteRT.

  Returns:
    (outputs, scale, zero point): the int8 outputs, with the scale and zero
    point that the interpreter reports for them.
  """
  interpreter = _make_litert_interpreter(tflite_model)
  input_details = interpreter.get_input_details()[0]
  output_details = interpreter.get_output_details()[0]
  interpreter.set_tensor(
    input_details["index"], _quantize(inputs, *input_details["quantization"])
  )
  interpreter.invoke()
  outputs = interpreter.get_tensor(output_details["index"])
  return outputs, *output_details["quantization"]


def _run_with_tflm(tflite_model, inputs):
  """Runs an int8 model on float32 inputs with TFLM, returns int8 outputs."""
  interpreter = tflm_runtime.Interpreter.from_bytes(tflite_model)
  quantization = interpreter.get_input_details(0)["quantization_parameters"]
  interpreter.set_input(
    _quantize(
      inputs, quantization["scales"][0], quantization["zero_points"][0]
    ),
    0,
  )
  interpreter.invoke()
  return interpreter.get_output(0)


def _quantize(values, scale, zero_point):
  """Returns float32 values as int8, with the given scale and zero point."""
  return np.clip(np.round(values / scale) + zero_point, -128, 127).astype(
    np.int8
  )
