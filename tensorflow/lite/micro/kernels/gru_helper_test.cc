/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensorflow/lite/micro/kernels/gru_helper.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "tensorflow/lite/micro/builtin_op_data.h"
#include "tensorflow/lite/micro/micro_utils.h"
#include "tensorflow/lite/micro/test_helpers.h"
#include "tensorflow/lite/micro/testing/micro_test_v2.h"

// Tests of gru_helper.h that need no TFLM interpreter or tensors.
//
// The float tests are of the GruSequence() calls that gru_helper.h allows but
// the GRU kernel never makes: null biases, and buffers shared by the hidden
// states and the output. gru_test.cc checks the computed values against
// keras.layers.GRU, so these tests only check that such a call gives exactly
// the same results as the equivalent one with zero biases or separate buffers.
//
// The int8 tests check the computed values too, more closely than gru_test.cc
// can: it compares whole int8 sequences with keras.layers.GRU, so its limit has
// to allow for the errors that add up from one time step to the next. Here the
// expected values come from the float GruSequence(): the test data is
// quantized, and each time step of the int8 GruSequence() is compared with the
// float one starting from the same int8 state (see TestInt8()). The rest of the
// int8 tests check what that comparison cannot: values outside the range of the
// int16 formats, bad quantization, null biases and shared buffers.
//
// Names of the form TestX() are the bodies of the tests, which are run by the
// TEST()s at the end of the file for the different modes of the layer.

namespace tflite {
namespace testing {
namespace {

// Sizes of the test layer. They are the smallest that have more than one batch,
// time step, input and unit, so that a mistake in the order of any two
// dimensions changes the results. There is one more time step than batches so
// that swapping those two does as well.
constexpr int kBatchSize = 2;
constexpr int kTimeSteps = 3;
constexpr int kInputSize = 2;
constexpr int kUnits = 2;
constexpr int kGateSize = 3 * kUnits;
constexpr int kStateSize = kBatchSize * kUnits;
constexpr int kSequenceSize = kBatchSize * kTimeSteps * kUnits;

// The test data. The values are made up, not taken from a trained layer: each
// tensor has values of both signs, in multiples of 0.1, that are all different,
// so that a misplaced value changes the results. No expected results are stored
// with them, because every test compares two calls of GruSequence().
const float kInput[kBatchSize * kTimeSteps * kInputSize] = {
    -1.1f, 0.9f,  -0.7f, 0.5f,  -0.3f, 0.1f,
    0.2f,  -0.4f, 0.6f,  -0.8f, 1.0f,  -1.2f};
const float kInitialState[kStateSize] = {0.4f, -0.3f, 0.2f, -0.1f};
const float kKernel[kInputSize * kGateSize] = {0.6f,  -0.5f, 0.4f,  -0.3f,
                                               0.2f,  -0.1f, -0.7f, 0.8f,
                                               -0.9f, 0.1f,  0.3f,  0.5f};
const float kRecurrentKernel[kUnits * kGateSize] = {-0.2f, 0.4f,  0.6f,  -0.8f,
                                                    0.7f,  -0.5f, 0.3f,  -0.1f,
                                                    0.9f,  0.5f,  -0.4f, 0.2f};
const float kInputBias[kGateSize] = {0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f};
const float kRecurrentBias[kGateSize] = {-0.3f, 0.2f, 0.4f, -0.1f, 0.6f, -0.5f};
// The equivalent of a null bias.
const float kZeroBias[kGateSize] = {};

// Returns the parameters of a layer with the sizes of the test data and the
// default activations of Keras. Tests change the fields that they are about.
micro::GruParams MakeParams(bool reset_after, bool return_sequences) {
  micro::GruParams params = {};
  params.batch_size = kBatchSize;
  params.time_steps = kTimeSteps;
  params.input_size = kInputSize;
  params.units = kUnits;
  params.activation = kTfLiteActTanh;
  params.recurrent_activation = kTfLiteActSigmoid;
  params.reset_after = reset_after;
  params.return_sequences = return_sequences;
  return params;
}

// Runs the float GruSequence() on the test data. The biases and the buffers of
// the states and the output are parameters because they are what the float
// tests vary. The scratch buffer is a fixed size that is checked against the
// size asked for, because the tests have no arena to allocate it from.
void RunGruSequence(const micro::GruParams& params, const float* initial_state,
                    const float* input_bias, const float* recurrent_bias,
                    float* output, float* final_state) {
  float scratch[128];
  ASSERT_LE(micro::GruSequenceScratchBufferSize(params), sizeof(scratch));
  micro::GruSequence(params, kInput, initial_state, kKernel, kRecurrentKernel,
                     input_bias, recurrent_bias, output, final_state, scratch);
}

// Checks that two arrays are exactly equal. No tolerance is needed, even for
// float, where it is used: the two calls being compared do the same operations
// in the same order.
template <typename T>
void ExpectSame(const T* expected, const T* actual, int size) {
  for (int i = 0; i < size; ++i) {
    EXPECT_EQ(expected[i], actual[i]);
  }
}

// Checks that the initial and the final hidden state can be the same buffer, as
// gru_helper.h allows, so that a caller can keep the state in one place from
// call to call. GruSequence() then updates the state in place from the first
// time step on, instead of copying the initial state first. The expected
// results are those of the same call with separate buffers.
void TestSharedStates(bool reset_after) {
  const micro::GruParams params =
      MakeParams(reset_after, /*return_sequences=*/true);
  float expected_output[kSequenceSize];
  float expected_state[kStateSize];
  RunGruSequence(params, kInitialState, kInputBias, kRecurrentBias,
                 expected_output, expected_state);

  float output[kSequenceSize];
  float state[kStateSize];
  for (int i = 0; i < kStateSize; ++i) {
    state[i] = kInitialState[i];
  }
  RunGruSequence(params, state, kInputBias, kRecurrentBias, output, state);
  ExpectSame(expected_output, output, kSequenceSize);
  ExpectSame(expected_state, state, kStateSize);
}

// Checks that the output and the final hidden state can be the same buffer, for
// a caller that needs only one of them. It is only possible without
// return_sequences, when both are the last hidden state. The expected results
// are those of the same call with separate buffers, which also have to equal
// each other.
void TestSharedOutput(bool reset_after) {
  const micro::GruParams params =
      MakeParams(reset_after, /*return_sequences=*/false);
  float expected_output[kStateSize];
  float expected_state[kStateSize];
  RunGruSequence(params, kInitialState, kInputBias, kRecurrentBias,
                 expected_output, expected_state);
  ExpectSame(expected_state, expected_output, kStateSize);

  float shared[kStateSize];
  RunGruSequence(params, kInitialState, kInputBias, kRecurrentBias, shared,
                 shared);
  ExpectSame(expected_state, shared, kStateSize);
}

// Checks that a null bias gives the same results as a bias of zeros. The two
// biases are tested separately, each with the other one present, because they
// are used in different matrix multiplies: a null check that is missing, or
// that looks at the wrong bias, would not be found if both were null.
// return_sequences is true so that every time step is compared.
void TestNullBiases(bool reset_after) {
  const micro::GruParams params =
      MakeParams(reset_after, /*return_sequences=*/true);
  float expected_output[kSequenceSize];
  float expected_state[kStateSize];
  float output[kSequenceSize];
  float state[kStateSize];

  RunGruSequence(params, kInitialState, kZeroBias, kRecurrentBias,
                 expected_output, expected_state);
  RunGruSequence(params, kInitialState, nullptr, kRecurrentBias, output, state);
  ExpectSame(expected_output, output, kSequenceSize);
  ExpectSame(expected_state, state, kStateSize);

  RunGruSequence(params, kInitialState, kInputBias, kZeroBias, expected_output,
                 expected_state);
  RunGruSequence(params, kInitialState, kInputBias, nullptr, output, state);
  ExpectSame(expected_output, output, kSequenceSize);
  ExpectSame(expected_state, state, kStateSize);
}

// The test data quantized for the int8 GruSequence(), by MakeInt8TestData().
// The quantization is chosen as a TFLite converter would choose it:
//   - input and hidden state: the scale and zero point that map the range of
//     the values, extended to include 0, to [-128, 127]. The range of the
//     hidden state is taken from the initial state and the output of the float
//     GruSequence() with the same params, in place of the calibration that a
//     converter does.
//   - weights: the scale that maps the largest absolute value to 127, and a
//     zero point of 0.
//   - biases: the scale is the product of the scales of what is multiplied, and
//     the zero point is 0.
struct Int8TestData {
  micro::GruQuantization quantization;
  micro::GruInt8Params int8_params;
  int8_t input[kBatchSize * kTimeSteps * kInputSize];
  int8_t initial_state[kStateSize];
  int8_t kernel[kInputSize * kGateSize];
  int8_t recurrent_kernel[kUnits * kGateSize];
  int32_t input_bias[kGateSize];
  int32_t recurrent_bias[kGateSize];
};

// Extends the range [*min, *max] to include all of the values. Callers start
// from [0, 0], because a quantized tensor must be able to represent 0 exactly.
void ExtendRange(const float* values, int size, float* min, float* max) {
  for (int i = 0; i < size; ++i) {
    *min = std::min(*min, values[i]);
    *max = std::max(*max, values[i]);
  }
}

// Returns the scale of an int8 weights tensor with zero point 0: the one that
// maps the largest absolute value to 127.
float WeightScale(const float* values, int size) {
  float min = 0.0f;
  float max = 0.0f;
  ExtendRange(values, size, &min, &max);
  return std::max(-min, max) / 127.0f;
}

// Quantizes the test data for a layer with the given params (see Int8TestData),
// and calls PrepareGruInt8() for it. The quantization depends on params because
// the range of the hidden state does: it is within [-1, 1] for tanh, but not
// for relu. It is computed here rather than stored as constants so that the
// tests can use any activations.
void MakeInt8TestData(const micro::GruParams& params, Int8TestData* data) {
  // Run the float layer for the range of the hidden state. The hidden state of
  // every time step is needed, whatever params returns.
  micro::GruParams sequence_params = params;
  sequence_params.return_sequences = true;
  float output[kSequenceSize];
  float final_state[kStateSize];
  RunGruSequence(sequence_params, kInitialState, kInputBias, kRecurrentBias,
                 output, final_state);

  float input_min = 0.0f;
  float input_max = 0.0f;
  ExtendRange(kInput, kBatchSize * kTimeSteps * kInputSize, &input_min,
              &input_max);
  float state_min = 0.0f;
  float state_max = 0.0f;
  ExtendRange(kInitialState, kStateSize, &state_min, &state_max);
  ExtendRange(output, params.batch_size * kTimeSteps * kUnits, &state_min,
              &state_max);

  micro::GruQuantization& quantization = data->quantization;
  quantization.input_scale = ScaleFromMinMax<int8_t>(input_min, input_max);
  quantization.input_zero_point =
      ZeroPointFromMinMax<int8_t>(input_min, input_max);
  quantization.state_scale = ScaleFromMinMax<int8_t>(state_min, state_max);
  quantization.state_zero_point =
      ZeroPointFromMinMax<int8_t>(state_min, state_max);
  quantization.kernel_scale = WeightScale(kKernel, kInputSize * kGateSize);
  quantization.recurrent_kernel_scale =
      WeightScale(kRecurrentKernel, kUnits * kGateSize);
  ASSERT_TRUE(micro::PrepareGruInt8(params, quantization, &data->int8_params));

  Quantize(kInput, data->input, kBatchSize * kTimeSteps * kInputSize,
           quantization.input_scale, quantization.input_zero_point);
  Quantize(kInitialState, data->initial_state, kStateSize,
           quantization.state_scale, quantization.state_zero_point);
  SymmetricQuantize(kKernel, data->kernel, kInputSize * kGateSize,
                    quantization.kernel_scale);
  SymmetricQuantize(kRecurrentKernel, data->recurrent_kernel,
                    kUnits * kGateSize, quantization.recurrent_kernel_scale);
  SymmetricQuantize(kInputBias, data->input_bias, kGateSize,
                    quantization.input_scale * quantization.kernel_scale);
  SymmetricQuantize(
      kRecurrentBias, data->recurrent_bias, kGateSize,
      quantization.state_scale * quantization.recurrent_kernel_scale);
}

// Runs the int8 GruSequence() on data. As for RunGruSequence(), the biases and
// the buffers of the states and the output are what the tests vary.
//
// It also checks the size of the scratch buffer. The value after the end of the
// size asked for is set to an arbitrary guard value, which has to be there
// afterwards. The int8 buffer is divided into parts of two types, so a mistake
// in its size is easier to make than in the float one, and would otherwise only
// overwrite memory that belongs to something else.
void RunInt8GruSequence(const micro::GruParams& params,
                        const Int8TestData& data, const int8_t* initial_state,
                        const int32_t* input_bias,
                        const int32_t* recurrent_bias, int8_t* output,
                        int8_t* final_state) {
  int16_t scratch[128];
  constexpr int16_t kGuard = 12345;
  const size_t scratch_size = micro::GruSequenceInt8ScratchBufferSize(params);
  // The size can be odd, because it includes int8 values: round it up.
  const size_t guard_index = (scratch_size + 1) / sizeof(int16_t);
  ASSERT_LT(guard_index, sizeof(scratch) / sizeof(scratch[0]));
  scratch[guard_index] = kGuard;
  micro::GruSequence(params, data.int8_params, data.input, initial_state,
                     data.kernel, data.recurrent_kernel, input_bias,
                     recurrent_bias, output, final_state, scratch);
  EXPECT_EQ(kGuard, scratch[guard_index]);
}

// Converts quantized values back to float, for the float layer that the int8
// one is compared with. That layer has to use these and not the original test
// data: the difference between the two is the error of quantizing the data,
// which is not what is being tested.
template <typename T>
void Dequantize(const T* values, int size, float scale, int zero_point,
                float* output) {
  for (int i = 0; i < size; ++i) {
    output[i] = scale * static_cast<float>(values[i] - zero_point);
  }
}

// Largest difference allowed between the int8 result of a time step and the
// exact one, in quantization steps of the hidden state. Rounding to int8
// accounts for 0.5 of it, and the int16 values and tables inside the step for
// the rest.
constexpr float kInt8Tolerance = 0.6f;
// With relu and linear, the int16 candidate hidden state has fewer fractional
// bits, and its rounding is multiplied by 1 - z, which can be more than 1 when
// the gates are linear. If the rounding of every int16 value were the largest
// possible, the differences for the test data would be up to 1.1.
constexpr float kInt8ReluLinearTolerance = 0.8f;

// Checks the results of the int8 GruSequence() against the float one, to within
// tolerance int8 steps of the hidden state.
//
// How: the int8 version runs the whole sequence once. Then the float version
// computes each time step on its own, from the dequantized tensors and from the
// int8 hidden state that the int8 version had before that step, and the result
// is compared in units of the state's scale. The float result is not rounded,
// so that the comparison shows how close the int8 one is to the exact value,
// and not only whether both round to the same int8.
//
// Why one step at a time: the only differences are then those made in that
// step, which are known to be small (see kInt8Tolerance). Comparing whole
// sequences would also measure how much the layer amplifies earlier
// differences, which depends on its weights: with linear gates, by enough to
// hide an error in the arithmetic.
void TestInt8(const micro::GruParams& params, float tolerance) {
  Int8TestData data;
  MakeInt8TestData(params, &data);
  const micro::GruQuantization& quantization = data.quantization;
  const int batch_size = params.batch_size;
  const int state_size = batch_size * kUnits;

  // The int8 results of every time step.
  micro::GruParams sequence_params = params;
  sequence_params.return_sequences = true;
  int8_t output[kSequenceSize];
  int8_t final_state[kStateSize];
  RunInt8GruSequence(sequence_params, data, data.initial_state, data.input_bias,
                     data.recurrent_bias, output, final_state);

  // The tensors of the float layer.
  float input[kBatchSize * kTimeSteps * kInputSize];
  float kernel[kInputSize * kGateSize];
  float recurrent_kernel[kUnits * kGateSize];
  float input_bias[kGateSize];
  float recurrent_bias[kGateSize];
  Dequantize(data.input, kBatchSize * kTimeSteps * kInputSize,
             quantization.input_scale, quantization.input_zero_point, input);
  Dequantize(data.kernel, kInputSize * kGateSize, quantization.kernel_scale, 0,
             kernel);
  Dequantize(data.recurrent_kernel, kUnits * kGateSize,
             quantization.recurrent_kernel_scale, 0, recurrent_kernel);
  Dequantize(data.input_bias, kGateSize,
             quantization.input_scale * quantization.kernel_scale, 0,
             input_bias);
  Dequantize(data.recurrent_bias, kGateSize,
             quantization.state_scale * quantization.recurrent_kernel_scale, 0,
             recurrent_bias);

  // One float time step at a time. state is the int8 hidden state before it.
  micro::GruParams step_params = params;
  step_params.time_steps = 1;
  step_params.return_sequences = false;
  int8_t state[kStateSize];
  std::copy(data.initial_state, data.initial_state + state_size, state);
  for (int t = 0; t < kTimeSteps; ++t) {
    // The input of time step t for every batch: a sequence of one time step.
    float step_input[kBatchSize * kInputSize];
    for (int b = 0; b < batch_size; ++b) {
      for (int i = 0; i < kInputSize; ++i) {
        step_input[b * kInputSize + i] =
            input[(b * kTimeSteps + t) * kInputSize + i];
      }
    }
    float float_state[kStateSize];
    Dequantize(state, state_size, quantization.state_scale,
               quantization.state_zero_point, float_state);
    float scratch[128];
    ASSERT_LE(micro::GruSequenceScratchBufferSize(step_params),
              sizeof(scratch));
    micro::GruSequence(step_params, step_input, float_state, kernel,
                       recurrent_kernel, input_bias, recurrent_bias,
                       float_state, float_state, scratch);

    for (int b = 0; b < batch_size; ++b) {
      for (int i = 0; i < kUnits; ++i) {
        const int8_t actual = output[(b * kTimeSteps + t) * kUnits + i];
        // The float result in units of int8, limited to the int8 range as the
        // int8 result is.
        const float expected =
            std::clamp(float_state[b * kUnits + i] / quantization.state_scale +
                           static_cast<float>(quantization.state_zero_point),
                       -128.0f, 127.0f);
        EXPECT_NEAR(expected, static_cast<float>(actual), tolerance);
        state[b * kUnits + i] = actual;
      }
    }
  }
  // GruStep() needs the same scratch values as the float version, as int16. The
  // guard value of RunInt8GruSequence() does not show a size that is too small
  // for the step alone, because what follows it in the buffer is no longer in
  // use when it is overwritten.
  EXPECT_EQ(micro::GruStepScratchBufferSize(params) / sizeof(float),
            micro::GruStepInt8ScratchBufferSize(params) / sizeof(int16_t));
  // The final state is the last time step, and is also the output when only the
  // last one is returned.
  ExpectSame(state, final_state, state_size);
  sequence_params.return_sequences = false;
  RunInt8GruSequence(sequence_params, data, data.initial_state, data.input_bias,
                     data.recurrent_bias, output, final_state);
  ExpectSame(state, output, state_size);
  ExpectSame(state, final_state, state_size);
}

// Runs TestInt8() with the given activations, for both values of reset_after.
// The activations determine the int16 formats, and reset_after where the reset
// gate is applied, so each combination uses different multipliers and code.
void TestInt8Activations(TfLiteFusedActivation activation,
                         TfLiteFusedActivation recurrent_activation,
                         float tolerance) {
  for (const bool reset_after : {true, false}) {
    micro::GruParams params =
        MakeParams(reset_after, /*return_sequences=*/true);
    params.activation = activation;
    params.recurrent_activation = recurrent_activation;
    TestInt8(params, tolerance);
  }
}

// The int8 version of TestSharedStates() and TestSharedOutput(), in one: a
// single buffer is the initial state, the final state and the output. The
// expected results are those of the same call with separate buffers.
void TestInt8SharedBuffers(bool reset_after) {
  const micro::GruParams params =
      MakeParams(reset_after, /*return_sequences=*/false);
  Int8TestData data;
  MakeInt8TestData(params, &data);
  int8_t expected_output[kStateSize];
  int8_t expected_state[kStateSize];
  RunInt8GruSequence(params, data, data.initial_state, data.input_bias,
                     data.recurrent_bias, expected_output, expected_state);
  ExpectSame(expected_state, expected_output, kStateSize);

  // One buffer for the initial state, the final state and the output.
  int8_t shared[kStateSize];
  std::copy(data.initial_state, data.initial_state + kStateSize, shared);
  RunInt8GruSequence(params, data, shared, data.input_bias, data.recurrent_bias,
                     shared, shared);
  ExpectSame(expected_state, shared, kStateSize);
}

// The int8 version of TestNullBiases(). It is needed as well because the int8
// version divides each bias in two, for the gates and for the candidate hidden
// state, and must not compute an address from a null one.
void TestInt8NullBiases(bool reset_after) {
  const micro::GruParams params =
      MakeParams(reset_after, /*return_sequences=*/true);
  Int8TestData data;
  MakeInt8TestData(params, &data);
  const int32_t zero_bias[kGateSize] = {};
  int8_t expected_output[kSequenceSize];
  int8_t expected_state[kStateSize];
  int8_t output[kSequenceSize];
  int8_t state[kStateSize];

  RunInt8GruSequence(params, data, data.initial_state, zero_bias,
                     data.recurrent_bias, expected_output, expected_state);
  RunInt8GruSequence(params, data, data.initial_state, nullptr,
                     data.recurrent_bias, output, state);
  ExpectSame(expected_output, output, kSequenceSize);
  ExpectSame(expected_state, state, kStateSize);

  RunInt8GruSequence(params, data, data.initial_state, data.input_bias,
                     zero_bias, expected_output, expected_state);
  RunInt8GruSequence(params, data, data.initial_state, data.input_bias, nullptr,
                     output, state);
  ExpectSame(expected_output, output, kSequenceSize);
  ExpectSame(expected_state, state, kStateSize);
}

// Runs one int8 time step with one unit, one input and a linear candidate
// hidden state, for weights that take an int16 value out of its range, and
// checks that the new hidden state is expected. The cases are in the
// Int8Saturation test.
//
// This is separate from TestInt8() because the float version has no such
// limits, so it cannot give the expected results, and because the test data
// stays within the range of the formats. The expected results are computed by
// hand instead.
//
// The scales make the arithmetic easy to follow: the input is 1.0 and the
// previous hidden state is 1.27, the weights are in units of 0.1, there are no
// biases, and the largest hidden state, 1.28, gives the candidate hidden state
// a range of [-16, 16) (at least 8 * 1.28, rounded up to a power of 2). The
// gates have a range of [-8, 8). The weights are in the order [z, r, h].
void TestInt8Saturation(TfLiteFusedActivation recurrent_activation,
                        const int8_t* kernel, const int8_t* recurrent_kernel,
                        int8_t expected) {
  const micro::GruQuantization quantization = {
      /*input_scale=*/0.01f, /*input_zero_point=*/0,
      /*state_scale=*/0.01f, /*state_zero_point=*/0,
      /*kernel_scale=*/0.1f, /*recurrent_kernel_scale=*/0.1f};
  const int8_t input[] = {100};
  const int8_t initial_state[] = {127};
  for (const bool reset_after : {true, false}) {
    micro::GruParams params = {};
    params.batch_size = 1;
    params.time_steps = 1;
    params.input_size = 1;
    params.units = 1;
    params.activation = kTfLiteActNone;
    params.recurrent_activation = recurrent_activation;
    params.reset_after = reset_after;
    micro::GruInt8Params int8_params;
    ASSERT_TRUE(micro::PrepareGruInt8(params, quantization, &int8_params));
    int8_t output[1];
    int8_t final_state[1];
    int16_t scratch[16];
    ASSERT_LE(micro::GruSequenceInt8ScratchBufferSize(params), sizeof(scratch));
    micro::GruSequence(params, int8_params, input, initial_state, kernel,
                       recurrent_kernel, /*input_bias=*/nullptr,
                       /*recurrent_bias=*/nullptr, output, final_state,
                       scratch);
    EXPECT_EQ(expected, output[0]);
    EXPECT_EQ(expected, final_state[0]);
  }
}

}  // namespace
}  // namespace testing
}  // namespace tflite

// One batch is a separate case because the input is then used as it is, instead
// of being made time-major in scratch. Only the first batch of the test data
// takes part.
TEST(GruHelperTest, Int8BatchSizeOne) {
  for (const bool reset_after : {true, false}) {
    tflite::micro::GruParams params =
        tflite::testing::MakeParams(reset_after, /*return_sequences=*/true);
    params.batch_size = 1;
    tflite::testing::TestInt8(params, tflite::testing::kInt8Tolerance);
  }
}

// The case of reset_after = false also has no recurrent bias to begin with, so
// there both forms of it have to be ignored.
TEST(GruHelperTest, Int8NullBiases) {
  tflite::testing::TestInt8NullBiases(/*reset_after=*/true);
  tflite::testing::TestInt8NullBiases(/*reset_after=*/false);
}

// PrepareGruInt8() has to return false for a quantization that the arithmetic
// cannot handle, because the values come from a model file and nothing after it
// checks them. Each case changes one value of a quantization that is accepted,
// so that it can only be rejected for that value.
TEST(GruHelperTest, Int8PrepareRejectsBadQuantization) {
  const tflite::micro::GruParams params = tflite::testing::MakeParams(
      /*reset_after=*/true, /*return_sequences=*/true);
  const tflite::micro::GruQuantization good = {
      /*input_scale=*/0.01f,  /*input_zero_point=*/-128,
      /*state_scale=*/0.008f, /*state_zero_point=*/127,
      /*kernel_scale=*/0.01f, /*recurrent_kernel_scale=*/0.01f};
  // The zero points are the smallest and the largest that are allowed.
  tflite::micro::GruInt8Params int8_params;
  EXPECT_TRUE(tflite::micro::PrepareGruInt8(params, good, &int8_params));

  // Values that are not a scale.
  for (const float bad_scale :
       {0.0f, -0.01f, std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN()}) {
    tflite::micro::GruQuantization bad = good;
    bad.input_scale = bad_scale;
    EXPECT_FALSE(tflite::micro::PrepareGruInt8(params, bad, &int8_params));
    bad = good;
    bad.state_scale = bad_scale;
    EXPECT_FALSE(tflite::micro::PrepareGruInt8(params, bad, &int8_params));
    bad = good;
    bad.kernel_scale = bad_scale;
    EXPECT_FALSE(tflite::micro::PrepareGruInt8(params, bad, &int8_params));
    bad = good;
    bad.recurrent_kernel_scale = bad_scale;
    EXPECT_FALSE(tflite::micro::PrepareGruInt8(params, bad, &int8_params));
  }

  // Zero points just outside the range of int8.
  tflite::micro::GruQuantization bad = good;
  bad.input_zero_point = 128;
  EXPECT_FALSE(tflite::micro::PrepareGruInt8(params, bad, &int8_params));
  bad = good;
  bad.state_zero_point = -129;
  EXPECT_FALSE(tflite::micro::PrepareGruInt8(params, bad, &int8_params));

  // Valid scales that are too far apart, so that a multiplier is 128 or more
  // (see SetMultiplier()): in turn that of the input parts, that of the
  // recurrent parts, and the one from the candidate hidden state to the state's
  // scale.
  bad = good;
  bad.input_scale = 100.0f;
  EXPECT_FALSE(tflite::micro::PrepareGruInt8(params, bad, &int8_params));
  bad = good;
  bad.recurrent_kernel_scale = 100.0f;
  EXPECT_FALSE(tflite::micro::PrepareGruInt8(params, bad, &int8_params));
  bad = good;
  bad.state_scale = 1e-6f;
  EXPECT_FALSE(tflite::micro::PrepareGruInt8(params, bad, &int8_params));
}

// The activations without a table, whose int16 values have formats that depend
// on the layer. A linear gate also makes 1 - z larger than 1, or negative.
TEST(GruHelperTest, Int8ReluLinearActivations) {
  tflite::testing::TestInt8Activations(
      kTfLiteActRelu, kTfLiteActNone,
      tflite::testing::kInt8ReluLinearTolerance);
}

// Values that do not fit in an int16 have to saturate at the end of its range,
// and not wrap around to the other one. There is a case for each int16 sum and
// product that can go out of range, and one for a sum whose parts are out of
// range but which is not. TestInt8Saturation() has the scales and the ranges.
TEST(GruHelperTest, Int8Saturation) {
  // In the first three, the new hidden state is far above the int8 range when
  // the int16 value saturates, and far below it if it wraps around.
  {
    // Input of the candidate hidden state: 12.7 + 0.5 * 1.27 * 12.7 = 20.8,
    // which saturates to 16. The gates are sigmoid(0) = 0.5, so the new hidden
    // state is 0.5 * 1.27 + 0.5 * 16 = 8.6. Wrapped around, 20.8 - 32 = -11.2
    // gives -5.
    const int8_t kernel[] = {0, 0, 127};
    const int8_t recurrent_kernel[] = {0, 0, 127};
    tflite::testing::TestInt8Saturation(kTfLiteActSigmoid, kernel,
                                        recurrent_kernel, /*expected=*/127);
  }
  {
    // Input of the update gate: 6 + 1.27 * 5 = 12.4, which saturates to 8. The
    // candidate is 0, so the new hidden state is 8 * 1.27 = 10.2. Wrapped
    // around, 12.4 - 16 = -3.6 gives -4.6.
    const int8_t kernel[] = {60, 0, 0};
    const int8_t recurrent_kernel[] = {50, 0, 0};
    tflite::testing::TestInt8Saturation(kTfLiteActNone, kernel,
                                        recurrent_kernel, /*expected=*/127);
  }
  {
    // Reset gate times the recurrent part of the candidate: 7 * 1.27 * 5 =
    // 44.5. The range of a part is [-32, 32), so it saturates to 32, and then
    // to 16 as the input of the candidate. The update gate is 0, so that is the
    // new hidden state. Wrapped around, 44.5 - 64 = -19.5 saturates to -16.
    const int8_t kernel[] = {0, 70, 0};
    const int8_t recurrent_kernel[] = {0, 0, 50};
    tflite::testing::TestInt8Saturation(kTfLiteActNone, kernel,
                                        recurrent_kernel, /*expected=*/127);
  }
  {
    // Input of the update gate: 6 - 1.27 * 11 = -8, so the gate is closed and
    // the new hidden state is the candidate, 0. If the recurrent part saturated
    // to -8 before it is added, the gate would be sigmoid(-2) = 0.12, and the
    // new hidden state 0.12 * 1.27 = 0.15, or 15 as an int8.
    const int8_t kernel[] = {60, 0, 0};
    const int8_t recurrent_kernel[] = {-110, 0, 0};
    tflite::testing::TestInt8Saturation(kTfLiteActSigmoid, kernel,
                                        recurrent_kernel, /*expected=*/0);
  }
}

// The buffers that gru_helper.h allows to be the same: see
// TestInt8SharedBuffers().
TEST(GruHelperTest, Int8SharedBuffers) {
  tflite::testing::TestInt8SharedBuffers(/*reset_after=*/true);
  tflite::testing::TestInt8SharedBuffers(/*reset_after=*/false);
}

// The two activations with a table, each in the place where it is not used by
// default. tanh gates can be negative, which sigmoid ones cannot.
TEST(GruHelperTest, Int8SigmoidTanhActivations) {
  tflite::testing::TestInt8Activations(kTfLiteActSigmoid, kTfLiteActTanh,
                                       tflite::testing::kInt8Tolerance);
}

// The default activations of Keras.
TEST(GruHelperTest, Int8TanhSigmoidActivations) {
  tflite::testing::TestInt8Activations(kTfLiteActTanh, kTfLiteActSigmoid,
                                       tflite::testing::kInt8Tolerance);
}

// The float tests. Each runs for both values of reset_after, because the time
// step has separate code for them.
TEST(GruHelperTest, NullBiasesResetAfter) {
  tflite::testing::TestNullBiases(/*reset_after=*/true);
}

TEST(GruHelperTest, NullBiasesResetBefore) {
  tflite::testing::TestNullBiases(/*reset_after=*/false);
}

TEST(GruHelperTest, SharedOutputResetAfter) {
  tflite::testing::TestSharedOutput(/*reset_after=*/true);
}

TEST(GruHelperTest, SharedOutputResetBefore) {
  tflite::testing::TestSharedOutput(/*reset_after=*/false);
}

TEST(GruHelperTest, SharedStatesResetAfter) {
  tflite::testing::TestSharedStates(/*reset_after=*/true);
}

TEST(GruHelperTest, SharedStatesResetBefore) {
  tflite::testing::TestSharedStates(/*reset_after=*/false);
}

TF_LITE_MICRO_TESTS_MAIN
