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

#include <cstddef>

#include "tensorflow/lite/micro/builtin_op_data.h"
#include "tensorflow/lite/micro/testing/micro_test_v2.h"

// Tests of the GruSequence() calls that gru_helper.h allows but the GRU kernel
// never makes: null biases, and buffers shared by the hidden states and the
// output. gru_test.cc checks the computed values against keras.layers.GRU, so
// these tests only check that such a call gives exactly the same results as the
// equivalent one with zero biases or separate buffers.

namespace tflite {
namespace testing {
namespace {

constexpr int kBatchSize = 2;
constexpr int kTimeSteps = 3;
constexpr int kInputSize = 2;
constexpr int kUnits = 2;
constexpr int kGateSize = 3 * kUnits;
constexpr int kStateSize = kBatchSize * kUnits;
constexpr int kSequenceSize = kBatchSize * kTimeSteps * kUnits;

// Arbitrary values, all different within each tensor so that a misplaced value
// changes the results.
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
const float kZeroBias[kGateSize] = {};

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

// Runs GruSequence() on the test data with the given biases and buffers.
void RunGruSequence(const micro::GruParams& params, const float* initial_state,
                    const float* input_bias, const float* recurrent_bias,
                    float* output, float* final_state) {
  float scratch[128];
  ASSERT_LE(micro::GruSequenceScratchBufferSize(params), sizeof(scratch));
  micro::GruSequence(params, kInput, initial_state, kKernel, kRecurrentKernel,
                     input_bias, recurrent_bias, output, final_state, scratch);
}

void ExpectSame(const float* expected, const float* actual, int size) {
  for (int i = 0; i < size; ++i) {
    EXPECT_EQ(expected[i], actual[i]);
  }
}

// The initial state buffer is also the final state buffer.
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

// The output buffer is also the final state buffer, which is possible without
// return_sequences, when both are the last hidden state.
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

// A null bias is the same as a bias of zeros. The two biases are tested
// separately, each with the other one present.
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

}  // namespace
}  // namespace testing
}  // namespace tflite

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
