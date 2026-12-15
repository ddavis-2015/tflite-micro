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

#include "tensorflow/lite/micro/kernels/kernel_runner.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/micro_common.h"
#include "tensorflow/lite/micro/test_helpers.h"
#include "tensorflow/lite/micro/testing/micro_test_v2.h"

namespace tflite {
namespace testing {
namespace {

// Test data for a GRU layer with batch_size 2, time_steps 3, input_size 2 and
// units 2 (so the 3 gates z, r, h are 6 values wide).
//
// The inputs are simple closed-form values (numpy, float32):
//   B, T, I, U = 2, 3, 2, 2
//   G = 3 * U
//   input = (np.arange(B * T * I).reshape(B, T, I) - 5.5) / 4
//   initial_state = [[0.1, -0.2], [0.3, 0.05]]
//   kernel = ((np.arange(I * G).reshape(I, G) % 5) - 2) / 5
//   recurrent_kernel = ((np.arange(U * G).reshape(U, G) % 7) - 3) / 6
//   input_bias = (np.arange(G) - 2.5) / 10
//   recurrent_bias = (2.5 - np.arange(G)) / 20
//
// The expected outputs were computed with Keras 3.16 (TensorFlow 2.20
// backend), independently of gru_helper, by a keras.layers.GRU layer with the
// "tflm.gru" settings (tanh activation, sigmoid recurrent activation,
// reset_after=True) and the weights above, run once with
// return_sequences=True and once with return_sequences=False:
//   layer = keras.layers.GRU(U, return_sequences=return_sequences,
//                            return_state=True, reset_after=True)
//   layer.build((B, T, I))
//   layer.set_weights([kernel, recurrent_kernel,
//                      np.stack([input_bias, recurrent_bias])])
//   output, final_state = layer(input, initial_state=initial_state)
// The values were printed with 8 significant digits.

int kInputDims[] = {3, 2, 3, 2};
int kStateDims[] = {2, 2, 2};
int kKernelDims[] = {2, 2, 6};
int kRecurrentKernelDims[] = {2, 2, 6};
int kBiasDims[] = {1, 6};
int kSequenceDims[] = {3, 2, 3, 2};

const float kInputData[] = {-1.375f, -1.125f, -0.875f, -0.625f,
                            -0.375f, -0.125f, 0.125f,  0.375f,
                            0.625f,  0.875f,  1.125f,  1.375f};
const float kInitialStateData[] = {0.1f, -0.2f, 0.3f, 0.05f};
const float kKernelData[] = {-0.4f, -0.2f, 0.0f, 0.2f, 0.4f,  -0.4f,
                             -0.2f, 0.0f,  0.2f, 0.4f, -0.4f, -0.2f};
const float kRecurrentKernelData[] = {
    -0.5f, -0.33333334f, -0.16666667f, 0.0f,         0.16666667f, 0.33333334f,
    0.5f,  -0.5f,        -0.33333334f, -0.16666667f, 0.0f,        0.16666667f};
const float kInputBiasData[] = {-0.25f, -0.15f, -0.05f, 0.05f, 0.15f, 0.25f};
const float kRecurrentBiasData[] = {0.125f,  0.075f,  0.025f,
                                    -0.025f, -0.075f, -0.125f};

// Output of the layer with return_sequences=True, (batch_size, time_steps,
// units).
const float kGoldenSequence[] = {0.071207188f,  0.21385533f,  0.051748399f,
                                 0.41185513f,   0.037714377f, 0.39749086f,
                                 0.14447626f,   0.086338133f, 0.066819966f,
                                 -0.083530858f, 0.028877191f, -0.32355976f};
// Final state, (batch_size, units); also the output of the layer with
// return_sequences=False.
const float kGoldenFinalState[] = {0.037714377f, 0.39749086f, 0.028877191f,
                                   -0.32355976f};

constexpr float kTolerance = 1e-6f;

// Runs the GRU kernel on the test data. output_dims_data is the shape of
// output 0; the final state is written to final_state_data. Returns the
// status of InitAndPrepare(), or of Invoke() if preparation succeeded.
TfLiteStatus RunGru(int* output_dims_data, float* output_data,
                    float* final_state_data) {
  constexpr int inputs_size = 6;
  constexpr int outputs_size = 2;
  constexpr int tensors_size = inputs_size + outputs_size;
  TfLiteTensor tensors[tensors_size] = {
      CreateTensor(kInputData, IntArrayFromInts(kInputDims)),
      CreateTensor(kInitialStateData, IntArrayFromInts(kStateDims)),
      CreateTensor(kKernelData, IntArrayFromInts(kKernelDims)),
      CreateTensor(kRecurrentKernelData,
                   IntArrayFromInts(kRecurrentKernelDims)),
      CreateTensor(kInputBiasData, IntArrayFromInts(kBiasDims)),
      CreateTensor(kRecurrentBiasData, IntArrayFromInts(kBiasDims)),
      CreateTensor(output_data, IntArrayFromInts(output_dims_data)),
      CreateTensor(final_state_data, IntArrayFromInts(kStateDims)),
  };

  int inputs_array_data[] = {6, 0, 1, 2, 3, 4, 5};
  TfLiteIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {2, 6, 7};
  TfLiteIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  const TFLMRegistration registration = Register_GRU();
  micro::KernelRunner runner(registration, tensors, tensors_size, inputs_array,
                             outputs_array,
                             /*builtin_data=*/nullptr);

  const TfLiteStatus status = runner.InitAndPrepare();
  if (status != kTfLiteOk) {
    return status;
  }
  return runner.Invoke();
}

}  // namespace
}  // namespace testing
}  // namespace tflite

TEST(GruTest, ReturnSequencesFloat) {
  float output_data[12];
  float final_state_data[4];
  ASSERT_EQ(kTfLiteOk, tflite::testing::RunGru(tflite::testing::kSequenceDims,
                                               output_data, final_state_data));

  for (int i = 0; i < 12; ++i) {
    EXPECT_NEAR(tflite::testing::kGoldenSequence[i], output_data[i],
                tflite::testing::kTolerance);
  }
  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(tflite::testing::kGoldenFinalState[i], final_state_data[i],
                tflite::testing::kTolerance);
  }
}

TEST(GruTest, LastOutputFloat) {
  float output_data[4];
  float final_state_data[4];
  ASSERT_EQ(kTfLiteOk, tflite::testing::RunGru(tflite::testing::kStateDims,
                                               output_data, final_state_data));

  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(tflite::testing::kGoldenFinalState[i], output_data[i],
                tflite::testing::kTolerance);
    EXPECT_NEAR(tflite::testing::kGoldenFinalState[i], final_state_data[i],
                tflite::testing::kTolerance);
  }
}

// A sequence output whose time dimension the converter left unknown is stored
// in the model as 1; TFLM cannot resize it, so the kernel must reject it.
TEST(GruTest, UnknownTimeDimensionFails) {
  int output_dims[] = {3, 2, 1, 2};
  float output_data[4];
  float final_state_data[4];
  EXPECT_EQ(kTfLiteError, tflite::testing::RunGru(output_dims, output_data,
                                                  final_state_data));
}

TF_LITE_MICRO_TESTS_MAIN
