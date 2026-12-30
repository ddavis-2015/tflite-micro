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

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "tensorflow/lite/micro/builtin_op_data.h"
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
// weights above, run once with return_sequences=True and once with
// return_sequences=False:
//   layer = keras.layers.GRU(U, activation=activation,
//                            recurrent_activation=recurrent_activation,
//                            return_sequences=return_sequences,
//                            return_state=True, reset_after=reset_after)
//   layer.build((B, T, I))
//   bias = np.stack([input_bias, recurrent_bias]) if reset_after
//          else input_bias
//   layer.set_weights([kernel, recurrent_kernel, bias])
//   output, final_state = layer(input, initial_state=initial_state)
// The activation, recurrent_activation and reset_after used are given with each
// set of expected outputs. With reset_after=False, Keras has no recurrent bias
// and the kernel must ignore its recurrent bias input. The values were printed
// with 8 significant digits.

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
// units), for the Keras defaults: activation="tanh",
// recurrent_activation="sigmoid" and reset_after=True.
const float kGoldenSequence[] = {0.071207188f,  0.21385533f,  0.051748399f,
                                 0.41185513f,   0.037714377f, 0.39749086f,
                                 0.14447626f,   0.086338133f, 0.066819966f,
                                 -0.083530858f, 0.028877191f, -0.32355976f};
// Final state, (batch_size, units); also the output of the layer with
// return_sequences=False.
const float kGoldenFinalState[] = {0.037714377f, 0.39749086f, 0.028877191f,
                                   -0.32355976f};

// Outputs with return_sequences=True for other layer settings. The final states
// are the last time step of each batch.
//
// activation="tanh", recurrent_activation="sigmoid", reset_after=False.
const float kGoldenResetBefore[] = {0.082621865f,  0.24012199f,  0.071277611f,
                                    0.45062771f,   0.063691132f, 0.44351709f,
                                    0.15953697f,   0.12278216f,  0.095567971f,
                                    -0.030350573f, 0.068391003f, -0.26928261f};
// activation="sigmoid", recurrent_activation="tanh", reset_after=True: the
// defaults with the two activations swapped.
const float kGoldenSigmoidTanh[] = {0.32342231f, 0.50239956f, 0.43546617f,
                                    0.70883238f, 0.49845165f, 0.54617441f,
                                    0.58878881f, 0.63673067f, 0.47433671f,
                                    0.37236708f, 0.53993154f, 0.41201574f};
// activation="relu", recurrent_activation="linear", reset_after=False.
const float kGoldenReluLinear[] = {0.066406265f,  0.80143517f,   0.057676993f,
                                   0.58560872f,   0.049269147f,  0.33201176f,
                                   -0.078125015f, 0.14443055f,   0.12039696f,
                                   -0.046387281f, -0.015404306f, 0.01818097f};

constexpr float kTolerance = 1e-6f;

// The operation's custom options: a flexbuffer map with the keys "activation",
// "recurrent_activation" and "reset_after". These are the bytes that the TFLite
// converter (TensorFlow 2.20) wrote for a fused CustomGRU layer with the Keras
// defaults. Every value takes one byte, so the options for other settings
// differ only in the three value bytes, which MakeOptions() sets.
constexpr int kOptionsSize = 60;
constexpr int kOptionsActivationOffset = 51;
constexpr int kOptionsRecurrentActivationOffset = 52;
constexpr int kOptionsResetAfterOffset = 53;
const uint8_t kDefaultOptions[kOptionsSize] = {
    // Keys, null terminated.
    'a', 'c', 't', 'i', 'v', 'a', 't', 'i', 'o', 'n', 0x00, 'r', 'e', 'c', 'u',
    'r', 'r', 'e', 'n', 't', '_', 'a', 'c', 't', 'i', 'v', 'a', 't', 'i', 'o',
    'n', 0x00, 'r', 'e', 's', 'e', 't', '_', 'a', 'f', 't', 'e', 'r', 0x00,
    // Key vector: its size, then the offsets back to the keys.
    0x03, 0x2d, 0x23, 0x0f,
    // Value vector: offset back to the key vector, key width and size.
    0x03, 0x01, 0x03,
    // Values: kTfLiteActTanh, kTfLiteActSigmoid and true.
    0x04, 0x06, 0xff,
    // Value types, then the root: offset, type and width.
    0x04, 0x04, 0x04, 0x06, 0x24, 0x01};

struct GruOptions {
  char data[kOptionsSize];
};

GruOptions MakeOptions(int activation, int recurrent_activation,
                       bool reset_after) {
  GruOptions options;
  std::memcpy(options.data, kDefaultOptions, kOptionsSize);
  options.data[kOptionsActivationOffset] = static_cast<char>(activation);
  options.data[kOptionsRecurrentActivationOffset] =
      static_cast<char>(recurrent_activation);
  options.data[kOptionsResetAfterOffset] =
      static_cast<char>(reset_after ? 0xff : 0x00);
  return options;
}

constexpr int kInputsSize = 6;
constexpr int kOutputsSize = 2;
constexpr int kTensorsSize = kInputsSize + kOutputsSize;

// Indices of the kernel's tensors: its inputs, then its outputs.
constexpr int kInputIndex = 0;
constexpr int kInitialStateIndex = 1;
constexpr int kKernelIndex = 2;
constexpr int kRecurrentKernelIndex = 3;
constexpr int kInputBiasIndex = 4;
constexpr int kRecurrentBiasIndex = 5;
constexpr int kOutputIndex = 6;
constexpr int kFinalStateIndex = 7;

// Runs the GRU kernel on tensors, which are in the order of the indices above,
// with the given custom options. Returns the status of InitAndPrepare(), or of
// Invoke() if preparation succeeded.
TfLiteStatus RunGruTensors(const char* options, size_t options_size,
                           TfLiteTensor* tensors) {
  int inputs_array_data[] = {kInputsSize, 0, 1, 2, 3, 4, 5};
  TfLiteIntArray* inputs_array = IntArrayFromInts(inputs_array_data);
  int outputs_array_data[] = {kOutputsSize, 6, 7};
  TfLiteIntArray* outputs_array = IntArrayFromInts(outputs_array_data);

  const TFLMRegistration registration = Register_GRU();
  micro::KernelRunner runner(registration, tensors, kTensorsSize, inputs_array,
                             outputs_array,
                             /*builtin_data=*/nullptr);

  const TfLiteStatus status = runner.InitAndPrepare(options, options_size);
  if (status != kTfLiteOk) {
    return status;
  }
  return runner.Invoke();
}

// Runs the GRU kernel on the float32 test data with the given custom options.
// output_dims_data is the shape of output 0; the final state is written to
// final_state_data. With batch_size 1, only the first batch of the test data is
// used. Returns the status of RunGruTensors().
TfLiteStatus RunGru(const char* options, size_t options_size,
                    int* output_dims_data, float* output_data,
                    float* final_state_data, int batch_size = 2) {
  int input_dims_data[] = {3, batch_size, 3, 2};
  int state_dims_data[] = {2, batch_size, 2};
  TfLiteTensor tensors[kTensorsSize] = {
      CreateTensor(kInputData, IntArrayFromInts(input_dims_data)),
      CreateTensor(kInitialStateData, IntArrayFromInts(state_dims_data)),
      CreateTensor(kKernelData, IntArrayFromInts(kKernelDims)),
      CreateTensor(kRecurrentKernelData,
                   IntArrayFromInts(kRecurrentKernelDims)),
      CreateTensor(kInputBiasData, IntArrayFromInts(kBiasDims)),
      CreateTensor(kRecurrentBiasData, IntArrayFromInts(kBiasDims)),
      CreateTensor(output_data, IntArrayFromInts(output_dims_data)),
      CreateTensor(final_state_data, IntArrayFromInts(state_dims_data)),
  };
  return RunGruTensors(options, options_size, tensors);
}

// Runs the GRU kernel with the custom options for the Keras defaults.
TfLiteStatus RunDefaultGru(int* output_dims_data, float* output_data,
                           float* final_state_data, int batch_size = 2) {
  const GruOptions options =
      MakeOptions(kTfLiteActTanh, kTfLiteActSigmoid, /*reset_after=*/true);
  return RunGru(options.data, kOptionsSize, output_dims_data, output_data,
                final_state_data, batch_size);
}

// Runs the GRU kernel, returning sequences, with the given layer settings and
// checks its outputs against golden_sequence.
void TestGruSettings(int activation, int recurrent_activation, bool reset_after,
                     const float* golden_sequence) {
  const GruOptions options =
      MakeOptions(activation, recurrent_activation, reset_after);
  float output_data[12];
  float final_state_data[4];
  ASSERT_EQ(kTfLiteOk, RunGru(options.data, kOptionsSize, kSequenceDims,
                              output_data, final_state_data));

  for (int i = 0; i < 12; ++i) {
    EXPECT_NEAR(golden_sequence[i], output_data[i], kTolerance);
  }
  // The final state of batch b is its last time step, golden_sequence[b, 2, :].
  for (int b = 0; b < 2; ++b) {
    for (int u = 0; u < 2; ++u) {
      EXPECT_NEAR(golden_sequence[(b * 3 + 2) * 2 + u],
                  final_state_data[b * 2 + u], kTolerance);
    }
  }
}

// The int8 test layer: the test data above, quantized as a TFLite converter
// would.
//   - input: values in [-1.375, 1.375], so scale 2.75 / 255 and zero point 0
//     (-0.5 rounded).
//   - states and output: the range of the initial state and the expected
//     outputs, extended to include 0, mapped to [-128, 127].
//   - weights: the largest absolute values, 0.4 and 0.5, mapped to 127.
//   - biases: int32, with the product of the scales of what they are added to.
// Tests change tensors to make layers that the kernel must reject.
constexpr float kInt8InputScale = 2.75f / 255.0f;
constexpr int kInt8InputZeroPoint = 0;
constexpr float kInt8KernelScale = 0.4f / 127.0f;
constexpr float kInt8RecurrentKernelScale = 0.5f / 127.0f;

struct Int8Gru {
  int input_dims[4];
  int state_dims[3];
  float state_scale;
  int state_zero_point;
  int8_t input[12];
  int8_t initial_state[4];
  int8_t kernel[12];
  int8_t recurrent_kernel[12];
  int32_t input_bias[6];
  int32_t recurrent_bias[6];
  int8_t output[12];
  int8_t final_state[4];
  TfLiteTensor tensors[kTensorsSize];
};

// Sets up gru for a layer whose expected float outputs, with
// return_sequences=True, are golden_sequence. output_dims_data is the shape of
// output 0. With batch_size 1, only the first batch of the test data is used.
void MakeInt8Gru(const float* golden_sequence, int* output_dims_data,
                 Int8Gru* gru, int batch_size = 2) {
  const int input_dims[] = {3, batch_size, 3, 2};
  std::copy(input_dims, input_dims + 4, gru->input_dims);
  const int state_dims[] = {2, batch_size, 2};
  std::copy(state_dims, state_dims + 3, gru->state_dims);

  float min = 0.0f;
  float max = 0.0f;
  for (int i = 0; i < batch_size * 2; ++i) {
    min = std::min(min, kInitialStateData[i]);
    max = std::max(max, kInitialStateData[i]);
  }
  for (int i = 0; i < batch_size * 3 * 2; ++i) {
    min = std::min(min, golden_sequence[i]);
    max = std::max(max, golden_sequence[i]);
  }
  gru->state_scale = ScaleFromMinMax<int8_t>(min, max);
  gru->state_zero_point = ZeroPointFromMinMax<int8_t>(min, max);

  TfLiteTensor* tensors = gru->tensors;
  tensors[kInputIndex] = CreateQuantizedTensor(
      kInputData, gru->input, IntArrayFromInts(gru->input_dims),
      kInt8InputScale, kInt8InputZeroPoint);
  tensors[kInitialStateIndex] = CreateQuantizedTensor(
      kInitialStateData, gru->initial_state, IntArrayFromInts(gru->state_dims),
      gru->state_scale, gru->state_zero_point);
  tensors[kKernelIndex] =
      CreateQuantizedTensor(kKernelData, gru->kernel,
                            IntArrayFromInts(kKernelDims), kInt8KernelScale, 0);
  tensors[kRecurrentKernelIndex] = CreateQuantizedTensor(
      kRecurrentKernelData, gru->recurrent_kernel,
      IntArrayFromInts(kRecurrentKernelDims), kInt8RecurrentKernelScale, 0);
  tensors[kInputBiasIndex] = CreateQuantizedBiasTensor(
      kInputBiasData, gru->input_bias, IntArrayFromInts(kBiasDims),
      kInt8InputScale, kInt8KernelScale);
  tensors[kRecurrentBiasIndex] = CreateQuantizedBiasTensor(
      kRecurrentBiasData, gru->recurrent_bias, IntArrayFromInts(kBiasDims),
      gru->state_scale, kInt8RecurrentKernelScale);
  tensors[kOutputIndex] =
      CreateQuantizedTensor(gru->output, IntArrayFromInts(output_dims_data),
                            gru->state_scale, gru->state_zero_point);
  tensors[kFinalStateIndex] =
      CreateQuantizedTensor(gru->final_state, IntArrayFromInts(gru->state_dims),
                            gru->state_scale, gru->state_zero_point);
}

// Largest difference allowed between an int8 output and the float output of
// keras.layers.GRU, in quantization steps of the output. Rounding the output
// accounts for 0.5. The rest is the error of quantizing the inputs and the
// weights, and that of the previous time steps. gru_helper_test.cc checks each
// time step alone, with a tighter limit.
constexpr float kInt8ToleranceSteps = 1.5f;

// Checks size int8 values against the expected float values.
void ExpectInt8Near(const Int8Gru& gru, const float* golden,
                    const int8_t* actual, int size) {
  for (int i = 0; i < size; ++i) {
    EXPECT_NEAR(golden[i] / gru.state_scale,
                static_cast<float>(actual[i] - gru.state_zero_point),
                kInt8ToleranceSteps);
  }
}

// The int8 version of TestGruSettings(), for return_sequences true and false.
// The expected outputs are those of the float layer in Keras: the int8 outputs
// should be as close to them as the quantization allows.
void TestInt8GruSettings(int activation, int recurrent_activation,
                         bool reset_after, const float* golden_sequence,
                         int batch_size = 2) {
  const GruOptions options =
      MakeOptions(activation, recurrent_activation, reset_after);
  float golden_final_state[4];
  for (int b = 0; b < batch_size; ++b) {
    for (int u = 0; u < 2; ++u) {
      golden_final_state[b * 2 + u] = golden_sequence[(b * 3 + 2) * 2 + u];
    }
  }

  int sequence_dims[] = {3, batch_size, 3, 2};
  Int8Gru gru;
  MakeInt8Gru(golden_sequence, sequence_dims, &gru, batch_size);
  ASSERT_EQ(kTfLiteOk, RunGruTensors(options.data, kOptionsSize, gru.tensors));
  ExpectInt8Near(gru, golden_sequence, gru.output, batch_size * 3 * 2);
  ExpectInt8Near(gru, golden_final_state, gru.final_state, batch_size * 2);

  int last_output_dims[] = {2, batch_size, 2};
  MakeInt8Gru(golden_sequence, last_output_dims, &gru, batch_size);
  ASSERT_EQ(kTfLiteOk, RunGruTensors(options.data, kOptionsSize, gru.tensors));
  ExpectInt8Near(gru, golden_final_state, gru.output, batch_size * 2);
  ExpectInt8Near(gru, golden_final_state, gru.final_state, batch_size * 2);
}

// Runs the int8 test layer with the Keras defaults, after change has modified
// its tensors.
template <typename Change>
TfLiteStatus RunChangedInt8Gru(Change change, bool reset_after = true) {
  const GruOptions options =
      MakeOptions(kTfLiteActTanh, kTfLiteActSigmoid, reset_after);
  Int8Gru gru;
  MakeInt8Gru(kGoldenSequence, kSequenceDims, &gru);
  change(gru.tensors);
  return RunGruTensors(options.data, kOptionsSize, gru.tensors);
}

}  // namespace
}  // namespace testing
}  // namespace tflite

TEST(GruTest, ReturnSequencesFloat) {
  float output_data[12];
  float final_state_data[4];
  ASSERT_EQ(kTfLiteOk,
            tflite::testing::RunDefaultGru(tflite::testing::kSequenceDims,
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
  ASSERT_EQ(kTfLiteOk,
            tflite::testing::RunDefaultGru(tflite::testing::kStateDims,
                                           output_data, final_state_data));

  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(tflite::testing::kGoldenFinalState[i], output_data[i],
                tflite::testing::kTolerance);
    EXPECT_NEAR(tflite::testing::kGoldenFinalState[i], final_state_data[i],
                tflite::testing::kTolerance);
  }
}

// With one batch, GruSequence() uses the input as is instead of transposing it
// to time-major. Batches are independent, so the expected outputs are those of
// the first batch of the test data; keras.layers.GRU gives the same values when
// it is run on that batch alone.
TEST(GruTest, BatchSizeOneFloat) {
  int sequence_dims[] = {3, 1, 3, 2};
  float output_data[6];
  float final_state_data[2];
  ASSERT_EQ(kTfLiteOk,
            tflite::testing::RunDefaultGru(sequence_dims, output_data,
                                           final_state_data, /*batch_size=*/1));

  for (int i = 0; i < 6; ++i) {
    EXPECT_NEAR(tflite::testing::kGoldenSequence[i], output_data[i],
                tflite::testing::kTolerance);
  }
  for (int i = 0; i < 2; ++i) {
    EXPECT_NEAR(tflite::testing::kGoldenFinalState[i], final_state_data[i],
                tflite::testing::kTolerance);
  }
}

TEST(GruTest, DefaultsInt8) {
  tflite::testing::TestInt8GruSettings(kTfLiteActTanh, kTfLiteActSigmoid,
                                       /*reset_after=*/true,
                                       tflite::testing::kGoldenSequence);
}

TEST(GruTest, BatchSizeOneInt8) {
  tflite::testing::TestInt8GruSettings(kTfLiteActTanh, kTfLiteActSigmoid,
                                       /*reset_after=*/true,
                                       tflite::testing::kGoldenSequence,
                                       /*batch_size=*/1);
}

TEST(GruTest, ResetBeforeInt8) {
  tflite::testing::TestInt8GruSettings(kTfLiteActTanh, kTfLiteActSigmoid,
                                       /*reset_after=*/false,
                                       tflite::testing::kGoldenResetBefore);
}

TEST(GruTest, SigmoidTanhActivationsInt8) {
  tflite::testing::TestInt8GruSettings(kTfLiteActSigmoid, kTfLiteActTanh,
                                       /*reset_after=*/true,
                                       tflite::testing::kGoldenSigmoidTanh);
}

TEST(GruTest, ReluLinearActivationsInt8) {
  tflite::testing::TestInt8GruSettings(kTfLiteActRelu, kTfLiteActNone,
                                       /*reset_after=*/false,
                                       tflite::testing::kGoldenReluLinear);
}

// Every tensor must be float32, or int8 with int32 biases. In particular, the
// kernel does not support float32 layers with int8 weights.
TEST(GruTest, UnsupportedTypesFail) {
  // The layer that the cases below change is accepted.
  ASSERT_EQ(kTfLiteOk,
            tflite::testing::RunChangedInt8Gru([](TfLiteTensor*) {}));

  for (int i = 0; i < tflite::testing::kTensorsSize; ++i) {
    // Each tensor in turn has a type that no tensor can have, and then one that
    // only the others can have.
    EXPECT_EQ(kTfLiteError,
              tflite::testing::RunChangedInt8Gru([i](TfLiteTensor* tensors) {
                tensors[i].type = kTfLiteInt16;
              }));
    EXPECT_EQ(kTfLiteError,
              tflite::testing::RunChangedInt8Gru([i](TfLiteTensor* tensors) {
                tensors[i].type = kTfLiteFloat32;
              }));
  }
}

// The int8 computation assumes these relations between the scales and zero
// points, so a model that does not follow them would give wrong results if it
// was not rejected.
TEST(GruTest, UnsupportedQuantizationFails) {
  // The outputs must have the same quantization as the initial state.
  for (const int i :
       {tflite::testing::kInitialStateIndex, tflite::testing::kOutputIndex,
        tflite::testing::kFinalStateIndex}) {
    EXPECT_EQ(kTfLiteError,
              tflite::testing::RunChangedInt8Gru([i](TfLiteTensor* tensors) {
                tensors[i].params.scale *= 1.01f;
              }));
    EXPECT_EQ(kTfLiteError,
              tflite::testing::RunChangedInt8Gru([i](TfLiteTensor* tensors) {
                tensors[i].params.zero_point += 1;
              }));
  }
  // The weights and the biases must have zero point 0.
  for (const int i :
       {tflite::testing::kKernelIndex, tflite::testing::kRecurrentKernelIndex,
        tflite::testing::kInputBiasIndex,
        tflite::testing::kRecurrentBiasIndex}) {
    EXPECT_EQ(kTfLiteError,
              tflite::testing::RunChangedInt8Gru([i](TfLiteTensor* tensors) {
                tensors[i].params.zero_point = 1;
              }));
  }
  // The scales of the biases must be those of the matrix multiplies.
  for (const int i : {tflite::testing::kInputBiasIndex,
                      tflite::testing::kRecurrentBiasIndex}) {
    EXPECT_EQ(kTfLiteError,
              tflite::testing::RunChangedInt8Gru([i](TfLiteTensor* tensors) {
                tensors[i].params.scale *= 1.01f;
              }));
  }
  // An int8 tensor without quantization has scale 0. The input bias, whose
  // scale is a product with that of the input, is made to match, so that the
  // input is the reason.
  EXPECT_EQ(kTfLiteError,
            tflite::testing::RunChangedInt8Gru([](TfLiteTensor* tensors) {
              tensors[tflite::testing::kInputIndex].params = {};
              tensors[tflite::testing::kInputBiasIndex].params = {};
            }));
}

// Without reset_after the recurrent bias is not used, so its quantization does
// not matter.
TEST(GruTest, UnusedRecurrentBiasQuantizationIsIgnored) {
  EXPECT_EQ(kTfLiteOk,
            tflite::testing::RunChangedInt8Gru(
                [](TfLiteTensor* tensors) {
                  tensors[tflite::testing::kRecurrentBiasIndex].params = {};
                },
                /*reset_after=*/false));
}

// A tensor with one scale per channel is rejected, and one that lists a single
// scale is not, which is how tensors with per-tensor quantization are read from
// a model.
TEST(GruTest, PerChannelQuantizationFails) {
  for (int i = 0; i < tflite::testing::kTensorsSize; ++i) {
    for (const int channels : {1, 2}) {
      // The first element of each array is its size.
      float scales[3] = {static_cast<float>(channels)};
      int zero_points[3] = {channels};
      TfLiteAffineQuantization quantization = {};
      const TfLiteStatus status =
          tflite::testing::RunChangedInt8Gru([&](TfLiteTensor* tensors) {
            for (int c = 1; c <= channels; ++c) {
              scales[c] = tensors[i].params.scale;
              zero_points[c] = tensors[i].params.zero_point;
            }
            quantization.scale = tflite::testing::FloatArrayFromFloats(scales);
            quantization.zero_point =
                tflite::testing::IntArrayFromInts(zero_points);
            tensors[i].quantization = {kTfLiteAffineQuantization,
                                       &quantization};
          });
      EXPECT_EQ(channels == 1 ? kTfLiteOk : kTfLiteError, status);
    }
  }
}

// A sequence output whose time dimension the converter left unknown is stored
// in the model as 1; TFLM cannot resize it, so the kernel must reject it.
TEST(GruTest, UnknownTimeDimensionFails) {
  int output_dims[] = {3, 2, 1, 2};
  float output_data[4];
  float final_state_data[4];
  EXPECT_EQ(kTfLiteError, tflite::testing::RunDefaultGru(
                              output_dims, output_data, final_state_data));
}

TEST(GruTest, ResetBeforeFloat) {
  tflite::testing::TestGruSettings(kTfLiteActTanh, kTfLiteActSigmoid,
                                   /*reset_after=*/false,
                                   tflite::testing::kGoldenResetBefore);
}

TEST(GruTest, SigmoidTanhActivationsFloat) {
  tflite::testing::TestGruSettings(kTfLiteActSigmoid, kTfLiteActTanh,
                                   /*reset_after=*/true,
                                   tflite::testing::kGoldenSigmoidTanh);
}

TEST(GruTest, ReluLinearActivationsFloat) {
  tflite::testing::TestGruSettings(kTfLiteActRelu, kTfLiteActNone,
                                   /*reset_after=*/false,
                                   tflite::testing::kGoldenReluLinear);
}

// Each activation is checked with the other one supported.
TEST(GruTest, UnsupportedActivationFails) {
  float output_data[4];
  float final_state_data[4];
  const tflite::testing::GruOptions bad_activation =
      tflite::testing::MakeOptions(kTfLiteActRelu6, kTfLiteActSigmoid,
                                   /*reset_after=*/true);
  EXPECT_EQ(kTfLiteError,
            tflite::testing::RunGru(
                bad_activation.data, tflite::testing::kOptionsSize,
                tflite::testing::kStateDims, output_data, final_state_data));

  const tflite::testing::GruOptions bad_recurrent_activation =
      tflite::testing::MakeOptions(kTfLiteActTanh, kTfLiteActRelu6,
                                   /*reset_after=*/true);
  EXPECT_EQ(kTfLiteError,
            tflite::testing::RunGru(
                bad_recurrent_activation.data, tflite::testing::kOptionsSize,
                tflite::testing::kStateDims, output_data, final_state_data));
}

// Models converted before the operation had these options store an empty
// flexbuffer map. Neither that nor having no options at all is accepted.
TEST(GruTest, MissingOptionsFails) {
  const char empty_map[] = {0x00, 0x00, 0x01, 0x00, 0x00, 0x24, 0x01};
  float output_data[4];
  float final_state_data[4];
  EXPECT_EQ(kTfLiteError,
            tflite::testing::RunGru(empty_map, sizeof(empty_map),
                                    tflite::testing::kStateDims, output_data,
                                    final_state_data));
  EXPECT_EQ(kTfLiteError,
            tflite::testing::RunGru(nullptr, 0, tflite::testing::kStateDims,
                                    output_data, final_state_data));
}

TF_LITE_MICRO_TESTS_MAIN
