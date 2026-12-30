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

// Float32 and int8 evaluation of a Keras-style GRU layer, as computed by the
// CustomGRU layer of python/tflite_micro/tflm/ops/gru-notebook.py (the
// "tflm.gru" fusable operation).
//
// Tensors are row-major, with gate order [z, r, h] (U is units):
//   input:            (batch_size, time_steps, input_size)
//   hidden state:     (batch_size, U)
//   kernel:           (input_size, 3 * U), Keras layout
//   recurrent_kernel: (U, 3 * U), Keras layout
//   input_bias:       (3 * U)
//   recurrent_bias:   (3 * U), used only when reset_after is true
//   output:           (batch_size, time_steps, U) when return_sequences is
//                     true, else (batch_size, U)
//
// The int8 functions are the overloads that take a GruInt8Params. Their number
// formats follow those of the int8 LSTM kernel:
//   input:             int8, scale and zero point
//   hidden states and  int8, one scale and zero point for all of them: the
//     output:            state of each time step is an input of the next
//   kernel and         int8, one scale each, zero point 0
//     recurrent_kernel:
//   input_bias:        int32, scale input scale * kernel scale, zero point 0
//   recurrent_bias:    int32, scale state scale * recurrent kernel scale, zero
//                        point 0
// Between those, the values are int16, saturated to the range of their format:
//   inputs of the update and reset gates' activation: Q3.12
//   input of the candidate hidden state's activation: Q3.12 for tanh and
//     sigmoid, which are flat outside its range of [-8, 8). For relu and
//     linear, a format with a range of at least 8 times that of the hidden
//     state.
//   input and recurrent parts that are added to give each of those inputs: the
//     same formats with one less fractional bit, so twice the range. The parts
//     can be large with opposite signs, so only their sum should saturate.
//   results of the activations: Q0.15 for tanh and sigmoid. The results of relu
//     and linear keep the format of their input.
// The new hidden state is rounded to int8 once per time step.

#ifndef TENSORFLOW_LITE_MICRO_KERNELS_GRU_HELPER_H_
#define TENSORFLOW_LITE_MICRO_KERNELS_GRU_HELPER_H_

#include <cstddef>
#include <cstdint>

#include "tensorflow/lite/micro/builtin_op_data.h"

namespace tflite {
namespace micro {

struct GruParams {
  int batch_size;
  int time_steps;
  int input_size;
  int units;
  // Activation of the candidate hidden state. Must be supported (see
  // IsSupportedGruActivation()). Keras default: kTfLiteActTanh.
  TfLiteFusedActivation activation;
  // Activation of the update and reset gates. Must be supported (see
  // IsSupportedGruActivation()). Keras default: kTfLiteActSigmoid.
  TfLiteFusedActivation recurrent_activation;
  // When true, the reset gate is applied after the recurrent matrix multiply
  // (Keras default). When false, the reset gate is applied to the hidden
  // state before the multiply, and recurrent_bias is not used.
  bool reset_after;
  // When true, the hidden state of every time step is written to the output;
  // otherwise only the last hidden state is.
  bool return_sequences;
};

// Quantization of the tensors of an int8 GRU layer (see the top of this file).
struct GruQuantization {
  float input_scale;
  int32_t input_zero_point;
  // For the hidden states and the output.
  float state_scale;
  int32_t state_zero_point;
  // One scale per tensor, for all three gates. The zero points of the weights
  // are not here because they must be 0, which the caller has to check.
  float kernel_scale;
  float recurrent_kernel_scale;
};

// Fixed-point parameters of the int8 functions, set by PrepareGruInt8().
struct GruInt8Params {
  // A real multiplier, as MultiplyByQuantizedMultiplier() takes it.
  struct Multiplier {
    int32_t multiplier;
    int shift;
  };
  int32_t input_zero_point;
  int32_t state_zero_point;
  // From the accumulators of input @ kernel to the input parts of the
  // activations' inputs.
  Multiplier gate_input;
  Multiplier candidate_input;
  // From the accumulators of hidden state @ recurrent kernel to the recurrent
  // parts of the activations' inputs. For the candidate when reset_after is
  // false, the hidden state is the reset-gated one, which is int16.
  Multiplier gate_recurrent;
  Multiplier candidate_recurrent;
  // From the candidate hidden state to units of the hidden state scale, with 7
  // more fractional bits.
  Multiplier candidate_to_state;
};

// Sets int8_params from the quantization of the layer's tensors. params must
// have its activations and reset_after set. Returns false if a scale is not
// positive, a zero point is not an int8 value, or the scales are too far apart
// for the fixed-point arithmetic.
bool PrepareGruInt8(const GruParams& params,
                    const GruQuantization& quantization,
                    GruInt8Params* int8_params);

// Returns true if activation is the value of a TfLiteFusedActivation that the
// GRU supports: kTfLiteActNone (linear), kTfLiteActRelu, kTfLiteActTanh or
// kTfLiteActSigmoid. Takes an int so that a value read from a model can be
// checked before it is converted to the enum.
bool IsSupportedGruActivation(int activation);

// Size in bytes of the scratch buffer that GruStep() needs.
size_t GruStepScratchBufferSize(const GruParams& params);

// Size in bytes of the scratch buffer that GruSequence() needs, including
// the GruStep() scratch buffer.
size_t GruSequenceScratchBufferSize(const GruParams& params);

// The same sizes, in bytes, for the int8 overloads.
size_t GruStepInt8ScratchBufferSize(const GruParams& params);
size_t GruSequenceInt8ScratchBufferSize(const GruParams& params);

// Computes one GRU time step for all batches.
//
// input_projection: input @ kernel + input_bias for this time step,
//   (batch_size, 3 * U).
// hidden_state_in: hidden state of the previous time step, (batch_size, U).
// recurrent_weights: the recurrent kernel transposed to the FullyConnected
//   weights layout, (3 * U, U).
// recurrent_bias: (3 * U), or nullptr for no bias. Ignored when reset_after
//   is false.
// hidden_state_out: new hidden state, (batch_size, U). May be the same buffer
//   as hidden_state_in.
// scratch: GruStepScratchBufferSize() bytes, float aligned.
void GruStep(const GruParams& params, const float* input_projection,
             const float* hidden_state_in, const float* recurrent_weights,
             const float* recurrent_bias, float* hidden_state_out,
             float* scratch);

// The int8 version of GruStep(). The input projection is in two int16 parts:
// gate_projection: for the update and reset gates, (batch_size, 2 * U).
// candidate_projection: for the candidate hidden state, (batch_size, U).
// recurrent_multipliers and recurrent_shifts: the multiplier of each row of
//   recurrent_weights, (3 * U) each: int8_params.gate_recurrent for the first
//   2 * U and int8_params.candidate_recurrent for the last U. Ignored when
//   reset_after is false.
// scratch: GruStepInt8ScratchBufferSize() bytes, int16 aligned.
void GruStep(const GruParams& params, const GruInt8Params& int8_params,
             const int16_t* gate_projection,
             const int16_t* candidate_projection, const int8_t* hidden_state_in,
             const int8_t* recurrent_weights, const int32_t* recurrent_bias,
             const int32_t* recurrent_multipliers, const int* recurrent_shifts,
             int8_t* hidden_state_out, int16_t* scratch);

// Runs the GRU over all time steps of input, starting from
// initial_hidden_state. kernel and recurrent_kernel are in the Keras layout;
// they are transposed into scratch for FullyConnected on every call.
//
// input_bias and recurrent_bias may be nullptr for no bias.
// output: (batch_size, time_steps, U) when return_sequences is true. Else
//   (batch_size, U), and it may be the same buffer as initial_hidden_state.
//   Either way it includes the final hidden state, as the last time step or as
//   the whole output, so there is no separate output for that.
// scratch: GruSequenceScratchBufferSize() bytes, float aligned.
void GruSequence(const GruParams& params, const float* input,
                 const float* initial_hidden_state, const float* kernel,
                 const float* recurrent_kernel, const float* input_bias,
                 const float* recurrent_bias, float* output, float* scratch);

// The int8 version of GruSequence(). The biases may be nullptr, and the initial
// hidden state and the output the same buffer, as in the float version.
// scratch: GruSequenceInt8ScratchBufferSize() bytes, int32 aligned.
void GruSequence(const GruParams& params, const GruInt8Params& int8_params,
                 const int8_t* input, const int8_t* initial_hidden_state,
                 const int8_t* kernel, const int8_t* recurrent_kernel,
                 const int32_t* input_bias, const int32_t* recurrent_bias,
                 int8_t* output, int32_t* scratch);

}  // namespace micro
}  // namespace tflite

#endif  // TENSORFLOW_LITE_MICRO_KERNELS_GRU_HELPER_H_
