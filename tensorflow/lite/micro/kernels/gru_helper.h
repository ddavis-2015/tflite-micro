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

// Float32 evaluation of a Keras-style GRU layer, as computed by the CustomGRU
// layer of python/tflite_micro/tflm/ops/gru-notebook.py (the "tflm.gru"
// fusable operation).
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

#ifndef TENSORFLOW_LITE_MICRO_KERNELS_GRU_HELPER_H_
#define TENSORFLOW_LITE_MICRO_KERNELS_GRU_HELPER_H_

#include <cstddef>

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

// Runs the GRU over all time steps of input, starting from
// initial_hidden_state. kernel and recurrent_kernel are in the Keras layout;
// they are transposed into scratch for FullyConnected on every call.
//
// input_bias and recurrent_bias may be nullptr for no bias.
// output: (batch_size, time_steps, U) when return_sequences is true, else
//   (batch_size, U).
// final_hidden_state: hidden state after the last time step, (batch_size, U).
//   May be the same buffer as initial_hidden_state.
// scratch: GruSequenceScratchBufferSize() bytes, float aligned.
void GruSequence(const GruParams& params, const float* input,
                 const float* initial_hidden_state, const float* kernel,
                 const float* recurrent_kernel, const float* input_bias,
                 const float* recurrent_bias, float* output,
                 float* final_hidden_state, float* scratch);

}  // namespace micro
}  // namespace tflite

#endif  // TENSORFLOW_LITE_MICRO_KERNELS_GRU_HELPER_H_
