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

#include <cstdint>
#include <cstring>
#include <limits>

#include "tensorflow/lite/micro/kernels/internal/compatibility.h"
#include "tensorflow/lite/micro/kernels/internal/reference/fully_connected.h"
#include "tensorflow/lite/micro/kernels/internal/reference/logistic.h"
#include "tensorflow/lite/micro/kernels/internal/reference/tanh.h"
#include "tensorflow/lite/micro/kernels/internal/reference/transpose.h"
#include "tensorflow/lite/micro/kernels/internal/runtime_shape.h"
#include "tensorflow/lite/micro/kernels/internal/types.h"

namespace tflite {
namespace micro {
namespace {

// output (rows, cols) = input (rows, depth) @ weights^T + bias, where weights
// is (cols, depth) in the FullyConnected layout. bias may be nullptr.
void MatMul(const float* input, int rows, int depth, const float* weights,
            int cols, const float* bias, float* output) {
  FullyConnectedParams op_params = {};
  op_params.float_activation_min = std::numeric_limits<float>::lowest();
  op_params.float_activation_max = std::numeric_limits<float>::max();
  const int32_t input_dims[] = {rows, depth};
  const int32_t weights_dims[] = {cols, depth};
  const int32_t output_dims[] = {rows, cols};
  reference_ops::FullyConnected(op_params, RuntimeShape(2, input_dims), input,
                                RuntimeShape(2, weights_dims), weights,
                                RuntimeShape(1, cols), bias,
                                RuntimeShape(2, output_dims), output);
}

// Transposes the (rows, cols) matrix input into the (cols, rows) matrix
// output.
void Transpose2D(const float* input, int rows, int cols, float* output) {
  TransposeParams params = {};
  params.perm_count = 2;
  params.perm[0] = 1;
  params.perm[1] = 0;
  const int32_t input_dims[] = {rows, cols};
  const int32_t output_dims[] = {cols, rows};
  reference_ops::Transpose(params, RuntimeShape(2, input_dims), input,
                           RuntimeShape(2, output_dims), output);
}

// Transposes input (batch_size, time_steps, input_size) to time-major
// (time_steps, batch_size, input_size).
void TransposeToTimeMajor(const float* input, int batch_size, int time_steps,
                          int input_size, float* output) {
  TransposeParams params = {};
  params.perm_count = 3;
  params.perm[0] = 1;
  params.perm[1] = 0;
  params.perm[2] = 2;
  const int32_t input_dims[] = {batch_size, time_steps, input_size};
  const int32_t output_dims[] = {time_steps, batch_size, input_size};
  reference_ops::Transpose(params, RuntimeShape(3, input_dims), input,
                           RuntimeShape(3, output_dims), output);
}

// Applies activation in place to size contiguous values.
void ApplyActivation(TfLiteFusedActivation activation, int size, float* data) {
  const RuntimeShape shape(1, size);
  switch (activation) {
    case kTfLiteActNone:
      break;
    case kTfLiteActRelu:
      for (int i = 0; i < size; ++i) {
        data[i] = data[i] > 0.0f ? data[i] : 0.0f;
      }
      break;
    case kTfLiteActSigmoid:
      reference_ops::Logistic(shape, data, shape, data);
      break;
    case kTfLiteActTanh:
      reference_ops::Tanh(shape, data, shape, data);
      break;
    default:
      // Not supported: see IsSupportedGruActivation().
      TFLITE_DCHECK(false);
      break;
  }
}

// Number of floats in each part of the GruSequence() scratch buffer.
int KernelScratchSize(const GruParams& params) {
  return 3 * params.units * params.input_size;
}

int RecurrentKernelScratchSize(const GruParams& params) {
  return 3 * params.units * params.units;
}

int TimeMajorInputScratchSize(const GruParams& params) {
  // With one batch, the input is already time-major.
  return params.batch_size > 1
             ? params.time_steps * params.batch_size * params.input_size
             : 0;
}

int InputProjectionScratchSize(const GruParams& params) {
  return params.time_steps * params.batch_size * 3 * params.units;
}

}  // namespace

bool IsSupportedGruActivation(int activation) {
  switch (activation) {
    case kTfLiteActNone:
    case kTfLiteActRelu:
    case kTfLiteActTanh:
    case kTfLiteActSigmoid:
      return true;
    default:
      return false;
  }
}

size_t GruStepScratchBufferSize(const GruParams& params) {
  // Recurrent projection, (batch_size, 3 * U). When reset_after is false,
  // also the reset-gated hidden state, (batch_size, U).
  const int units_per_batch = (params.reset_after ? 3 : 4) * params.units;
  return static_cast<size_t>(params.batch_size) * units_per_batch *
         sizeof(float);
}

size_t GruSequenceScratchBufferSize(const GruParams& params) {
  return static_cast<size_t>(KernelScratchSize(params) +
                             RecurrentKernelScratchSize(params) +
                             TimeMajorInputScratchSize(params) +
                             InputProjectionScratchSize(params)) *
             sizeof(float) +
         GruStepScratchBufferSize(params);
}

// One GRU time step. With U = units, x the input projection for this step and
// h_tm1 the previous hidden state, both split into the gates [z, r, h]:
//
//   z  = recurrent_activation(x_z + h_tm1 @ RK_z)        update gate
//   r  = recurrent_activation(x_r + h_tm1 @ RK_r)        reset gate
//   hh = activation(x_h + r * (h_tm1 @ RK_h + b_h))      reset_after = true
//   hh = activation(x_h + (r * h_tm1) @ RK_h)            reset_after = false
//   h  = z * h_tm1 + (1 - z) * hh                        new hidden state
//
// where RK_z, RK_r and RK_h are the U-column slices of the recurrent kernel
// for each gate, and the recurrent bias (b_z, b_r, b_h) is added to the
// recurrent projection when reset_after is true. The two reset_after modes
// differ only in where the reset gate is applied, which changes how much of
// the recurrent matrix multiply can be done before r is known.
void GruStep(const GruParams& params, const float* input_projection,
             const float* hidden_state_in, const float* recurrent_weights,
             const float* recurrent_bias, float* hidden_state_out,
             float* scratch) {
  const int batch_size = params.batch_size;
  const int units = params.units;
  const int gate_size = 3 * units;

  // The first batch_size * 3U floats of scratch hold the recurrent
  // projection, which is turned into the gate values in place.
  float* recurrent_projection = scratch;

  // After either branch below, z and hh point at batch 0's update gate and
  // candidate hidden state. The two branches lay their gate values out
  // differently, so the distance from one batch's values to the next is
  // given by z_stride and hh_stride.
  const float* z;
  const float* hh;
  int z_stride;
  int hh_stride;

  if (params.reset_after) {
    // The reset gate is applied after the recurrent matrix multiply, so one
    // multiply covers all three gates. recurrent_projection becomes
    // (batch_size, 3U): for each batch, [rec_z, rec_r, rec_h], each including
    // its part of the recurrent bias.
    MatMul(hidden_state_in, batch_size, units, recurrent_weights, gate_size,
           recurrent_bias, recurrent_projection);

    // Each batch's gate values are computed in place over its row of
    // recurrent_projection. The z and r values of a row are contiguous, but
    // rows are 3U apart, so the activations are applied one row at a time.
    for (int b = 0; b < batch_size; ++b) {
      const float* x = input_projection + b * gate_size;
      float* gates = recurrent_projection + b * gate_size;

      // Update and reset gates: z = recurrent_activation(x_z + rec_z) and
      // r = recurrent_activation(x_r + rec_r), computed together over the
      // first 2U values of the row.
      for (int i = 0; i < 2 * units; ++i) {
        gates[i] += x[i];
      }
      ApplyActivation(params.recurrent_activation, 2 * units, gates);

      // Candidate hidden state: hh = activation(x_h + r * rec_h), written
      // over rec_h in the last U values of the row.
      const float* r = gates + units;
      float* h = gates + 2 * units;
      for (int i = 0; i < units; ++i) {
        h[i] = x[2 * units + i] + r[i] * h[i];
      }
      ApplyActivation(params.activation, units, h);
    }

    // Each row is [z, r, hh], so both strides are a full row.
    z = recurrent_projection;
    hh = recurrent_projection + 2 * units;
    z_stride = gate_size;
    hh_stride = gate_size;
  } else {
    // The reset gate is applied to the hidden state before the multiply for
    // the h gate, so the z and r gates must be computed first, and the
    // recurrent matrix multiply is done in two parts. recurrent_projection
    // is split into two contiguous blocks:
    //   zr: (batch_size, 2U), each row [z, r]
    //   h:  (batch_size, U), each row hh
    // There is no recurrent bias in this mode; Keras keeps a single bias,
    // which is already in the input projection.
    float* zr = recurrent_projection;
    float* h = recurrent_projection + batch_size * 2 * units;
    // The reset-gated hidden state r * h_tm1, (batch_size, U), in the last
    // batch_size * U floats of scratch.
    float* reset_hidden_state = scratch + batch_size * gate_size;

    // Update and reset gates: z, r = recurrent_activation(x_zr + h_tm1 @
    // [RK_z, RK_r]). The first 2U rows of recurrent_weights are the z and r
    // gates' weights, so the multiply uses just those rows.
    MatMul(hidden_state_in, batch_size, units, recurrent_weights, 2 * units,
           nullptr, zr);
    for (int b = 0; b < batch_size; ++b) {
      const float* x = input_projection + b * gate_size;
      float* gates = zr + b * 2 * units;
      for (int i = 0; i < 2 * units; ++i) {
        gates[i] += x[i];
      }
    }
    // zr holds only z and r values, so one call covers every batch.
    ApplyActivation(params.recurrent_activation, batch_size * 2 * units, zr);

    // Candidate hidden state: hh = activation(x_h + (r * h_tm1) @ RK_h).
    // First apply the reset gate to the previous hidden state.
    for (int b = 0; b < batch_size; ++b) {
      const float* r = zr + b * 2 * units + units;
      for (int i = 0; i < units; ++i) {
        reset_hidden_state[b * units + i] =
            r[i] * hidden_state_in[b * units + i];
      }
    }
    // Then multiply it by the h gate's weights, the last U rows of
    // recurrent_weights, and add the input's contribution to the h gate.
    MatMul(reset_hidden_state, batch_size, units,
           recurrent_weights + 2 * units * units, units, nullptr, h);
    for (int b = 0; b < batch_size; ++b) {
      const float* x = input_projection + b * gate_size;
      for (int i = 0; i < units; ++i) {
        h[b * units + i] += x[2 * units + i];
      }
    }
    // h holds only hh values, so one call covers every batch.
    ApplyActivation(params.activation, batch_size * units, h);

    // z rows are 2U apart (each row is [z, r]); hh rows are U apart.
    z = zr;
    hh = h;
    z_stride = 2 * units;
    hh_stride = units;
  }

  // New hidden state: h = z * h_tm1 + (1 - z) * hh. The update gate z blends
  // the previous hidden state with the candidate. Each element of
  // hidden_state_in is read only to compute the same element of
  // hidden_state_out, and all other reads of hidden_state_in are finished,
  // so the two may be the same buffer (GruSequence() relies on this).
  for (int b = 0; b < batch_size; ++b) {
    const float* z_b = z + b * z_stride;
    const float* hh_b = hh + b * hh_stride;
    const float* h_tm1 = hidden_state_in + b * units;
    float* h = hidden_state_out + b * units;
    for (int i = 0; i < units; ++i) {
      h[i] = z_b[i] * h_tm1[i] + (1.0f - z_b[i]) * hh_b[i];
    }
  }
}

// Runs the GRU over every time step: the equivalent of CustomGRU's
// _gru_sequence(). The work that does not depend on the hidden state is done
// once up front: transposing the weights, making the input time-major (for
// more than one batch) and projecting the input of every time step with a
// single FullyConnected. The loop then calls GruStep() once per time step,
// so each step does only the recurrent part, as in the unfused CustomGRU.
void GruSequence(const GruParams& params, const float* input,
                 const float* initial_hidden_state, const float* kernel,
                 const float* recurrent_kernel, const float* input_bias,
                 const float* recurrent_bias, float* output,
                 float* final_hidden_state, float* scratch) {
  TFLITE_DCHECK_GT(params.batch_size, 0);
  TFLITE_DCHECK_GE(params.time_steps, 0);
  TFLITE_DCHECK_GT(params.input_size, 0);
  TFLITE_DCHECK_GT(params.units, 0);

  const int batch_size = params.batch_size;
  const int time_steps = params.time_steps;
  const int input_size = params.input_size;
  const int units = params.units;
  const int gate_size = 3 * units;
  const int state_size = batch_size * units;

  // Scratch buffer layout, in order (sizes in floats):
  //   kernel_weights:    3U * input_size, the kernel transposed
  //   recurrent_weights: 3U * U, the recurrent kernel transposed
  //   time_major_input:  time_steps * batch_size * input_size when
  //                      batch_size > 1, else empty
  //   input_projection:  time_steps * batch_size * 3U, the input projection
  //                      of every time step, time-major
  //   step_scratch:      GruStepScratchBufferSize() bytes, for GruStep()
  float* kernel_weights = scratch;
  float* recurrent_weights = kernel_weights + KernelScratchSize(params);
  float* time_major_input =
      recurrent_weights + RecurrentKernelScratchSize(params);
  float* input_projection =
      time_major_input + TimeMajorInputScratchSize(params);
  float* step_scratch = input_projection + InputProjectionScratchSize(params);

  // FullyConnected takes its weights as (output size, input size), the
  // transpose of the Keras layout, so transpose both kernels:
  //   kernel (input_size, 3U) -> kernel_weights (3U, input_size)
  //   recurrent_kernel (U, 3U) -> recurrent_weights (3U, U)
  // Row g of each transposed matrix holds the weights for gate column g, so
  // the z, r and h gates are the row ranges [0, U), [U, 2U) and [2U, 3U).
  Transpose2D(kernel, input_size, gate_size, kernel_weights);
  Transpose2D(recurrent_kernel, units, gate_size, recurrent_weights);

  // The input is batch-major, (batch_size, time_steps, input_size), so the
  // input vectors of one time step are time_steps * input_size floats apart.
  // FullyConnected needs them contiguous, so make the input time-major,
  // (time_steps, batch_size, input_size). With one batch, the two layouts
  // are the same and the input is used as is.
  if (batch_size > 1) {
    TransposeToTimeMajor(input, batch_size, time_steps, input_size,
                         time_major_input);
    input = time_major_input;
  }

  // Input projection for every time step at once: multiply each input vector
  // by the kernel and add the input bias, giving each vector's contribution
  // to the z, r and h gates. The input is time-major here, so the result is
  // too: (time_steps, batch_size, 3U), and the batch_size rows of time step t
  // are contiguous, starting at row t * batch_size. This is one
  // FullyConnected over time_steps * batch_size rows, rather than one per
  // time step, at the cost of holding every step's projection in scratch.
  MatMul(input, time_steps * batch_size, input_size, kernel_weights, gate_size,
         input_bias, input_projection);

  // The hidden state is carried from step to step in final_hidden_state,
  // which GruStep() updates in place; after the last step it holds the final
  // hidden state. When the caller passes the same buffer for the initial and
  // final hidden state, it already holds the initial state.
  if (final_hidden_state != initial_hidden_state) {
    std::memcpy(final_hidden_state, initial_hidden_state,
                state_size * sizeof(float));
  }

  for (int t = 0; t < time_steps; ++t) {
    // Update the hidden state in place with time step t's input projection,
    // (batch_size, 3U).
    GruStep(params, input_projection + t * batch_size * gate_size,
            final_hidden_state, recurrent_weights, recurrent_bias,
            final_hidden_state, step_scratch);

    if (params.return_sequences) {
      // Copy the new hidden state to output[b, t, :] for each batch b. The
      // source is contiguous ((batch_size, U)), but the output is
      // batch-major, (batch_size, time_steps, U), so for a fixed t the batch
      // rows are time_steps * U floats apart and each batch needs its own
      // copy. With one batch this is a single memcpy. Writing the output
      // time-major and transposing it at the end would allow one copy per
      // step, but would cost another batch_size * time_steps * U floats of
      // scratch and an extra pass over the output.
      for (int b = 0; b < batch_size; ++b) {
        std::memcpy(output + (b * time_steps + t) * units,
                    final_hidden_state + b * units, units * sizeof(float));
      }
    }
  }

  // Without return_sequences, the output is just the final hidden state,
  // (batch_size, U). The caller may pass the same buffer for both.
  if (!params.return_sequences && output != final_hidden_state) {
    std::memcpy(output, final_hidden_state, state_size * sizeof(float));
  }
}

}  // namespace micro
}  // namespace tflite
