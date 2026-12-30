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
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "tensorflow/lite/micro/kernels/internal/common.h"
#include "tensorflow/lite/micro/kernels/internal/compatibility.h"
#include "tensorflow/lite/micro/kernels/internal/quantization_util.h"
#include "tensorflow/lite/micro/kernels/internal/reference/fully_connected.h"
#include "tensorflow/lite/micro/kernels/internal/reference/integer_ops/fully_connected.h"
#include "tensorflow/lite/micro/kernels/internal/reference/integer_ops/logistic.h"
#include "tensorflow/lite/micro/kernels/internal/reference/integer_ops/tanh.h"
#include "tensorflow/lite/micro/kernels/internal/reference/logistic.h"
#include "tensorflow/lite/micro/kernels/internal/reference/tanh.h"
#include "tensorflow/lite/micro/kernels/internal/reference/transpose.h"
#include "tensorflow/lite/micro/kernels/internal/runtime_shape.h"
#include "tensorflow/lite/micro/kernels/internal/types.h"

namespace tflite {
namespace micro {
namespace {

// The int8 GRU
// ------------
// The int8 functions compute the same equations as the float ones (see
// GruStep()) with integer arithmetic only; gru_helper.h lists the number format
// of every value. PrepareGruInt8() does all of the floating-point work, turning
// the scales of the tensors into fixed-point multipliers. It is meant to be
// called once, so that running the layer needs no floating point.
//
// Each time step goes from int8 to int16 and back to int8:
//
//   int8 input and state -> matrix multiplies -> int16 parts -> added, giving
//   the int16 inputs of the activations -> int16 gates and candidate hidden
//   state -> blended with the previous state -> int8 state
//
// The values in between are int16 because rounding them to int8 would add an
// error of up to half an int8 step each time, and the state carries the errors
// of a time step into all of the later ones. Rounding to int8 only once, at the
// end, keeps the error of a time step close to the half int8 step that is
// unavoidable. The matrix multiplies, tanh and sigmoid are the
// reference_integer_ops ones that the int8 LSTM kernel also uses, with the same
// int16 formats for the tables.
//
// In the comments below, sizes and errors given in "steps" are in int8
// quantization steps of the hidden state, each of which is state_scale. A step
// of the sequence is always called a time step.
//
// Scales of the weights:
//
// The weights are symmetric (zero point 0) with one scale per tensor. They are
// symmetric because that is the TFLite quantization specification for int8
// weights, and because a weight zero point would add a term that depends on the
// input to every multiply. GruQuantization has no field for a weight zero
// point, so the caller has to check that it is 0. The input and the hidden
// state can be asymmetric.
//
// One scale per tensor is coarser here than in the LSTM kernel. The LSTM has
// eight weight tensors, an input one and a recurrent one for each of its gates,
// each with its own scale. This GRU packs its three gates, z, r and h, in one
// kernel and one recurrent_kernel, so all three share a scale, which is set by
// the largest weight of the three. If the weights of one gate are much larger
// than those of the others, the others use only a few of the 255 int8 levels
// and lose precision. The biases do too, since their scales are products of
// these, but they are int32 and have precision to spare.
//
// A scale for each gate would avoid that, and is possible without changing the
// arithmetic: gate_input and gate_recurrent would become separate multipliers
// for z and r (the candidate already has its own). The matrix multiply that
// GruStep() does for all three gates already takes a multiplier for each row of
// the weights, and the others would need the same. It is not done because a
// model has nowhere to put those scales except as per-channel scales of the
// last axis of the kernels, and no such model exists to show that it is needed.

// Formats of the inputs and the results of the int16 tanh and sigmoid. They are
// fixed by reference_integer_ops::Tanh() and Logistic(), whose lookup tables
// take Q3.12, [-8, 8), and give Q0.15, [-1, 1). Outside of that input range
// both functions are within 0.0004 of their limits, so little is lost by
// saturating. The gates also use Q3.12 for their input when their activation is
// relu or linear.
constexpr int kActivationInputBits = 12;
constexpr int kUnitRangeBits = 15;

// The input of an activation is the sum of an input part (from the layer's
// input and the kernel) and a recurrent part (from the hidden state and the
// recurrent kernel). Until they are added, the parts have this many fewer
// fractional bits than the sum, which doubles their range for each bit.
//
// The parts need more range than the sum because they can be large with
// opposite signs. For example, 4 + (-20) = -16 is far below the range of Q3.12,
// and closes a sigmoid gate. If each part was first saturated to [-8, 8), the
// sum would be 4 + (-8) = -4, which leaves the gate open by 0.018. That is
// enough to move the new state by several steps, when the candidate is far from
// the previous state.
//
// The value is a compromise, chosen by measuring random layers: with 0, errors
// like the above were as large as 154 steps in layers with large weights. With
// 1 there were none above 1 step. 2 and 3 gave larger errors again, because the
// parts are rounded more coarsely.
constexpr int kPartShift = 1;

// Range of the candidate hidden state's format for relu and linear, relative to
// the largest absolute value of the hidden state: see CandidateInputBits().
constexpr double kCandidateHeadroom = 8.0;

// Fractional bits, below a step, that the previous and the candidate hidden
// states have when they are blended. With 7, the difference of the previous
// state from its zero point, which is up to 255 steps, still fits in 16 bits,
// and rounding the candidate to 1/128 of a step adds almost nothing to the
// error.
constexpr int kStateExtraBits = 7;

// For reset_after = false, the reset gate is multiplied by the previous hidden
// state before the matrix multiply. An int16 gate times a state less its zero
// point, which is in [-255, 255], takes 24 bits. This shift is the smallest
// that makes it fit in the int16 that FullyConnected takes. The result has
// gate_bits - kResetStateShift fractional bits below a step: 7 when the gate is
// Q0.15 and 4 when it is Q3.12.
constexpr int kResetStateShift = 8;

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

// Integer version: input is int8 or int16 with the given zero point, weights is
// int8 with zero point 0, and output is int16 with zero point 0.
//
// For each output value, FullyConnected adds up (input - input_zero_point) *
// weight and the bias in an accumulator of BiasType, whose scale is the input
// scale times the weights scale. It then multiplies the sum by multiplier,
// which PrepareGruInt8() has set to convert that scale to the one of the
// output, and saturates the result to int16. The output has zero point 0, and
// so no output offset, so that values can be added and multiplied without
// correcting for it.
//
// BiasType is int32 for int8 input, and int64 for int16 input, where a product
// takes 23 bits and an int32 could overflow after a few hundred of them. These
// are the types that TFLite uses for the biases of int8 and int16 layers.
template <typename InputType, typename BiasType>
void MatMul(const InputType* input, int32_t input_zero_point,
            const GruInt8Params::Multiplier& multiplier, int rows, int depth,
            const int8_t* weights, int cols, const BiasType* bias,
            int16_t* output) {
  FullyConnectedParams op_params = {};
  op_params.input_offset = -input_zero_point;
  op_params.output_multiplier = multiplier.multiplier;
  op_params.output_shift = multiplier.shift;
  op_params.quantized_activation_min = std::numeric_limits<int16_t>::min();
  op_params.quantized_activation_max = std::numeric_limits<int16_t>::max();
  const int32_t input_dims[] = {rows, depth};
  const int32_t weights_dims[] = {cols, depth};
  const int32_t output_dims[] = {rows, cols};
  reference_integer_ops::FullyConnected(op_params, RuntimeShape(2, input_dims),
                                        input, RuntimeShape(2, weights_dims),
                                        weights, RuntimeShape(1, cols), bias,
                                        RuntimeShape(2, output_dims), output);
}

// The same for int8 input, with a multiplier for each of the cols values of an
// output row, instead of one for all of them: value c of each row is scaled by
// multipliers[c] and shifts[c]. This lets one matrix multiply give results that
// are in different formats.
//
// FullyConnectedPerChannel() exists for weights that have a scale for each
// output channel. The weights here have a single scale, and it is the formats
// of the results that differ, but a multiplier combines both, so it does not
// matter to the function which of the two varies.
void MatMul(const int8_t* input, int32_t input_zero_point,
            const int32_t* multipliers, const int* shifts, int rows, int depth,
            const int8_t* weights, int cols, const int32_t* bias,
            int16_t* output) {
  FullyConnectedParams op_params = {};
  op_params.input_offset = -input_zero_point;
  op_params.quantized_activation_min = std::numeric_limits<int16_t>::min();
  op_params.quantized_activation_max = std::numeric_limits<int16_t>::max();
  const int32_t input_dims[] = {rows, depth};
  const int32_t weights_dims[] = {cols, depth};
  const int32_t output_dims[] = {rows, cols};
  reference_integer_ops::FullyConnectedPerChannel(
      op_params, multipliers, shifts, RuntimeShape(2, input_dims), input,
      RuntimeShape(2, weights_dims), weights, RuntimeShape(1, cols), bias,
      RuntimeShape(2, output_dims), output);
}

// Transposes the (rows, cols) matrix input into the (cols, rows) matrix
// output.
template <typename T>
void Transpose2D(const T* input, int rows, int cols, T* output) {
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
template <typename T>
void TransposeToTimeMajor(const T* input, int batch_size, int time_steps,
                          int input_size, T* output) {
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

// Integer version. For tanh and sigmoid, data must have kActivationInputBits
// fractional bits and is replaced by values with kUnitRangeBits of them. For
// relu and linear, data can have any number of fractional bits and keeps it:
// ActivationOutputBits() gives the number for every activation.
//
// An input_multiplier of 0 tells Logistic() and Tanh() that the scale of their
// input is a power of 2, and a left shift of 0 that it is Q3.12, which is the
// format of their tables' index, so that they do not need to rescale it. Both
// read each value before writing the result, so they can work in place.
void ApplyActivation(TfLiteFusedActivation activation, int size,
                     int16_t* data) {
  const RuntimeShape shape(1, size);
  switch (activation) {
    case kTfLiteActNone:
      break;
    case kTfLiteActRelu:
      for (int i = 0; i < size; ++i) {
        data[i] = std::max<int16_t>(data[i], 0);
      }
      break;
    case kTfLiteActSigmoid:
      reference_integer_ops::Logistic(/*input_multiplier=*/0,
                                      /*input_left_shift=*/0, size, data, data);
      break;
    case kTfLiteActTanh:
      reference_integer_ops::Tanh(/*input_multiplier=*/0,
                                  /*input_left_shift=*/0, shape, data, shape,
                                  data);
      break;
    default:
      // Not supported: see IsSupportedGruActivation().
      TFLITE_DCHECK(false);
      break;
  }
}

// Returns true for the activations whose results are in [-1, 1]. These use the
// lookup tables, which fix the formats of their input and result. relu and
// linear have neither a table nor a limit on their results, so their format is
// free, and has to be chosen from the range of the values instead.
bool IsUnitRange(TfLiteFusedActivation activation) {
  return activation == kTfLiteActTanh || activation == kTfLiteActSigmoid;
}

// Returns the fractional bits of the result of the integer ApplyActivation(),
// for an input with input_bits fractional bits.
int ActivationOutputBits(TfLiteFusedActivation activation, int input_bits) {
  return IsUnitRange(activation) ? kUnitRangeBits : input_bits;
}

// Returns the fractional bits of the input of the candidate hidden state's
// activation, given the quantization of the hidden state.
//
// For tanh and sigmoid it is the format of their tables. For relu and linear,
// the candidate can be any size, so a fixed format would either saturate or be
// too coarse, depending on the layer. The hidden state's quantization is a
// guide to its size, because the new state is a blend of the previous state and
// the candidate: h = z * h_tm1 + (1 - z) * hh. The candidate can still be much
// larger than any state, when 1 - z is small, or when a linear z is not between
// 0 and 1.
//
// So the range is at least kCandidateHeadroom (8) times the largest state, and
// is rounded up to a power of 2 so that the format is a number of fractional
// bits, as the other int16 formats are. That makes it less than or equal to 16
// times the largest state. The largest state is from 128 to 255 steps,
// depending on the zero point, so one unit of the int16 is from 1/32 to 1/8 of
// a step: more headroom would make the rounding noticeable, and less would
// saturate more often.
//
// The result is limited to what an int16 can have. At the upper limit the state
// is so small that a range of [-1, 1) is already more than the headroom. The
// lower limit is only reached with a state in the thousands.
int CandidateInputBits(TfLiteFusedActivation activation, double state_scale,
                       int32_t state_zero_point) {
  if (IsUnitRange(activation)) {
    return kActivationInputBits;
  }
  const double max_state =
      state_scale *
      std::max(std::numeric_limits<int8_t>::max() - state_zero_point,
               state_zero_point - std::numeric_limits<int8_t>::min());
  // frexp() gives the smallest range_bits for which max_state *
  // kCandidateHeadroom < 2^range_bits. An int16 has kUnitRangeBits bits besides
  // the sign, and those not needed for the range are fractional.
  int range_bits;
  std::frexp(max_state * kCandidateHeadroom, &range_bits);
  return std::clamp(kUnitRangeBits - range_bits, 0, kUnitRangeBits);
}

// Converts value to int16, limiting it to the largest or smallest int16 when it
// does not fit. A plain conversion would wrap around and change its sign,
// turning a gate that is wide open into a closed one.
int16_t SaturateToInt16(int32_t value) {
  return static_cast<int16_t>(
      std::clamp<int32_t>(value, std::numeric_limits<int16_t>::min(),
                          std::numeric_limits<int16_t>::max()));
}

// Adds the input part and the recurrent part of the input of an activation,
// which have kPartShift fewer fractional bits than the result (see kPartShift).
// The sum and the shift are done in int32, where they cannot overflow, so that
// the only saturation is that of the complete sum. The shift is written as a
// multiplication because shifting a negative value left is undefined in C++17.
int16_t AddParts(int32_t input_part, int32_t recurrent_part) {
  return SaturateToInt16((input_part + recurrent_part) * (1 << kPartShift));
}

// Returns value / 2^shift, rounded to the nearest integer, with halves rounded
// up. shift must be positive. Used to remove fractional bits after a
// multiplication: a shift alone would always round down, and the hidden state
// would drift down a little further with every time step.
template <typename T>
T RoundingRightShift(T value, int shift) {
  return (value + (static_cast<T>(1) << (shift - 1))) >> shift;
}

// Converts real_multiplier to the fixed-point form of
// MultiplyByQuantizedMultiplier(): an int32 that represents a fraction in [0.5,
// 1), times 2^shift. A multiplier that is too small for that, below about
// 2^-32, becomes 0.
//
// Returns false if shift is 8 or more, which is when real_multiplier is 128 or
// more. The int64 version of MultiplyByQuantizedMultiplier() does not allow it,
// and the int32 version shifts its operand left by shift, which can overflow. A
// shift of up to 7 leaves room for int32 operands of at least 2^24, which takes
// more than 500 products of full-scale int8 values to reach. Multipliers this
// large mean that the smallest change of the operand moves the result by 128 or
// more, so the scales do not suit the formats and the result would be
// meaningless anyway. Typical multipliers are below 1.
bool SetMultiplier(double real_multiplier,
                   GruInt8Params::Multiplier* multiplier) {
  QuantizeMultiplier(real_multiplier, &multiplier->multiplier,
                     &multiplier->shift);
  return multiplier->shift < 8;
}

// Returns true if scale can be a quantization scale. The test for a finite
// value also rejects NaN, which QuantizeMultiplier() would turn into an
// arbitrary multiplier.
bool IsValidScale(float scale) { return std::isfinite(scale) && scale > 0.0f; }

// Returns true if value fits in an int8, as the zero point of an int8 tensor
// must. The int16 and int32 arithmetic relies on it: value - zero_point is then
// in [-255, 255].
bool IsInt8(int32_t value) {
  return value >= std::numeric_limits<int8_t>::min() &&
         value <= std::numeric_limits<int8_t>::max();
}

// Number of values in each part of the GruSequence() scratch buffer.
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

int HiddenStateScratchSize(const GruParams& params) {
  // Without return_sequences, the hidden state is kept in the output.
  return params.return_sequences ? params.batch_size * params.units : 0;
}

// Number of values in each of the two int8-only parts, recurrent_multipliers
// and recurrent_shifts.
int RecurrentMultiplierScratchSize(const GruParams& params) {
  // Without reset_after, GruStep() does not use them.
  return params.reset_after ? 3 * params.units : 0;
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
                             InputProjectionScratchSize(params) +
                             HiddenStateScratchSize(params)) *
             sizeof(float) +
         GruStepScratchBufferSize(params);
}

size_t GruStepInt8ScratchBufferSize(const GruParams& params) {
  // The same values as for GruStepScratchBufferSize(), but int16: the gates and
  // the candidate hidden state, (batch_size, 3 * U), and, when reset_after is
  // false, the reset-gated hidden state, (batch_size, U).
  const int units_per_batch = (params.reset_after ? 3 : 4) * params.units;
  return static_cast<size_t>(params.batch_size) * units_per_batch *
         sizeof(int16_t);
}

size_t GruSequenceInt8ScratchBufferSize(const GruParams& params) {
  // The same parts as for GruSequenceScratchBufferSize(), and the multipliers
  // of the recurrent matrix multiply. The results of the matrix multiplies are
  // int16. The transposed copies of the weights and the input, and the hidden
  // state, keep the int8 type of the tensors. GruSequence() describes the
  // layout.
  return static_cast<size_t>(RecurrentMultiplierScratchSize(params)) *
             (sizeof(int32_t) + sizeof(int)) +
         static_cast<size_t>(InputProjectionScratchSize(params)) *
             sizeof(int16_t) +
         GruStepInt8ScratchBufferSize(params) +
         static_cast<size_t>(KernelScratchSize(params) +
                             RecurrentKernelScratchSize(params) +
                             TimeMajorInputScratchSize(params) +
                             HiddenStateScratchSize(params)) *
             sizeof(int8_t);
}

bool PrepareGruInt8(const GruParams& params,
                    const GruQuantization& quantization,
                    GruInt8Params* int8_params) {
  // Check everything that comes from the model first: the arithmetic below, and
  // that of GruStep(), relies on it.
  if (!IsValidScale(quantization.input_scale) ||
      !IsValidScale(quantization.state_scale) ||
      !IsValidScale(quantization.kernel_scale) ||
      !IsValidScale(quantization.recurrent_kernel_scale) ||
      !IsInt8(quantization.input_zero_point) ||
      !IsInt8(quantization.state_zero_point)) {
    return false;
  }
  int8_params->input_zero_point = quantization.input_zero_point;
  int8_params->state_zero_point = quantization.state_zero_point;

  const double state_scale = static_cast<double>(quantization.state_scale);

  // The int16 formats that depend on the layer: the fractional bits of the
  // gates, and of the input of the candidate's activation. They are not stored,
  // because GruStep() can derive the first from the activation, and only needs
  // the second as part of the multipliers.
  const int gate_bits =
      ActivationOutputBits(params.recurrent_activation, kActivationInputBits);
  const int candidate_bits = CandidateInputBits(params.activation, state_scale,
                                                quantization.state_zero_point);

  // Each multiplier is the scale of the value it is applied to divided by the
  // scale of the result, which is 2^-bits: std::ldexp(x, bits) is x / 2^-bits.
  // The products are in double because the product of two float scales needs
  // more bits than a float has, and the multipliers have 31.
  //
  // The scale of an accumulator is the product of the scales of what is
  // multiplied, and is the scale that the biases must have too, since they are
  // added to it directly.
  const double input_scale = static_cast<double>(quantization.input_scale) *
                             static_cast<double>(quantization.kernel_scale);
  const double recurrent_scale =
      state_scale * static_cast<double>(quantization.recurrent_kernel_scale);

  // The matrix multiplies give the parts of the activations' inputs, which have
  // fewer fractional bits than the inputs themselves (see kPartShift). The
  // gates and the candidate have separate multipliers because the candidate's
  // format depends on its activation.
  const int gate_part_bits = kActivationInputBits - kPartShift;
  const int candidate_part_bits = candidate_bits - kPartShift;

  // With reset_after, the candidate's matrix multiply takes the int8 hidden
  // state, whose scale is state_scale. Without it, it takes the reset-gated
  // state, whose scale is smaller by the fractional bits that the gate adds,
  // less those that GruStep() shifts out.
  const int reset_state_bits =
      params.reset_after ? 0 : gate_bits - kResetStateShift;

  // The last multiplier converts the candidate hidden state, after its
  // activation, to units of 1/2^kStateExtraBits of a step.
  return SetMultiplier(std::ldexp(input_scale, gate_part_bits),
                       &int8_params->gate_input) &&
         SetMultiplier(std::ldexp(input_scale, candidate_part_bits),
                       &int8_params->candidate_input) &&
         SetMultiplier(std::ldexp(recurrent_scale, gate_part_bits),
                       &int8_params->gate_recurrent) &&
         SetMultiplier(std::ldexp(recurrent_scale,
                                  candidate_part_bits - reset_state_bits),
                       &int8_params->candidate_recurrent) &&
         SetMultiplier(std::ldexp(1.0 / state_scale,
                                  kStateExtraBits -
                                      ActivationOutputBits(params.activation,
                                                           candidate_bits)),
                       &int8_params->candidate_to_state);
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

// The int8 version of the time step above: the same equations, with the number
// formats given at the top of gru_helper.h.
//
// As there, one matrix multiply covers all three gates when reset_after is
// true, and it takes two when it is false. The candidate can have a different
// format from the gates, so the single multiply has a multiplier for each row
// of the weights: recurrent_multipliers and recurrent_shifts, which
// GruSequence() sets once for all of the time steps.
void GruStep(const GruParams& params, const GruInt8Params& int8_params,
             const int16_t* gate_projection,
             const int16_t* candidate_projection, const int8_t* hidden_state_in,
             const int8_t* recurrent_weights, const int32_t* recurrent_bias,
             const int32_t* recurrent_multipliers, const int* recurrent_shifts,
             int8_t* hidden_state_out, int16_t* scratch) {
  const int batch_size = params.batch_size;
  const int units = params.units;
  const int gate_size = 3 * units;
  const int state_size = batch_size * units;
  const int32_t state_zero_point = int8_params.state_zero_point;
  const int gate_bits =
      ActivationOutputBits(params.recurrent_activation, kActivationInputBits);

  // As in the float version, the two branches below leave the update gate and
  // the candidate hidden state in different layouts: z and hh point at those of
  // batch 0, and z_stride and hh_stride are the distances to the next batch's.
  const int16_t* z;
  const int16_t* hh;
  int z_stride;
  int hh_stride;

  if (params.reset_after) {
    // The recurrent parts of all three gates, (batch_size, 3U): for each batch,
    // [rec_z, rec_r, rec_h], each including its part of the recurrent bias. The
    // values of each row are then replaced by [z, r, hh].
    MatMul(hidden_state_in, state_zero_point, recurrent_multipliers,
           recurrent_shifts, batch_size, units, recurrent_weights, gate_size,
           recurrent_bias, scratch);

    for (int b = 0; b < batch_size; ++b) {
      int16_t* gates = scratch + b * gate_size;

      // Update and reset gates: z = recurrent_activation(x_z + rec_z) and
      // r = recurrent_activation(x_r + rec_r). The input part is already in the
      // same format as the recurrent part, so they only have to be added.
      const int16_t* x_zr = gate_projection + b * 2 * units;
      for (int i = 0; i < 2 * units; ++i) {
        gates[i] = AddParts(x_zr[i], gates[i]);
      }
      ApplyActivation(params.recurrent_activation, 2 * units, gates);

      // Candidate hidden state: hh = activation(x_h + r * rec_h). Multiply the
      // int16 result of the matrix multiply by the gate, and shift out the
      // gate's fractional bits to get back the format it had. The product of
      // two int16 values fits in an int32.
      //
      // A tanh or sigmoid gate can only make rec_h smaller. A relu or linear
      // one, in Q3.12, can make it up to 8 times larger, so it can overflow an
      // int16.
      const int16_t* x_h = candidate_projection + b * units;
      const int16_t* r = gates + units;
      int16_t* h = gates + 2 * units;
      for (int i = 0; i < units; ++i) {
        const int16_t reset_part = SaturateToInt16(
            RoundingRightShift<int32_t>(r[i] * h[i], gate_bits));
        h[i] = AddParts(x_h[i], reset_part);
      }
      ApplyActivation(params.activation, units, h);
    }

    z = scratch;
    hh = scratch + 2 * units;
    z_stride = gate_size;
    hh_stride = gate_size;
  } else {
    // The matrix multiply for the candidate needs the reset gate, so there are
    // two, each with a single multiplier. scratch has three blocks:
    //   zr:                 (batch_size, 2U), each row [z, r]
    //   h:                  (batch_size, U), each row hh
    //   reset_hidden_state: (batch_size, U)
    // There is no recurrent bias in this mode.
    int16_t* zr = scratch;
    int16_t* h = scratch + 2 * state_size;
    int16_t* reset_hidden_state = scratch + 3 * state_size;

    // Update and reset gates: z, r = recurrent_activation(x_zr + h_tm1 @ [RK_z,
    // RK_r]). The first 2U rows of the weights are those of z and r. zr has no
    // other values, so one call of the activation covers every batch.
    MatMul<int8_t, int32_t>(hidden_state_in, state_zero_point,
                            int8_params.gate_recurrent, batch_size, units,
                            recurrent_weights, 2 * units, nullptr, zr);
    for (int i = 0; i < 2 * state_size; ++i) {
      zr[i] = AddParts(gate_projection[i], zr[i]);
    }
    ApplyActivation(params.recurrent_activation, 2 * state_size, zr);

    // Candidate hidden state: hh = activation(x_h + (r * h_tm1) @ RK_h).
    // Multiply the hidden state by the gate first. The result is kept as int16
    // rather than rounded back to int8, because the rounding error of every
    // unit would be multiplied by its weight and added up by the matrix
    // multiply. Subtracting the zero point of the state here gives it zero
    // point 0. There is no bias, but the type of the accumulator has to be
    // given: see MatMul().
    for (int b = 0; b < batch_size; ++b) {
      const int16_t* r = zr + b * 2 * units + units;
      for (int i = 0; i < units; ++i) {
        const int32_t h_tm1 = hidden_state_in[b * units + i] - state_zero_point;
        reset_hidden_state[b * units + i] = static_cast<int16_t>(
            RoundingRightShift<int32_t>(r[i] * h_tm1, kResetStateShift));
      }
    }
    MatMul<int16_t, int64_t>(reset_hidden_state, /*input_zero_point=*/0,
                             int8_params.candidate_recurrent, batch_size, units,
                             recurrent_weights + 2 * units * units, units,
                             nullptr, h);
    for (int i = 0; i < state_size; ++i) {
      h[i] = AddParts(candidate_projection[i], h[i]);
    }
    ApplyActivation(params.activation, state_size, h);

    z = zr;
    hh = h;
    z_stride = 2 * units;
    hh_stride = units;
  }

  // New hidden state: h = z * h_tm1 + (1 - z) * hh.
  //
  // The two hidden states have different scales, so both are first put in units
  // of 1/2^kStateExtraBits of a step, with zero point 0: the previous one
  // exactly, with a shift, and the candidate with its multiplier. The products
  // with the gate then have gate_bits + kStateExtraBits fractional bits below a
  // step. These are removed from the sum of both products, not from each, so
  // that the new state is rounded only once. Then the zero point is added back.
  //
  // The products are int64: 1 - z can take more than 16 bits, and the candidate
  // more than 20, when it is much larger than the previous state.
  //
  // one is 1.0 in the format of the gate. For Q0.15 that is 32768, which does
  // not fit in an int16, so 1 - z is computed in int32.
  //
  // As in the float version, hidden_state_in is only read here to compute the
  // same element of hidden_state_out, so the two may be the same buffer.
  const int32_t one = 1 << gate_bits;
  for (int b = 0; b < batch_size; ++b) {
    const int16_t* z_b = z + b * z_stride;
    const int16_t* hh_b = hh + b * hh_stride;
    for (int i = 0; i < units; ++i) {
      const int index = b * units + i;
      const int32_t previous =
          (hidden_state_in[index] - state_zero_point) * (1 << kStateExtraBits);
      const int32_t candidate = MultiplyByQuantizedMultiplier(
          static_cast<int32_t>(hh_b[i]),
          int8_params.candidate_to_state.multiplier,
          int8_params.candidate_to_state.shift);
      const int64_t sum = static_cast<int64_t>(z_b[i]) * previous +
                          static_cast<int64_t>(one - z_b[i]) * candidate;
      const int64_t state =
          RoundingRightShift(sum, gate_bits + kStateExtraBits) +
          state_zero_point;
      // The range of the int8 state is that of the values the model was
      // calibrated with, and others can be outside of it.
      hidden_state_out[index] = static_cast<int8_t>(
          std::clamp<int64_t>(state, std::numeric_limits<int8_t>::min(),
                              std::numeric_limits<int8_t>::max()));
    }
  }
}

namespace {

// Runs the GRU over every time step: the equivalent of CustomGRU's
// _gru_sequence(). The work that does not depend on the hidden state is done
// once up front: transposing the weights, making the input time-major (for
// more than one batch) and projecting the input of every time step with a
// single FullyConnected. The loop then calls GruStep() once per time step,
// so each step does only the recurrent part, as in the unfused CustomGRU.
//
// Shared by the float and int8 versions of GruSequence(), which provide:
//   hidden_state: where the hidden state is kept from step to step,
//     (batch_size, U). Without return_sequences it must be the output, which is
//     then the final hidden state and needs no copy. With return_sequences it
//     is a part of the scratch buffer: the output cannot be used, because there
//     the values of one time step are not contiguous for more than one batch.
//   kernel_weights, recurrent_weights and time_major_input: their parts of the
//     scratch buffer.
//   project_input(input, rows): multiplies the rows of input by kernel_weights
//     and adds the input bias, writing the input projection.
//   step(t): GruStep() for time step t, updating hidden_state in place.
// Only these differ between the two: the rest moves values without computing
// anything, so it is the same for float and int8 (T), and sharing it keeps the
// two versions from diverging. They are lambdas of the callers because the int8
// projection has a different type and layout from the float one.
template <typename T, typename ProjectInput, typename Step>
void RunSequence(const GruParams& params, const T* input,
                 const T* initial_hidden_state, const T* kernel,
                 const T* recurrent_kernel, T* output, T* hidden_state,
                 T* kernel_weights, T* recurrent_weights, T* time_major_input,
                 ProjectInput project_input, Step step) {
  TFLITE_DCHECK_GT(params.batch_size, 0);
  TFLITE_DCHECK_GE(params.time_steps, 0);
  TFLITE_DCHECK_GT(params.input_size, 0);
  TFLITE_DCHECK_GT(params.units, 0);
  TFLITE_DCHECK(params.return_sequences || hidden_state == output);

  const int batch_size = params.batch_size;
  const int time_steps = params.time_steps;
  const int input_size = params.input_size;
  const int units = params.units;
  const int gate_size = 3 * units;
  const int state_size = batch_size * units;

  // FullyConnected takes its weights as (output size, input size), the
  // transpose of the Keras layout, so transpose both kernels:
  //   kernel (input_size, 3U) -> kernel_weights (3U, input_size)
  //   recurrent_kernel (U, 3U) -> recurrent_weights (3U, U)
  // Row g of each transposed matrix holds the weights for gate column g, so
  // the z, r and h gates are the row ranges [0, U), [U, 2U) and [2U, 3U).
  Transpose2D(kernel, input_size, gate_size, kernel_weights);
  Transpose2D(recurrent_kernel, units, gate_size, recurrent_weights);

  // The input is batch-major, (batch_size, time_steps, input_size), so the
  // input vectors of one time step are time_steps * input_size values apart.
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
  project_input(input, time_steps * batch_size);

  // The hidden state is carried from step to step in hidden_state, which
  // GruStep() updates in place. When the caller passes the same buffer for the
  // initial hidden state and the output, it already holds the initial state.
  if (hidden_state != initial_hidden_state) {
    std::memcpy(hidden_state, initial_hidden_state, state_size * sizeof(T));
  }

  for (int t = 0; t < time_steps; ++t) {
    // Update the hidden state in place with time step t's input projection,
    // (batch_size, 3U).
    step(t);

    if (params.return_sequences) {
      // Copy the new hidden state to output[b, t, :] for each batch b. The
      // source is contiguous ((batch_size, U)), but the output is
      // batch-major, (batch_size, time_steps, U), so for a fixed t the batch
      // rows are time_steps * U values apart and each batch needs its own
      // copy. With one batch this is a single memcpy. Writing the output
      // time-major and transposing it at the end would allow one copy per
      // step, but would cost another batch_size * time_steps * U values of
      // scratch and an extra pass over the output.
      for (int b = 0; b < batch_size; ++b) {
        std::memcpy(output + (b * time_steps + t) * units,
                    hidden_state + b * units, units * sizeof(T));
      }
    }
  }
}

}  // namespace

void GruSequence(const GruParams& params, const float* input,
                 const float* initial_hidden_state, const float* kernel,
                 const float* recurrent_kernel, const float* input_bias,
                 const float* recurrent_bias, float* output, float* scratch) {
  // Scratch buffer layout, in order (sizes in floats):
  //   kernel_weights:    3U * input_size, the kernel transposed
  //   recurrent_weights: 3U * U, the recurrent kernel transposed
  //   time_major_input:  time_steps * batch_size * input_size when
  //                      batch_size > 1, else empty
  //   input_projection:  time_steps * batch_size * 3U, the input projection
  //                      of every time step, time-major
  //   state_scratch:     batch_size * U, the hidden state between time steps,
  //                      when return_sequences is true, else empty
  //   step_scratch:      GruStepScratchBufferSize() bytes, for GruStep()
  float* kernel_weights = scratch;
  float* recurrent_weights = kernel_weights + KernelScratchSize(params);
  float* time_major_input =
      recurrent_weights + RecurrentKernelScratchSize(params);
  float* input_projection =
      time_major_input + TimeMajorInputScratchSize(params);
  float* state_scratch = input_projection + InputProjectionScratchSize(params);
  float* step_scratch = state_scratch + HiddenStateScratchSize(params);
  float* hidden_state = params.return_sequences ? state_scratch : output;

  const int gate_size = 3 * params.units;
  RunSequence(
      params, input, initial_hidden_state, kernel, recurrent_kernel, output,
      hidden_state, kernel_weights, recurrent_weights, time_major_input,
      [&](const float* time_major, int rows) {
        MatMul(time_major, rows, params.input_size, kernel_weights, gate_size,
               input_bias, input_projection);
      },
      [&](int t) {
        GruStep(params, input_projection + t * params.batch_size * gate_size,
                hidden_state, recurrent_weights, recurrent_bias, hidden_state,
                step_scratch);
      });
}

void GruSequence(const GruParams& params, const GruInt8Params& int8_params,
                 const int8_t* input, const int8_t* initial_hidden_state,
                 const int8_t* kernel, const int8_t* recurrent_kernel,
                 const int32_t* input_bias, const int32_t* recurrent_bias,
                 int8_t* output, int32_t* scratch) {
  const int units = params.units;
  const int state_size = params.batch_size * units;

  // Scratch buffer layout, in order (sizes in values of the given type):
  //   recurrent_multipliers: int32, 3U when reset_after is true, else empty
  //   recurrent_shifts:      int, 3U when reset_after is true, else empty
  //   gate_projection:       int16, time_steps * batch_size * 2U
  //   candidate_projection:  int16, time_steps * batch_size * U
  //   step_scratch:          int16, GruStepInt8ScratchBufferSize() bytes
  //   kernel_weights:        int8, 3U * input_size
  //   recurrent_weights:     int8, 3U * U
  //   time_major_input:      int8, time_steps * batch_size * input_size when
  //                          batch_size > 1, else empty
  //   state_scratch:         int8, batch_size * U when return_sequences is
  //                          true, else empty
  //
  // These are the parts of the float version and the multipliers, in the order
  // of the size of their type, so that each is aligned whatever the sizes of
  // the others, without padding. The input projection is in two parts because
  // the candidate hidden state can have a different format from the gates.
  int32_t* recurrent_multipliers = scratch;
  int* recurrent_shifts = reinterpret_cast<int*>(
      recurrent_multipliers + RecurrentMultiplierScratchSize(params));
  int16_t* gate_projection = reinterpret_cast<int16_t*>(
      recurrent_shifts + RecurrentMultiplierScratchSize(params));
  int16_t* candidate_projection =
      gate_projection + params.time_steps * 2 * state_size;
  int16_t* step_scratch = gate_projection + InputProjectionScratchSize(params);
  int8_t* kernel_weights = reinterpret_cast<int8_t*>(step_scratch) +
                           GruStepInt8ScratchBufferSize(params);
  int8_t* recurrent_weights = kernel_weights + KernelScratchSize(params);
  int8_t* time_major_input =
      recurrent_weights + RecurrentKernelScratchSize(params);
  int8_t* state_scratch = time_major_input + TimeMajorInputScratchSize(params);
  int8_t* hidden_state = params.return_sequences ? state_scratch : output;

  // The multiplier of each row of recurrent_weights, for the single matrix
  // multiply that GruStep() does when reset_after is true. The first 2U rows
  // are those of the update and reset gates, and the last U the candidate's.
  // They are the same for every time step, so they are set here and not there.
  // They are in scratch because their number depends on the layer, and
  // GruInt8Params, which is meant to be kept between calls, has a fixed size.
  for (int i = 0; i < RecurrentMultiplierScratchSize(params); ++i) {
    const GruInt8Params::Multiplier& multiplier =
        i < 2 * units ? int8_params.gate_recurrent
                      : int8_params.candidate_recurrent;
    recurrent_multipliers[i] = multiplier.multiplier;
    recurrent_shifts[i] = multiplier.shift;
  }

  RunSequence(
      params, input, initial_hidden_state, kernel, recurrent_kernel, output,
      hidden_state, kernel_weights, recurrent_weights, time_major_input,
      [&](const int8_t* time_major, int rows) {
        // The input part of every activation's input, for all time steps. One
        // matrix multiply for the update and reset gates, which are the first
        // 2U rows of the weights and values of the bias, and one for the
        // candidate, which is the last U. Each has its own multiplier.
        MatMul(time_major, int8_params.input_zero_point, int8_params.gate_input,
               rows, params.input_size, kernel_weights, 2 * units, input_bias,
               gate_projection);
        MatMul(time_major, int8_params.input_zero_point,
               int8_params.candidate_input, rows, params.input_size,
               kernel_weights + 2 * units * params.input_size, units,
               input_bias != nullptr ? input_bias + 2 * units : nullptr,
               candidate_projection);
      },
      [&](int t) {
        GruStep(params, int8_params, gate_projection + t * 2 * state_size,
                candidate_projection + t * state_size, hidden_state,
                recurrent_weights, recurrent_bias, recurrent_multipliers,
                recurrent_shifts, hidden_state, step_scratch);
      });
}

}  // namespace micro
}  // namespace tflite
