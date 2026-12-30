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

// Reference kernel for the "tflm.gru" custom operation: a Keras-style GRU
// layer, fused into one operation by the TFLite converter (see the CustomGRU
// layer of python/tflite_micro/tflm/ops/gru-notebook.py). The computation is
// done by GruSequence() in gru_helper.
//
// Inputs:
//   0 input:            (batch_size, time_steps, input_size)
//   1 initial state:    (batch_size, units)
//   2 kernel:           (input_size, 3 * units), Keras layout
//   3 recurrent kernel: (units, 3 * units), Keras layout
//   4 input bias:       (3 * units)
//   5 recurrent bias:   (3 * units), not used when reset_after is false
// Outputs:
//   0 output:           (batch_size, time_steps, units) when the layer returns
//                       sequences, else (batch_size, units)
//   1 final state:      (batch_size, units)
//
// Custom options, a flexbuffer map made by the TFLite converter from the
// attributes that CustomGRU gives the operation:
//   activation:           TfLiteFusedActivation value (int)
//   recurrent_activation: TfLiteFusedActivation value (int)
//   reset_after:          bool
// The activations can be linear (kTfLiteActNone), relu, tanh or sigmoid.
//
// return_sequences is taken from the rank of output 0. TFLM cannot resize
// tensors, so the output shapes in the model must be static and match the
// input shapes.
//
// Types: either every tensor is float32, or they are int8 with int32 biases. An
// int8 layer must have the quantization that gru_helper.h describes:
//   - one scale and zero point per tensor; there is no per-channel quantization
//   - initial state, output and final state: all the same scale and zero point
//   - kernel and recurrent kernel: zero point 0
//   - input bias: scale input scale * kernel scale, zero point 0
//   - recurrent bias: scale state scale * recurrent kernel scale, zero point 0.
//     Not checked when reset_after is false.

#include <cmath>

#include "tensorflow/lite/micro/builtin_op_data.h"
#include "tensorflow/lite/micro/flatbuffer_utils.h"
#include "tensorflow/lite/micro/kernels/gru_helper.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_common.h"
#include "tensorflow/lite/micro/micro_context.h"
#include "tensorflow/lite/micro/micro_log.h"

namespace tflite {
namespace micro {
namespace {

constexpr int kGruInputTensor = 0;
constexpr int kGruInitialStateTensor = 1;
constexpr int kGruKernelTensor = 2;
constexpr int kGruRecurrentKernelTensor = 3;
constexpr int kGruInputBiasTensor = 4;
constexpr int kGruRecurrentBiasTensor = 5;
constexpr int kGruNumInputs = 6;

constexpr int kGruOutputTensor = 0;
constexpr int kGruFinalStateTensor = 1;
constexpr int kGruNumOutputs = 2;

// Indices of the custom options in the flexbuffer map's values, which are in
// the alphabetical order of their keys.
constexpr int kGruActivationIndex = 0;           // "activation"
constexpr int kGruRecurrentActivationIndex = 1;  // "recurrent_activation"
constexpr int kGruResetAfterIndex = 2;           // "reset_after"
constexpr int kGruNumOptions = 3;

struct OpDataGru {
  GruParams params;
  // Only set, in GruPrepare(), when the layer is int8.
  GruInt8Params int8_params;
  // Index of the GruSequence() scratch buffer, requested in GruPrepare().
  int scratch_buffer_index;
};

// Returns true if tensor has num_dims dimensions, equal to dims.
bool HasDims(const TfLiteTensor* tensor, int num_dims, const int* dims) {
  if (NumDimensions(tensor) != num_dims) {
    return false;
  }
  for (int i = 0; i < num_dims; ++i) {
    if (SizeOfDimension(tensor, i) != dims[i]) {
      return false;
    }
  }
  return true;
}

// Sets the layer settings in params from the operation's custom options.
TfLiteStatus ParseGruOptions(const char* buffer, size_t length,
                             GruParams* params) {
  if (buffer == nullptr || length == 0) {
    MicroPrintf("GRU has no custom options");
    return kTfLiteError;
  }
  const FlexbufferWrapper options(reinterpret_cast<const uint8_t*>(buffer),
                                  length);
  if (options.size() != kGruNumOptions) {
    MicroPrintf("GRU has %d custom options, not %d",
                static_cast<int>(options.size()), kGruNumOptions);
    return kTfLiteError;
  }

  const int activation = options.ElementAsInt32(kGruActivationIndex);
  const int recurrent_activation =
      options.ElementAsInt32(kGruRecurrentActivationIndex);
  if (!IsSupportedGruActivation(activation) ||
      !IsSupportedGruActivation(recurrent_activation)) {
    MicroPrintf("GRU doesn't support activation %d, recurrent activation %d",
                activation, recurrent_activation);
    return kTfLiteError;
  }
  params->activation = static_cast<TfLiteFusedActivation>(activation);
  params->recurrent_activation =
      static_cast<TfLiteFusedActivation>(recurrent_activation);
  params->reset_after = options.ElementAsBool(kGruResetAfterIndex);
  return kTfLiteOk;
}

// Returns true if tensor has a single scale and zero point. For a tensor with
// per-channel quantization, tensor->params has only those of the first channel.
bool IsPerTensorQuantized(const TfLiteTensor* tensor) {
  if (tensor->quantization.type != kTfLiteAffineQuantization ||
      tensor->quantization.params == nullptr) {
    return true;
  }
  const auto* quantization =
      static_cast<const TfLiteAffineQuantization*>(tensor->quantization.params);
  return quantization->scale == nullptr || quantization->scale->size == 1;
}

// Returns true if bias has zero point 0 and the scale of the accumulators it is
// added to: the product of the scales of input and weights. A converter can
// compute the product with a different rounding, so it need not be exact.
bool IsBiasQuantization(const TfLiteTensor* bias, const TfLiteTensor* input,
                        const TfLiteTensor* weights) {
  constexpr double kTolerance = 1e-5;
  const double scale = static_cast<double>(input->params.scale) *
                       static_cast<double>(weights->params.scale);
  return bias->params.zero_point == 0 &&
         std::abs(static_cast<double>(bias->params.scale) - scale) <=
             kTolerance * scale;
}

// Checks the quantization of the tensors of an int8 layer, and sets int8_params
// from it. Everything that GruSequence() assumes about the quantization is
// checked here, because a model that does not follow it would otherwise run and
// give wrong results. params must be set already.
TfLiteStatus SetGruInt8Params(const TfLiteTensor* const* inputs,
                              const TfLiteTensor* const* outputs,
                              const GruParams& params,
                              GruInt8Params* int8_params) {
  for (int i = 0; i < kGruNumInputs; ++i) {
    if (!IsPerTensorQuantized(inputs[i])) {
      MicroPrintf("GRU doesn't support per-channel quantization (input %d)", i);
      return kTfLiteError;
    }
  }

  const TfLiteTensor* input = inputs[kGruInputTensor];
  const TfLiteTensor* state = inputs[kGruInitialStateTensor];
  const TfLiteTensor* kernel = inputs[kGruKernelTensor];
  const TfLiteTensor* recurrent_kernel = inputs[kGruRecurrentKernelTensor];

  // The hidden state of one time step is copied to the outputs, and is the
  // input of the next time step, without being rescaled.
  for (int i = 0; i < kGruNumOutputs; ++i) {
    if (!IsPerTensorQuantized(outputs[i]) ||
        outputs[i]->params.scale != state->params.scale ||
        outputs[i]->params.zero_point != state->params.zero_point) {
      MicroPrintf(
          "GRU output %d must have the same quantization as the initial state",
          i);
      return kTfLiteError;
    }
  }
  if (kernel->params.zero_point != 0 ||
      recurrent_kernel->params.zero_point != 0) {
    MicroPrintf("GRU kernels must have zero point 0");
    return kTfLiteError;
  }
  // GruSequence() ignores the recurrent bias when reset_after is false.
  if (!IsBiasQuantization(inputs[kGruInputBiasTensor], input, kernel) ||
      (params.reset_after &&
       !IsBiasQuantization(inputs[kGruRecurrentBiasTensor], state,
                           recurrent_kernel))) {
    MicroPrintf(
        "GRU biases must have zero point 0 and the product of the scales of "
        "their input and kernel as their scale");
    return kTfLiteError;
  }

  GruQuantization quantization;
  quantization.input_scale = input->params.scale;
  quantization.input_zero_point = input->params.zero_point;
  quantization.state_scale = state->params.scale;
  quantization.state_zero_point = state->params.zero_point;
  quantization.kernel_scale = kernel->params.scale;
  quantization.recurrent_kernel_scale = recurrent_kernel->params.scale;
  if (!PrepareGruInt8(params, quantization, int8_params)) {
    MicroPrintf("GRU doesn't support the scales or zero points of its tensors");
    return kTfLiteError;
  }
  return kTfLiteOk;
}

// Checks the types and shapes of the operation's tensors and sets the sizes
// and return_sequences in params from them.
TfLiteStatus SetGruParams(TfLiteContext* context,
                          const TfLiteTensor* const* inputs,
                          const TfLiteTensor* const* outputs,
                          GruParams* params) {
  for (int i = 0; i < kGruNumInputs; ++i) {
    TF_LITE_ENSURE(context, inputs[i] != nullptr);
  }
  for (int i = 0; i < kGruNumOutputs; ++i) {
    TF_LITE_ENSURE(context, outputs[i] != nullptr);
  }

  // The type of the input is that of every tensor, except for int32 biases in
  // an int8 layer. A mix, such as float32 with int8 weights, is not supported.
  const TfLiteType type = inputs[kGruInputTensor]->type;
  if (type != kTfLiteFloat32 && type != kTfLiteInt8) {
    MicroPrintf("GRU doesn't support input type %s", TfLiteTypeGetName(type));
    return kTfLiteError;
  }
  const TfLiteType bias_type = type == kTfLiteInt8 ? kTfLiteInt32 : type;
  for (int i = 0; i < kGruNumInputs; ++i) {
    const bool is_bias =
        i == kGruInputBiasTensor || i == kGruRecurrentBiasTensor;
    TF_LITE_ENSURE_TYPES_EQ(context, inputs[i]->type,
                            is_bias ? bias_type : type);
  }
  for (int i = 0; i < kGruNumOutputs; ++i) {
    TF_LITE_ENSURE_TYPES_EQ(context, outputs[i]->type, type);
  }

  // Layer sizes, from the input and the recurrent kernel.
  const TfLiteTensor* input = inputs[kGruInputTensor];
  const TfLiteTensor* recurrent_kernel = inputs[kGruRecurrentKernelTensor];
  TF_LITE_ENSURE_EQ(context, NumDimensions(input), 3);
  TF_LITE_ENSURE_EQ(context, NumDimensions(recurrent_kernel), 2);
  const int batch_size = SizeOfDimension(input, 0);
  const int time_steps = SizeOfDimension(input, 1);
  const int input_size = SizeOfDimension(input, 2);
  const int units = SizeOfDimension(recurrent_kernel, 0);
  TF_LITE_ENSURE(context, batch_size > 0);
  TF_LITE_ENSURE(context, time_steps > 0);
  TF_LITE_ENSURE(context, input_size > 0);
  TF_LITE_ENSURE(context, units > 0);
  const int gate_size = 3 * units;

  // Every other input must match those sizes.
  const int state_dims[] = {batch_size, units};
  const int kernel_dims[] = {input_size, gate_size};
  const int recurrent_kernel_dims[] = {units, gate_size};
  const int bias_dims[] = {gate_size};
  TF_LITE_ENSURE(context,
                 HasDims(inputs[kGruInitialStateTensor], 2, state_dims));
  TF_LITE_ENSURE(context, HasDims(inputs[kGruKernelTensor], 2, kernel_dims));
  TF_LITE_ENSURE(context, HasDims(recurrent_kernel, 2, recurrent_kernel_dims));
  TF_LITE_ENSURE(context, HasDims(inputs[kGruInputBiasTensor], 1, bias_dims));
  TF_LITE_ENSURE(context,
                 HasDims(inputs[kGruRecurrentBiasTensor], 1, bias_dims));

  // The layer returns the whole sequence when output 0 has a time dimension.
  // Both outputs are written in full, so their shapes in the model must be
  // the actual shapes: a dimension the converter left unknown (stored as 1)
  // would leave the output buffer too small.
  const TfLiteTensor* output = outputs[kGruOutputTensor];
  const bool return_sequences = NumDimensions(output) == 3;
  const int sequence_dims[] = {batch_size, time_steps, units};
  const bool output_ok = return_sequences ? HasDims(output, 3, sequence_dims)
                                          : HasDims(output, 2, state_dims);
  if (!output_ok) {
    MicroPrintf(
        "GRU output 0 must have the static shape (%d, %d, %d) or "
        "(%d, %d)",
        batch_size, time_steps, units, batch_size, units);
    return kTfLiteError;
  }
  TF_LITE_ENSURE(context,
                 HasDims(outputs[kGruFinalStateTensor], 2, state_dims));

  params->batch_size = batch_size;
  params->time_steps = time_steps;
  params->input_size = input_size;
  params->units = units;
  params->return_sequences = return_sequences;
  return kTfLiteOk;
}

void* GruInit(TfLiteContext* context, const char* buffer, size_t length) {
  MicroContext* micro_context = GetMicroContext(context);
  OpDataGru* data = static_cast<OpDataGru*>(
      micro_context->AllocatePersistentBuffer(sizeof(OpDataGru)));
  if (data == nullptr ||
      ParseGruOptions(buffer, length, &data->params) != kTfLiteOk) {
    // GruInit() cannot return an error, so GruPrepare() reports it.
    return nullptr;
  }
  return data;
}

TfLiteStatus GruPrepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE(context, node->user_data != nullptr);
  TF_LITE_ENSURE_EQ(context, NumInputs(node), kGruNumInputs);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), kGruNumOutputs);
  OpDataGru* data = static_cast<OpDataGru*>(node->user_data);

  MicroContext* micro_context = GetMicroContext(context);
  TfLiteTensor* inputs[kGruNumInputs];
  for (int i = 0; i < kGruNumInputs; ++i) {
    inputs[i] = micro_context->AllocateTempInputTensor(node, i);
  }
  TfLiteTensor* outputs[kGruNumOutputs];
  for (int i = 0; i < kGruNumOutputs; ++i) {
    outputs[i] = micro_context->AllocateTempOutputTensor(node, i);
  }

  TfLiteStatus status = SetGruParams(context, inputs, outputs, &data->params);
  if (status == kTfLiteOk) {
    size_t scratch_size;
    if (inputs[kGruInputTensor]->type == kTfLiteInt8) {
      status =
          SetGruInt8Params(inputs, outputs, data->params, &data->int8_params);
      scratch_size = GruSequenceInt8ScratchBufferSize(data->params);
    } else {
      scratch_size = GruSequenceScratchBufferSize(data->params);
    }
    if (status == kTfLiteOk) {
      status = context->RequestScratchBufferInArena(
          context, scratch_size, &data->scratch_buffer_index);
    }
  }

  for (TfLiteTensor* tensor : inputs) {
    if (tensor != nullptr) {
      micro_context->DeallocateTempTfLiteTensor(tensor);
    }
  }
  for (TfLiteTensor* tensor : outputs) {
    if (tensor != nullptr) {
      micro_context->DeallocateTempTfLiteTensor(tensor);
    }
  }
  return status;
}

TfLiteStatus GruEval(TfLiteContext* context, TfLiteNode* node) {
  TFLITE_DCHECK(node->user_data != nullptr);
  const OpDataGru& data = *static_cast<const OpDataGru*>(node->user_data);

  const TfLiteEvalTensor* input =
      tflite::micro::GetEvalInput(context, node, kGruInputTensor);
  const TfLiteEvalTensor* initial_state =
      tflite::micro::GetEvalInput(context, node, kGruInitialStateTensor);
  const TfLiteEvalTensor* kernel =
      tflite::micro::GetEvalInput(context, node, kGruKernelTensor);
  const TfLiteEvalTensor* recurrent_kernel =
      tflite::micro::GetEvalInput(context, node, kGruRecurrentKernelTensor);
  const TfLiteEvalTensor* input_bias =
      tflite::micro::GetEvalInput(context, node, kGruInputBiasTensor);
  const TfLiteEvalTensor* recurrent_bias =
      tflite::micro::GetEvalInput(context, node, kGruRecurrentBiasTensor);
  TfLiteEvalTensor* output =
      tflite::micro::GetEvalOutput(context, node, kGruOutputTensor);
  TfLiteEvalTensor* final_state =
      tflite::micro::GetEvalOutput(context, node, kGruFinalStateTensor);

  void* scratch = context->GetScratchBuffer(context, data.scratch_buffer_index);
  TF_LITE_ENSURE(context, scratch != nullptr);

  switch (input->type) {
    case kTfLiteFloat32:
      GruSequence(data.params, tflite::micro::GetTensorData<float>(input),
                  tflite::micro::GetTensorData<float>(initial_state),
                  tflite::micro::GetTensorData<float>(kernel),
                  tflite::micro::GetTensorData<float>(recurrent_kernel),
                  tflite::micro::GetTensorData<float>(input_bias),
                  tflite::micro::GetTensorData<float>(recurrent_bias),
                  tflite::micro::GetTensorData<float>(output),
                  tflite::micro::GetTensorData<float>(final_state),
                  static_cast<float*>(scratch));
      return kTfLiteOk;
    case kTfLiteInt8:
      GruSequence(data.params, data.int8_params,
                  tflite::micro::GetTensorData<int8_t>(input),
                  tflite::micro::GetTensorData<int8_t>(initial_state),
                  tflite::micro::GetTensorData<int8_t>(kernel),
                  tflite::micro::GetTensorData<int8_t>(recurrent_kernel),
                  tflite::micro::GetTensorData<int32_t>(input_bias),
                  tflite::micro::GetTensorData<int32_t>(recurrent_bias),
                  tflite::micro::GetTensorData<int8_t>(output),
                  tflite::micro::GetTensorData<int8_t>(final_state),
                  static_cast<int16_t*>(scratch));
      return kTfLiteOk;
    default:
      MicroPrintf("GRU doesn't support input type %s",
                  TfLiteTypeGetName(input->type));
      return kTfLiteError;
  }
}

}  // namespace

TFLMRegistration Register_GRU() {
  return tflite::micro::RegisterOp(GruInit, GruPrepare, GruEval);
}

}  // namespace micro
}  // namespace tflite
