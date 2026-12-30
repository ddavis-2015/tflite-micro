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

// LiteRT kernel for the "tflm.gru" custom operation: the fused CustomGRU
// layer of python/tflite_micro/tflm/ops/gru-notebook.py. The computation is
// done by tensorflow/lite/micro/kernels/gru_helper.
//
// The kernel uses the LiteRT opaque kernel interface: a TfLiteOperator whose
// callbacks see only TfLiteOpaqueContext, TfLiteOpaqueNode and
// TfLiteOpaqueTensor, reached through the TfLiteOpaque* functions of
// tflite/c/c_api_opaque.h. It builds against the LiteRT C headers in
// third_party/litert_c_headers only; the functions themselves come from
// LiteRT's libLiteRt.so, which importing ai_edge_litert loads.
//
// Inputs, in the order of CustomGRU._gru_sequence_without_dropout():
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
// return_sequences is taken from the rank of output 0.
//
// Types: either every tensor is float32, or they are int8 with int32 biases. An
// int8 layer must have the quantization that gru_helper.h describes:
//   - one scale and zero point per tensor; there is no per-channel quantization
//   - initial state, output and final state: all the same scale and zero point
//   - kernel and recurrent kernel: zero point 0
//   - input bias: scale input scale * kernel scale, zero point 0
//   - recurrent bias: scale state scale * recurrent kernel scale, zero point 0.
//     Not checked when reset_after is false.

#include <stddef.h>
#include <stdint.h>

#include <cmath>
#include <vector>

#include "flatbuffers/flexbuffers.h"
#include "tflite/builtin_ops.h"
#include "tflite/c/c_api_opaque.h"
#include "tflite/c/common.h"
#include "tflite/mutable_op_resolver.h"

// gru_helper.h includes TFLM's copies of the TFLite C definitions, which are in
// namespace tflite::micro. For the unqualified names here to be LiteRT's own,
// the LiteRT headers must come first and this kernel must not be in namespace
// tflite.
// clang-format off
#include "tensorflow/lite/micro/kernels/gru_helper.h"
// clang-format on

namespace tflm_ops {
namespace lite {
namespace {

namespace micro = ::tflite::micro;

constexpr char kGruOpName[] = "tflm.gru";
constexpr int kGruOpVersion = 1;

constexpr int kInputTensor = 0;
constexpr int kInitialStateTensor = 1;
constexpr int kKernelTensor = 2;
constexpr int kRecurrentKernelTensor = 3;
constexpr int kInputBiasTensor = 4;
constexpr int kRecurrentBiasTensor = 5;
constexpr int kNumInputs = 6;

constexpr int kOutputTensor = 0;
constexpr int kFinalStateTensor = 1;
constexpr int kNumOutputs = 2;

struct OpData {
  micro::GruParams params = {};
  // Only set, in Prepare(), when the layer is int8.
  micro::GruInt8Params int8_params = {};
  // GruSequence() scratch buffers, sized in Prepare(). Only the one for the
  // type of the layer is used.
  std::vector<float> scratch;
  std::vector<int16_t> int8_scratch;
};

// Resizes tensor to the given dimensions. The context takes ownership of the
// TfLiteIntArray.
TfLiteStatus ResizeTensor(TfLiteOpaqueContext* context,
                          TfLiteOpaqueTensor* tensor, int num_dims,
                          const int* dims) {
  TfLiteIntArray* shape = TfLiteIntArrayCreate(num_dims);
  for (int i = 0; i < num_dims; ++i) {
    shape->data[i] = dims[i];
  }
  return TfLiteOpaqueContextResizeTensor(context, tensor, shape);
}

// Sets the layer settings in params from the operation's custom options.
TfLiteStatus ParseOptions(TfLiteOpaqueContext* context, const char* buffer,
                          size_t length, micro::GruParams* params) {
  if (buffer == nullptr || length == 0) {
    TF_LITE_OPAQUE_KERNEL_LOG(context, "tflm.gru has no custom options");
    return kTfLiteError;
  }
  const flexbuffers::Map options =
      flexbuffers::GetRoot(reinterpret_cast<const uint8_t*>(buffer), length)
          .AsMap();
  const flexbuffers::Reference activation_option = options["activation"];
  const flexbuffers::Reference recurrent_activation_option =
      options["recurrent_activation"];
  const flexbuffers::Reference reset_after_option = options["reset_after"];
  if (activation_option.IsNull() || recurrent_activation_option.IsNull() ||
      reset_after_option.IsNull()) {
    TF_LITE_OPAQUE_KERNEL_LOG(
        context,
        "tflm.gru needs the custom options activation, recurrent_activation "
        "and reset_after");
    return kTfLiteError;
  }

  const int activation = activation_option.AsInt32();
  const int recurrent_activation = recurrent_activation_option.AsInt32();
  if (!micro::IsSupportedGruActivation(activation) ||
      !micro::IsSupportedGruActivation(recurrent_activation)) {
    TF_LITE_OPAQUE_KERNEL_LOG(
        context,
        "tflm.gru does not support activation %d, recurrent activation %d",
        activation, recurrent_activation);
    return kTfLiteError;
  }
  params->activation = static_cast<micro::TfLiteFusedActivation>(activation);
  params->recurrent_activation =
      static_cast<micro::TfLiteFusedActivation>(recurrent_activation);
  params->reset_after = reset_after_option.AsBool();
  return kTfLiteOk;
}

// Returns true if tensor has a single scale and zero point. For a tensor with
// per-channel quantization, TfLiteOpaqueTensorGetQuantizationParams() does not
// give the scales.
bool IsPerTensorQuantized(const TfLiteOpaqueTensor* tensor) {
  const TfLiteQuantization quantization =
      TfLiteOpaqueTensorGetQuantization(tensor);
  if (quantization.type == kTfLiteNoQuantization) {
    // The scale is 0, which PrepareGruInt8() rejects.
    return true;
  }
  if (quantization.type != kTfLiteAffineQuantization ||
      quantization.params == nullptr) {
    return false;
  }
  const auto* affine =
      static_cast<const TfLiteAffineQuantization*>(quantization.params);
  return affine->scale != nullptr && affine->scale->size == 1;
}

// Returns true if bias has zero point 0 and the scale of the accumulators it is
// added to: the product of the scales of input and weights. A converter can
// compute the product with a different rounding, so it need not be exact.
bool IsBiasQuantization(const TfLiteQuantizationParams& bias,
                        const TfLiteQuantizationParams& input,
                        const TfLiteQuantizationParams& weights) {
  constexpr double kTolerance = 1e-5;
  const double scale =
      static_cast<double>(input.scale) * static_cast<double>(weights.scale);
  return bias.zero_point == 0 && std::abs(static_cast<double>(bias.scale) -
                                          scale) <= kTolerance * scale;
}

// Checks the quantization of the tensors of an int8 layer, and sets int8_params
// from it. Everything that GruSequence() assumes about the quantization is
// checked here, because a model that does not follow it would otherwise run and
// give wrong results. params must be set already.
TfLiteStatus SetInt8Params(TfLiteOpaqueContext* context,
                           const TfLiteOpaqueTensor* const* inputs,
                           const TfLiteOpaqueTensor* const* outputs,
                           const micro::GruParams& params,
                           micro::GruInt8Params* int8_params) {
  TfLiteQuantizationParams input_params[kNumInputs];
  for (int i = 0; i < kNumInputs; ++i) {
    if (!IsPerTensorQuantized(inputs[i])) {
      TF_LITE_OPAQUE_KERNEL_LOG(
          context,
          "tflm.gru does not support per-channel quantization (input %d)", i);
      return kTfLiteError;
    }
    input_params[i] = TfLiteOpaqueTensorGetQuantizationParams(inputs[i]);
  }
  const TfLiteQuantizationParams& input = input_params[kInputTensor];
  const TfLiteQuantizationParams& state = input_params[kInitialStateTensor];
  const TfLiteQuantizationParams& kernel = input_params[kKernelTensor];
  const TfLiteQuantizationParams& recurrent_kernel =
      input_params[kRecurrentKernelTensor];

  // The hidden state of one time step is copied to the outputs, and is the
  // input of the next time step, without being rescaled.
  for (int i = 0; i < kNumOutputs; ++i) {
    const TfLiteQuantizationParams output =
        TfLiteOpaqueTensorGetQuantizationParams(outputs[i]);
    if (!IsPerTensorQuantized(outputs[i]) || output.scale != state.scale ||
        output.zero_point != state.zero_point) {
      TF_LITE_OPAQUE_KERNEL_LOG(context,
                                "tflm.gru output %d must have the same "
                                "quantization as the initial state",
                                i);
      return kTfLiteError;
    }
  }
  if (kernel.zero_point != 0 || recurrent_kernel.zero_point != 0) {
    TF_LITE_OPAQUE_KERNEL_LOG(context,
                              "tflm.gru kernels must have zero point 0");
    return kTfLiteError;
  }
  // GruSequence() ignores the recurrent bias when reset_after is false.
  if (!IsBiasQuantization(input_params[kInputBiasTensor], input, kernel) ||
      (params.reset_after &&
       !IsBiasQuantization(input_params[kRecurrentBiasTensor], state,
                           recurrent_kernel))) {
    TF_LITE_OPAQUE_KERNEL_LOG(
        context,
        "tflm.gru biases must have zero point 0 and the product of the scales "
        "of their input and kernel as their scale");
    return kTfLiteError;
  }

  micro::GruQuantization quantization;
  quantization.input_scale = input.scale;
  quantization.input_zero_point = input.zero_point;
  quantization.state_scale = state.scale;
  quantization.state_zero_point = state.zero_point;
  quantization.kernel_scale = kernel.scale;
  quantization.recurrent_kernel_scale = recurrent_kernel.scale;
  if (!micro::PrepareGruInt8(params, quantization, int8_params)) {
    TF_LITE_OPAQUE_KERNEL_LOG(
        context,
        "tflm.gru does not support the scales or zero points of its tensors");
    return kTfLiteError;
  }
  return kTfLiteOk;
}

void* Init(TfLiteOpaqueContext* context, const char* buffer, size_t length) {
  OpData* data = new OpData;
  if (ParseOptions(context, buffer, length, &data->params) != kTfLiteOk) {
    // Init() cannot return an error, so Prepare() reports it.
    delete data;
    return nullptr;
  }
  return data;
}

void Free(TfLiteOpaqueContext* /*context*/, void* buffer) {
  delete static_cast<OpData*>(buffer);
}

TfLiteStatus Prepare(TfLiteOpaqueContext* context, TfLiteOpaqueNode* node) {
  TF_LITE_OPAQUE_ENSURE_EQ(context, TfLiteOpaqueNodeNumberOfInputs(node),
                           kNumInputs);
  TF_LITE_OPAQUE_ENSURE_EQ(context, TfLiteOpaqueNodeNumberOfOutputs(node),
                           kNumOutputs);

  const TfLiteOpaqueTensor* inputs[kNumInputs];
  for (int i = 0; i < kNumInputs; ++i) {
    inputs[i] = TfLiteOpaqueNodeGetInput(context, node, i);
    TF_LITE_OPAQUE_ENSURE(context, inputs[i] != nullptr);
  }
  TfLiteOpaqueTensor* outputs[kNumOutputs];
  for (int i = 0; i < kNumOutputs; ++i) {
    outputs[i] = TfLiteOpaqueNodeGetOutput(context, node, i);
    TF_LITE_OPAQUE_ENSURE(context, outputs[i] != nullptr);
  }

  // The type of the input is that of every tensor, except for int32 biases in
  // an int8 layer. A mix, such as float32 with int8 weights, is not supported.
  const TfLiteType type = TfLiteOpaqueTensorType(inputs[kInputTensor]);
  TF_LITE_OPAQUE_ENSURE(context, type == kTfLiteFloat32 || type == kTfLiteInt8);
  const TfLiteType bias_type = type == kTfLiteInt8 ? kTfLiteInt32 : type;
  for (int i = 0; i < kNumInputs; ++i) {
    const bool is_bias = i == kInputBiasTensor || i == kRecurrentBiasTensor;
    TF_LITE_OPAQUE_ENSURE_EQ(context, TfLiteOpaqueTensorType(inputs[i]),
                             is_bias ? bias_type : type);
  }
  for (int i = 0; i < kNumOutputs; ++i) {
    TF_LITE_OPAQUE_ENSURE_EQ(context, TfLiteOpaqueTensorType(outputs[i]), type);
  }

  auto* data = static_cast<OpData*>(TfLiteOpaqueNodeGetUserData(node));
  TF_LITE_OPAQUE_ENSURE(context, data != nullptr);

  // Layer sizes, from the input and the recurrent kernel.
  const TfLiteOpaqueTensor* input = inputs[kInputTensor];
  const TfLiteOpaqueTensor* recurrent_kernel = inputs[kRecurrentKernelTensor];
  TF_LITE_OPAQUE_ENSURE_EQ(context, TfLiteOpaqueTensorNumDims(input), 3);
  TF_LITE_OPAQUE_ENSURE_EQ(context, TfLiteOpaqueTensorNumDims(recurrent_kernel),
                           2);
  const int batch_size = TfLiteOpaqueTensorDim(input, 0);
  const int time_steps = TfLiteOpaqueTensorDim(input, 1);
  const int input_size = TfLiteOpaqueTensorDim(input, 2);
  const int units = TfLiteOpaqueTensorDim(recurrent_kernel, 0);
  TF_LITE_OPAQUE_ENSURE(context, batch_size > 0);
  TF_LITE_OPAQUE_ENSURE(context, input_size > 0);
  TF_LITE_OPAQUE_ENSURE(context, units > 0);

  // Every other input must match those sizes.
  TF_LITE_OPAQUE_ENSURE_EQ(context, TfLiteOpaqueTensorDim(recurrent_kernel, 1),
                           3 * units);
  const TfLiteOpaqueTensor* initial_state = inputs[kInitialStateTensor];
  TF_LITE_OPAQUE_ENSURE_EQ(context, TfLiteOpaqueTensorNumDims(initial_state),
                           2);
  TF_LITE_OPAQUE_ENSURE_EQ(context, TfLiteOpaqueTensorDim(initial_state, 0),
                           batch_size);
  TF_LITE_OPAQUE_ENSURE_EQ(context, TfLiteOpaqueTensorDim(initial_state, 1),
                           units);
  const TfLiteOpaqueTensor* kernel = inputs[kKernelTensor];
  TF_LITE_OPAQUE_ENSURE_EQ(context, TfLiteOpaqueTensorNumDims(kernel), 2);
  TF_LITE_OPAQUE_ENSURE_EQ(context, TfLiteOpaqueTensorDim(kernel, 0),
                           input_size);
  TF_LITE_OPAQUE_ENSURE_EQ(context, TfLiteOpaqueTensorDim(kernel, 1),
                           3 * units);
  for (int i : {kInputBiasTensor, kRecurrentBiasTensor}) {
    TF_LITE_OPAQUE_ENSURE_EQ(context, TfLiteOpaqueTensorNumDims(inputs[i]), 1);
    TF_LITE_OPAQUE_ENSURE_EQ(context, TfLiteOpaqueTensorDim(inputs[i], 0),
                             3 * units);
  }

  // The layer returns the whole sequence when output 0 has a time dimension.
  const int output_num_dims = TfLiteOpaqueTensorNumDims(outputs[kOutputTensor]);
  TF_LITE_OPAQUE_ENSURE(context, output_num_dims == 2 || output_num_dims == 3);
  const bool return_sequences = output_num_dims == 3;

  micro::GruParams& params = data->params;
  params.batch_size = batch_size;
  params.time_steps = time_steps;
  params.input_size = input_size;
  params.units = units;
  params.return_sequences = return_sequences;

  if (type == kTfLiteInt8) {
    TF_LITE_ENSURE_STATUS(
        SetInt8Params(context, inputs, outputs, params, &data->int8_params));
    // The size in bytes can be odd, so round it up.
    data->int8_scratch.resize(
        (micro::GruSequenceInt8ScratchBufferSize(params) + 1) /
        sizeof(int16_t));
  } else {
    data->scratch.resize(micro::GruSequenceScratchBufferSize(params) /
                         sizeof(float));
  }

  // Set the output shapes; the converter can leave the time dimension of
  // output 0 unknown.
  const int sequence_dims[] = {batch_size, time_steps, units};
  const int state_dims[] = {batch_size, units};
  if (return_sequences) {
    TF_LITE_ENSURE_STATUS(
        ResizeTensor(context, outputs[kOutputTensor], 3, sequence_dims));
  } else {
    TF_LITE_ENSURE_STATUS(
        ResizeTensor(context, outputs[kOutputTensor], 2, state_dims));
  }
  TF_LITE_ENSURE_STATUS(
      ResizeTensor(context, outputs[kFinalStateTensor], 2, state_dims));
  return kTfLiteOk;
}

// Returns the data of the node's input at index, which must have the type T.
template <typename T>
const T* GetInputData(TfLiteOpaqueContext* context,
                      const TfLiteOpaqueNode* node, int index) {
  return static_cast<const T*>(
      TfLiteOpaqueTensorData(TfLiteOpaqueNodeGetInput(context, node, index)));
}

// Returns the data of the node's output at index, which must have the type T.
template <typename T>
T* GetOutputData(TfLiteOpaqueContext* context, const TfLiteOpaqueNode* node,
                 int index) {
  return static_cast<T*>(
      TfLiteOpaqueTensorData(TfLiteOpaqueNodeGetOutput(context, node, index)));
}

TfLiteStatus Eval(TfLiteOpaqueContext* context, TfLiteOpaqueNode* node) {
  auto* data = static_cast<OpData*>(TfLiteOpaqueNodeGetUserData(node));

  // Prepare() has checked that the type is one of these two.
  const TfLiteOpaqueTensor* input =
      TfLiteOpaqueNodeGetInput(context, node, kInputTensor);
  if (TfLiteOpaqueTensorType(input) == kTfLiteInt8) {
    micro::GruSequence(
        data->params, data->int8_params,
        GetInputData<int8_t>(context, node, kInputTensor),
        GetInputData<int8_t>(context, node, kInitialStateTensor),
        GetInputData<int8_t>(context, node, kKernelTensor),
        GetInputData<int8_t>(context, node, kRecurrentKernelTensor),
        GetInputData<int32_t>(context, node, kInputBiasTensor),
        GetInputData<int32_t>(context, node, kRecurrentBiasTensor),
        GetOutputData<int8_t>(context, node, kOutputTensor),
        GetOutputData<int8_t>(context, node, kFinalStateTensor),
        data->int8_scratch.data());
  } else {
    micro::GruSequence(
        data->params, GetInputData<float>(context, node, kInputTensor),
        GetInputData<float>(context, node, kInitialStateTensor),
        GetInputData<float>(context, node, kKernelTensor),
        GetInputData<float>(context, node, kRecurrentKernelTensor),
        GetInputData<float>(context, node, kInputBiasTensor),
        GetInputData<float>(context, node, kRecurrentBiasTensor),
        GetOutputData<float>(context, node, kOutputTensor),
        GetOutputData<float>(context, node, kFinalStateTensor),
        data->scratch.data());
  }
  return kTfLiteOk;
}

// Returns the kernel as a TfLiteRegistration whose registration_external is
// the kernel's TfLiteOperator: the runtime then calls the TfLiteOperator's
// opaque callbacks rather than the TfLiteRegistration's own, which are left
// null. The TfLiteOperator is made on the first call and never deleted.
const TfLiteRegistration* Register_GRU() {
  static const TfLiteRegistration registration = [] {
    TfLiteOperator* op =
        TfLiteOperatorCreate(kTfLiteBuiltinCustom, kGruOpName, kGruOpVersion,
                             /*user_data=*/nullptr);
    TfLiteOperatorSetInit(op, Init);
    TfLiteOperatorSetFree(op, Free);
    TfLiteOperatorSetPrepare(op, Prepare);
    TfLiteOperatorSetInvoke(op, Eval);

    TfLiteRegistration r{};
    r.builtin_code = kTfLiteBuiltinCustom;
    r.custom_name = kGruOpName;
    r.version = kGruOpVersion;
    r.registration_external = op;
    return r;
  }();
  return &registration;
}

}  // namespace
}  // namespace lite
}  // namespace tflm_ops

// Plugin entry point: adds the "tflm.gru" kernel to the interpreter's op
// resolver. Python's InterpreterWithCustomOps calls it when its name is
// given in custom_op_registerers, after the plugin library has been loaded
// with RTLD_GLOBAL so the interpreter can look the name up; resolver_ptr is
// the address of the interpreter's tflite::MutableOpResolver.
extern "C" __attribute__((visibility("default"))) void RegisterTflmGru(
    uintptr_t resolver_ptr) {
  // LiteRT does not export AddCustom(): misc_utils.cc defines it.
  reinterpret_cast<tflite::MutableOpResolver*>(resolver_ptr)
      ->AddCustom(tflm_ops::lite::kGruOpName, tflm_ops::lite::Register_GRU(),
                  tflm_ops::lite::kGruOpVersion);
}
