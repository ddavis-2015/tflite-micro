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
// return_sequences is taken from the rank of output 0. Float32 only.

#include <stddef.h>
#include <stdint.h>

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
  // GruSequence() scratch buffer, sized in Prepare().
  std::vector<float> scratch;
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
    TF_LITE_OPAQUE_ENSURE_EQ(context, TfLiteOpaqueTensorType(inputs[i]),
                             kTfLiteFloat32);
  }
  TfLiteOpaqueTensor* outputs[kNumOutputs];
  for (int i = 0; i < kNumOutputs; ++i) {
    outputs[i] = TfLiteOpaqueNodeGetOutput(context, node, i);
    TF_LITE_OPAQUE_ENSURE(context, outputs[i] != nullptr);
    TF_LITE_OPAQUE_ENSURE_EQ(context, TfLiteOpaqueTensorType(outputs[i]),
                             kTfLiteFloat32);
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

  data->scratch.resize(micro::GruSequenceScratchBufferSize(params) /
                       sizeof(float));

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

// Returns the float32 data of the node's input at index.
const float* GetInputData(TfLiteOpaqueContext* context,
                          const TfLiteOpaqueNode* node, int index) {
  return static_cast<const float*>(
      TfLiteOpaqueTensorData(TfLiteOpaqueNodeGetInput(context, node, index)));
}

// Returns the float32 data of the node's output at index.
float* GetOutputData(TfLiteOpaqueContext* context, const TfLiteOpaqueNode* node,
                     int index) {
  return static_cast<float*>(
      TfLiteOpaqueTensorData(TfLiteOpaqueNodeGetOutput(context, node, index)));
}

TfLiteStatus Eval(TfLiteOpaqueContext* context, TfLiteOpaqueNode* node) {
  auto* data = static_cast<OpData*>(TfLiteOpaqueNodeGetUserData(node));

  micro::GruSequence(data->params, GetInputData(context, node, kInputTensor),
                     GetInputData(context, node, kInitialStateTensor),
                     GetInputData(context, node, kKernelTensor),
                     GetInputData(context, node, kRecurrentKernelTensor),
                     GetInputData(context, node, kInputBiasTensor),
                     GetInputData(context, node, kRecurrentBiasTensor),
                     GetOutputData(context, node, kOutputTensor),
                     GetOutputData(context, node, kFinalStateTensor),
                     data->scratch.data());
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
