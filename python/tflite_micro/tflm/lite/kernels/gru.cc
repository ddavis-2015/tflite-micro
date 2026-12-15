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

// TFLite kernel for the "tflm.gru" custom operation: the fused CustomGRU
// layer of python/tflite_micro/tflm/ops/gru-notebook.py. The computation is
// done by tensorflow/lite/micro/kernels/gru_helper.
//
// The kernel uses the classic TfLiteRegistration interface: it reads the
// TfLiteContext, TfLiteNode and TfLiteTensor structs of common.h directly and
// reaches the runtime only through the TfLiteContext function pointers, plus
// TfLiteIntArrayCreate() for the output shapes.
//
// Inputs, in the order of CustomGRU._gru_sequence_without_dropout():
//   0 input:            (batch_size, time_steps, input_size)
//   1 initial state:    (batch_size, units)
//   2 kernel:           (input_size, 3 * units), Keras layout
//   3 recurrent kernel: (units, 3 * units), Keras layout
//   4 input bias:       (3 * units)
//   5 recurrent bias:   (3 * units)
// Outputs:
//   0 output:           (batch_size, time_steps, units) when the layer returns
//                       sequences, else (batch_size, units)
//   1 final state:      (batch_size, units)
//
// The operation has no custom options, so the layer settings that do not
// show in the tensor shapes are fixed at the Keras defaults: reset_after is
// true, the activation is tanh and the recurrent activation is sigmoid.
// return_sequences is taken from the rank of output 0. Float32 only.

#include <stddef.h>
#include <stdint.h>

#include <vector>

#include "tensorflow/lite/builtin_ops.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/kernels/gru_helper.h"

namespace tflite {

// The one member of the TFLite C++ class tflite::MutableOpResolver that
// RegisterTflmGru() (below) calls. The class is declared here, rather than
// taken from tensorflow/lite/mutable_op_resolver.h, so the kernel builds
// against the TFLite C API headers only; AddCustom() itself is the TFLite
// runtime's own, resolved when the plugin is loaded into a process that
// already has TFLite loaded (TensorFlow's libtensorflow_cc.so.2 exports it).
class MutableOpResolver {
 public:
  void AddCustom(const char* name, const TfLiteRegistration* registration,
                 int version);
};

namespace tflm_ops {
namespace lite {
namespace {

constexpr char kGruOpName[] = "tflm.gru";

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

// Returns the tensor at tensor_index in the context's tensor list, or nullptr
// for an omitted optional tensor.
TfLiteTensor* GetTensor(TfLiteContext* context, int tensor_index) {
  if (tensor_index == kTfLiteOptionalTensor) {
    return nullptr;
  }
  if (context->tensors != nullptr) {
    return &context->tensors[tensor_index];
  }
  return context->GetTensor(context, tensor_index);
}

TfLiteTensor* GetInput(TfLiteContext* context, const TfLiteNode* node,
                       int index) {
  return GetTensor(context, node->inputs->data[index]);
}

TfLiteTensor* GetOutput(TfLiteContext* context, const TfLiteNode* node,
                        int index) {
  return GetTensor(context, node->outputs->data[index]);
}

// Resizes tensor to the given dimensions. The context takes ownership of the
// TfLiteIntArray.
TfLiteStatus ResizeTensor(TfLiteContext* context, TfLiteTensor* tensor,
                          int num_dims, const int* dims) {
  TfLiteIntArray* shape = TfLiteIntArrayCreate(num_dims);
  for (int i = 0; i < num_dims; ++i) {
    shape->data[i] = dims[i];
  }
  return context->ResizeTensor(context, tensor, shape);
}

void* Init(TfLiteContext* /*context*/, const char* /*buffer*/,
           size_t /*length*/) {
  return new OpData;
}

void Free(TfLiteContext* /*context*/, void* buffer) {
  delete static_cast<OpData*>(buffer);
}

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_EQ(context, node->inputs->size, kNumInputs);
  TF_LITE_ENSURE_EQ(context, node->outputs->size, kNumOutputs);

  const TfLiteTensor* inputs[kNumInputs];
  for (int i = 0; i < kNumInputs; ++i) {
    inputs[i] = GetInput(context, node, i);
    TF_LITE_ENSURE(context, inputs[i] != nullptr);
    TF_LITE_ENSURE_EQ(context, inputs[i]->type, kTfLiteFloat32);
  }
  TfLiteTensor* outputs[kNumOutputs];
  for (int i = 0; i < kNumOutputs; ++i) {
    outputs[i] = GetOutput(context, node, i);
    TF_LITE_ENSURE(context, outputs[i] != nullptr);
    TF_LITE_ENSURE_EQ(context, outputs[i]->type, kTfLiteFloat32);
  }

  auto* data = static_cast<OpData*>(node->user_data);
  TF_LITE_ENSURE(context, data != nullptr);

  // Layer sizes, from the input and the recurrent kernel.
  const TfLiteIntArray* input_dims = inputs[kInputTensor]->dims;
  const TfLiteIntArray* recurrent_kernel_dims =
      inputs[kRecurrentKernelTensor]->dims;
  TF_LITE_ENSURE_EQ(context, input_dims->size, 3);
  TF_LITE_ENSURE_EQ(context, recurrent_kernel_dims->size, 2);
  const int batch_size = input_dims->data[0];
  const int time_steps = input_dims->data[1];
  const int input_size = input_dims->data[2];
  const int units = recurrent_kernel_dims->data[0];
  TF_LITE_ENSURE(context, batch_size > 0);
  TF_LITE_ENSURE(context, input_size > 0);
  TF_LITE_ENSURE(context, units > 0);

  // Every other input must match those sizes.
  TF_LITE_ENSURE_EQ(context, recurrent_kernel_dims->data[1], 3 * units);
  const TfLiteIntArray* initial_state_dims = inputs[kInitialStateTensor]->dims;
  TF_LITE_ENSURE_EQ(context, initial_state_dims->size, 2);
  TF_LITE_ENSURE_EQ(context, initial_state_dims->data[0], batch_size);
  TF_LITE_ENSURE_EQ(context, initial_state_dims->data[1], units);
  const TfLiteIntArray* kernel_dims = inputs[kKernelTensor]->dims;
  TF_LITE_ENSURE_EQ(context, kernel_dims->size, 2);
  TF_LITE_ENSURE_EQ(context, kernel_dims->data[0], input_size);
  TF_LITE_ENSURE_EQ(context, kernel_dims->data[1], 3 * units);
  for (int i : {kInputBiasTensor, kRecurrentBiasTensor}) {
    TF_LITE_ENSURE_EQ(context, inputs[i]->dims->size, 1);
    TF_LITE_ENSURE_EQ(context, inputs[i]->dims->data[0], 3 * units);
  }

  // The layer returns the whole sequence when output 0 has a time dimension.
  const int output_num_dims = outputs[kOutputTensor]->dims->size;
  TF_LITE_ENSURE(context, output_num_dims == 2 || output_num_dims == 3);
  const bool return_sequences = output_num_dims == 3;

  micro::GruParams& params = data->params;
  params.batch_size = batch_size;
  params.time_steps = time_steps;
  params.input_size = input_size;
  params.units = units;
  params.activation = micro::GruActivation::kTanh;
  params.recurrent_activation = micro::GruActivation::kSigmoid;
  params.reset_after = true;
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

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  auto* data = static_cast<OpData*>(node->user_data);

  const TfLiteTensor* input = GetInput(context, node, kInputTensor);
  const TfLiteTensor* initial_state =
      GetInput(context, node, kInitialStateTensor);
  const TfLiteTensor* kernel = GetInput(context, node, kKernelTensor);
  const TfLiteTensor* recurrent_kernel =
      GetInput(context, node, kRecurrentKernelTensor);
  const TfLiteTensor* input_bias = GetInput(context, node, kInputBiasTensor);
  const TfLiteTensor* recurrent_bias =
      GetInput(context, node, kRecurrentBiasTensor);
  TfLiteTensor* output = GetOutput(context, node, kOutputTensor);
  TfLiteTensor* final_state = GetOutput(context, node, kFinalStateTensor);

  micro::GruSequence(data->params, input->data.f, initial_state->data.f,
                     kernel->data.f, recurrent_kernel->data.f,
                     input_bias->data.f, recurrent_bias->data.f, output->data.f,
                     final_state->data.f, data->scratch.data());
  return kTfLiteOk;
}

TfLiteRegistration* Register_GRU() {
  static TfLiteRegistration registration = [] {
    TfLiteRegistration r{};
    r.init = Init;
    r.free = Free;
    r.prepare = Prepare;
    r.invoke = Eval;
    r.builtin_code = kTfLiteBuiltinCustom;
    r.custom_name = kGruOpName;
    r.version = 1;
    return r;
  }();
  return &registration;
}

}  // namespace
}  // namespace lite
}  // namespace tflm_ops
}  // namespace tflite

// Plugin entry point: adds the "tflm.gru" kernel to the interpreter's op
// resolver. Python's InterpreterWithCustomOps calls it when its name is
// given in custom_op_registerers, after the plugin library has been loaded
// with RTLD_GLOBAL so the interpreter can look the name up; resolver_ptr is
// the address of the interpreter's tflite::MutableOpResolver.
extern "C" void RegisterTflmGru(uintptr_t resolver_ptr) {
  auto* resolver = reinterpret_cast<tflite::MutableOpResolver*>(resolver_ptr);
  resolver->AddCustom(tflite::tflm_ops::lite::kGruOpName,
                      tflite::tflm_ops::lite::Register_GRU(), /*version=*/1);
}
