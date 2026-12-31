# CustomGRU Design

This document describes the design of `CustomGRU`, a Keras Gated Recurrent Unit
(GRU) layer that the TFLite converter can turn into a single operation, and of
the kernels that run that operation in TensorFlow Lite Micro (TFLM) and in
LiteRT. It explains how each part works, why it was designed that way, and how
accurate, how large and how fast the result is.

It is written for engineers who want to use, change or optimize the layer or its
kernels. It assumes that you know what a GRU is and have used Keras and TFLM.

<!--ts-->

*   [Overview](#overview)
    *   [The problem](#the-problem)
    *   [The solution](#the-solution)
    *   [The example model](#the-example-model)
    *   [Summary of the results](#summary-of-the-results)
    *   [Design goals](#design-goals)
*   [Architecture](#architecture)
    *   [From a Keras layer to a running model](#from-a-keras-layer-to-a-running-model)
    *   [Source files](#source-files)
    *   [Notation](#notation)
*   [The GRU computation](#the-gru-computation)
    *   [Equations](#equations)
    *   [The two reset_after modes](#the-two-reset_after-modes)
*   [The CustomGRU Keras layer](#the-customgru-keras-layer)
    *   [Parameters and weights](#parameters-and-weights)
    *   [One function for the whole sequence](#one-function-for-the-whole-sequence)
    *   [How fusing works](#how-fusing-works)
    *   [Details that make the conversion work](#details-that-make-the-conversion-work)
    *   [Dropout](#dropout)
    *   [Returned and carried states](#returned-and-carried-states)
*   [The tflm.gru operation](#the-tflmgru-operation)
    *   [Inputs and output](#inputs-and-output)
    *   [Why there is only one output](#why-there-is-only-one-output)
    *   [Custom options](#custom-options)
    *   [What the kernels check](#what-the-kernels-check)
*   [The shared computation: gru_helper](#the-shared-computation-gru_helper)
    *   [Why it is shared](#why-it-is-shared)
    *   [GruSequence()](#grusequence)
    *   [GruStep()](#grustep)
    *   [Scratch memory](#scratch-memory)
*   [The int8 design](#the-int8-design)
    *   [Tensor formats](#tensor-formats)
    *   [Why the intermediate values are int16](#why-the-intermediate-values-are-int16)
    *   [Number formats inside a time step](#number-formats-inside-a-time-step)
    *   [Multipliers](#multipliers)
    *   [One matrix multiply for each time step](#one-matrix-multiply-for-each-time-step)
    *   [The new hidden state](#the-new-hidden-state)
*   [The kernels](#the-kernels)
    *   [The TFLM kernel](#the-tflm-kernel)
    *   [The LiteRT plugin kernel](#the-litert-plugin-kernel)
*   [Quantizing a model](#quantizing-a-model)
    *   [Why the TFLite converter does not do it](#why-the-tflite-converter-does-not-do-it)
    *   [Method 1: quantize_gru_model()](#method-1-quantize_gru_model)
    *   [Method 2: litert-quantizer](#method-2-litert-quantizer)
    *   [Choosing a method](#choosing-a-method)
*   [Testing](#testing)
*   [Results](#results)
    *   [Training and test setup](#training-and-test-setup)
    *   [Model error](#model-error)
    *   [Float32 error in ULPs](#float32-error-in-ulps)
    *   [Int8 error in ULPs](#int8-error-in-ulps)
    *   [Model size](#model-size)
    *   [Arena size](#arena-size)
    *   [HiFi5 benchmarks](#hifi5-benchmarks)
*   [How to reproduce the results](#how-to-reproduce-the-results)
*   [Limitations and possible improvements](#limitations-and-possible-improvements)
*   [Things TBD](#things-tbd)
    *   [16x8 quantization support](#16x8-quantization-support)
    *   [Optimized Xtensa kernel support](#optimized-xtensa-kernel-support)
    *   [Improved quantization tooling](#improved-quantization-tooling)
    *   [CustomGRUStep class](#customgrustep-class)
*   [Source code](#source-code)
    *   [gru.py](#grupy)
    *   [gru_helper.h](#gru_helperh)
    *   [gru_helper.cc](#gru_helpercc)
    *   [gru.cc (TFLM kernel)](#grucc-tflm-kernel)
    *   [gru.cc (LiteRT plugin kernel)](#grucc-litert-plugin-kernel)
    *   [misc_utils.cc](#misc_utilscc)
    *   [build_test_models.py](#build_test_modelspy)
    *   [gru_litert_quantizer.py](#gru_litert_quantizerpy)
    *   [gru_quant_test.py](#gru_quant_testpy)
    *   [gru-notebook.py](#gru-notebookpy)
    *   [gru_notebook_requirements.in](#gru_notebook_requirementsin)
    *   [model_editor.py](#model_editorpy)

<!--te-->

## Overview

### The problem

TFLite has no built-in GRU operation. When the TFLite converter converts a model
with a [`keras.layers.GRU`](https://keras.io/api/layers/recurrent_layers/gru/) layer,
it describes the layer as a loop: a `WHILE` operation whose condition and body
are separate subgraphs, made of many small operations such as `FULLY_CONNECTED`,
`SPLIT`, `ADD`, `MUL` and `LOGISTIC`. This works, but it is expensive for a
microcontroller in several ways:

*   **Speed.** The interpreter starts every one of those operations again for
    every time step. For [the example model](#the-example-model) in this
    document, which has two GRU layers and ten time steps, that is 518
    operations for each inference. Some of them, such as `STRIDED_SLICE` and
    `LOGICAL_AND`, only move data or manage the loop.
*   **Persistent memory.** Every operation and every tensor in the loop body
    needs its own data in the tensor arena for as long as the interpreter
    exists.
*   **Model size.** The description of the operations and tensors is larger than
    the weights of a small model.
*   **Quantization.** The TFLite converter cannot quantize a model with a
    `WHILE` operation to int8. The `litert-quantizer` package can quantize the
    operations in the loop body, but it leaves the hidden state as float32, so
    the model has to convert values between int8 and float32 at every time step.

### The solution

`CustomGRU` is a Keras layer that computes the same function as
`keras.layers.GRU` and has the same weights. It differs in one way: the part
that loops over the time steps is a single function that is marked as *fusable*.
The converter replaces that whole function with one custom operation called
`tflm.gru`. A kernel written in C++ then runs the whole sequence in one call.

The solution has four parts:

1.  the [`CustomGRU`](#grupy) Keras layer;
2.  a C++ library, `gru_helper` ([header](#gru_helperh) and
    [source](#gru_helpercc)), that does the computation in float32 or int8;
3.  a [TFLM kernel](#grucc-tflm-kernel), for running converted models on a
    microcontroller;
4.  a [LiteRT plugin kernel](#grucc-litert-plugin-kernel), for running, checking
    and calibrating converted models in Python.

### The example model

This document uses one small model as its example. All of the errors, sizes and
speeds in the [Results](#results) are for this model. It has two GRU layers of
16 units each, and is built once from `CustomGRU` layers and once from
`keras.layers.GRU` layers:

```python
import keras
from tflite_micro.python.tflite_micro.tflm.ops.gru import CustomGRU


def build_example_model(gru_layer_class, **layer_params):
  """Builds the example model from the given GRU layer class."""
  # 1 sequence of 10 time steps, with 8 features in each time step.
  inputs = keras.Input(shape=(10, 8), batch_size=1)
  # The first layer returns its hidden state for every time step, because the
  # second layer needs a sequence as its input: (1, 10, 8) -> (1, 10, 16).
  x = gru_layer_class(16, return_sequences=True, **layer_params)(inputs)
  # The second layer returns only its last hidden state, which is the output of
  # the model: (1, 10, 16) -> (1, 16).
  outputs = gru_layer_class(16, **layer_params)(x)
  return keras.Model(inputs, outputs)


# fused=True lets the converter turn each layer into one "tflm.gru" operation.
custom_gru_model = build_example_model(CustomGRU, fused=True)

# The same model with the standard Keras layer, for comparison. The two layers
# store their weights in the same way, so the weights can simply be copied.
keras_gru_model = build_example_model(keras.layers.GRU)
keras_gru_model.set_weights(custom_gru_model.get_weights())
```

Every other setting is the Keras default: the activations are tanh and sigmoid,
`reset_after` is true, and the layers have biases. Each version of the model has
2,880 weights and biases.

This is a short form of the code in [gru-notebook.py](#gru-notebookpy), which
takes the same values from global settings, so that they are easy to change.
[Training and test setup](#training-and-test-setup) describes how the two models
were trained, converted and tested.

**The structure of the float32 models.** The listings below show the subgraphs
and tensors of the trained float32 models, after their conversion with
`from_concrete_functions()`. They are the output of TensorFlow's model analyzer:

```python
tf.lite.experimental.Analyzer.analyze(model_path="/tmp/custom_gru_concrete.tflite")
```

The parts of the output that describe the signature and the sizes are left out.
`T#` is the number of a tensor, and `RO` marks a constant, whose data is stored
in the model.

The `CustomGRU` model has one subgraph with two operations, one for each layer:

```text
Subgraph#0 main(T#0) -> [T#11]
  Op#0 tflm.gru(T#0, T#4, T#3, T#5, T#6, T#7) -> [T#10]
  Op#1 tflm.gru(T#10, T#4, T#1, T#2, T#8, T#9) -> [T#11]

Tensors of Subgraph#0
  T#0(serving_default_inputs:0) shape:[1, 10, 8], type:FLOAT32
  T#1(arith.constant) shape:[16, 48], type:FLOAT32 RO 3072 bytes, buffer: 2, data:[0.192636, -0.0196224, -0.0779623, -0.174089, -0.103735, ...]
  T#2(arith.constant1) shape:[16, 48], type:FLOAT32 RO 3072 bytes, buffer: 3, data:[-0.0498264, 0.0259182, 0.254805, 0.121192, -0.153392, ...]
  T#3(arith.constant2) shape:[8, 48], type:FLOAT32 RO 1536 bytes, buffer: 4, data:[0.219533, 0.0665282, -0.098114, 0.298174, -0.269171, ...]
  T#4(arith.constant3) shape:[1, 16], type:FLOAT32 RO 64 bytes, buffer: 5, data:[0, 0, 0, 0, 0, ...]
  T#5(custom_gru_model/custom_gru_model_gru_0/ReadVariableOp_1) shape:[16, 48], type:FLOAT32 RO 3072 bytes, buffer: 6, data:[0.00963122, -0.097667, -0.0841171, 0.233955, -0.117202, ...]
  T#6(custom_gru_model/custom_gru_model_gru_0/strided_slice_1) shape:[48], type:FLOAT32 RO 192 bytes, buffer: 7, data:[0.0814791, 0.0359037, 0.0254613, 0.0590346, 0.0656154, ...]
  T#7(custom_gru_model/custom_gru_model_gru_0/strided_slice_2) shape:[48], type:FLOAT32 RO 192 bytes, buffer: 8, data:[0.0814791, 0.0359037, 0.0254613, 0.0590346, 0.0656154, ...]
  T#8(custom_gru_model/custom_gru_model_gru_1/strided_slice_1) shape:[48], type:FLOAT32 RO 192 bytes, buffer: 9, data:[0.0657281, 0.0564496, 0.0723251, 0.0682931, 0.0464278, ...]
  T#9(custom_gru_model/custom_gru_model_gru_1/strided_slice_2) shape:[48], type:FLOAT32 RO 192 bytes, buffer: 10, data:[0.0657281, 0.0564496, 0.0723251, 0.0682931, 0.0464278, ...]
  T#10(tfl.custom) shape:[1, 10, 16], type:FLOAT32
  T#11(StatefulPartitionedCall:0) shape:[1, 16], type:FLOAT32
```

The six inputs of each operation are the input sequence, the initial hidden
state, the kernel, the recurrent kernel, the input bias and the recurrent bias,
in this order. [Inputs and output](#inputs-and-output) describes them. Two
details of the listing are not obvious:

*   Both operations use the same tensor, `T#4`, as their initial state. It holds
    only zeros, and the converter stores equal constants once.
*   The input bias and the recurrent bias of a layer, for example `T#6` and
    `T#7`, start with the same values. The two biases of the update and reset
    gates are simply added together, so training changes both in the same way.
    The biases of the candidate, which are the last 16 values and are not shown,
    are different.

The Keras GRU model has five subgraphs with 55 operations. Subgraph 0 is the
model itself, with one `WHILE` operation for each layer. Subgraphs 1 and 3 are
the conditions of the two loops, and subgraphs 2 and 4 are their bodies, which
compute one time step. The listing is long, so it is folded:

<details>
<summary>Subgraphs and tensors of the Keras GRU float32 model</summary>

```text
Subgraph#0 main(T#0) -> [T#21]
  Op#0 RESHAPE(T#0, T#9[10, 1, 8]) -> [T#10]
  Op#1 WHILE(T#7[0], T#7[0], T#8, T#6, T#10, Cond: Subgraph#1, Body: Subgraph#2) -> [T#11, T#12, T#13, T#14, T#15]
  Op#2 WHILE(T#7[0], T#7[0], T#4, T#6, T#13, Cond: Subgraph#3, Body: Subgraph#4) -> [T#16, T#17, T#18, T#19, T#20]
  Op#3 STRIDED_SLICE(T#18, T#3[-1, 0, 0], T#2[0, 1, 16], T#1[1, 1, 1]) -> [T#21]

Tensors of Subgraph#0
  T#0(serving_default_inputs:0) shape:[1, 10, 8], type:FLOAT32
  T#1(arith.constant) shape:[3], type:INT32 RO 12 bytes, buffer: 2, data:[1, 1, 1]
  T#2(arith.constant1) shape:[3], type:INT32 RO 12 bytes, buffer: 3, data:[0, 1, 16]
  T#3(arith.constant2) shape:[3], type:INT32 RO 12 bytes, buffer: 4, data:[-1, 0, 0]
  T#4(arith.constant3) shape:[1, 1, 16], type:FLOAT32 RO 64 bytes, buffer: 5, data:[0, 0, 0, 0, 0, ...]
  T#5(arith.constant4) shape:[], type:INT32 RO 4 bytes, buffer: 6, data:[10]
  T#6(arith.constant5) shape:[1, 16], type:FLOAT32 RO 64 bytes, buffer: 5, data:[0, 0, 0, 0, 0, ...]
  T#7(arith.constant6) shape:[], type:INT32 RO 4 bytes, buffer: 8, data:[0]
  T#8(keras_gru_model/keras_gru_model_gru_0/TensorArrayV2_1) shape:[10, 1, 16], type:FLOAT32 RO 640 bytes, buffer: 9, data:[0, 0, 0, 0, 0, ...]
  T#9(keras_gru_model/keras_gru_model_gru_0/transpose;) shape:[3], type:INT32 RO 12 bytes, buffer: 10, data:[10, 1, 8]
  T#10(keras_gru_model/keras_gru_model_gru_0/transpose;1) shape:[10, 1, 8], type:FLOAT32
  T#11(keras_gru_model/keras_gru_model_gru_0/while) shape:[], type:INT32
  T#12(keras_gru_model/keras_gru_model_gru_0/while1) shape:[], type:INT32
  T#13(keras_gru_model/keras_gru_model_gru_0/while2) shape:[10, 1, 16], type:FLOAT32
  T#14(keras_gru_model/keras_gru_model_gru_0/while3) shape:[1, 16], type:FLOAT32
  T#15(keras_gru_model/keras_gru_model_gru_0/while4) shape:[10, 1, 8], type:FLOAT32
  T#16(keras_gru_model/keras_gru_model_gru_1/while) shape:[], type:INT32
  T#17(keras_gru_model/keras_gru_model_gru_1/while1) shape:[], type:INT32
  T#18(keras_gru_model/keras_gru_model_gru_1/while2) shape:[1, 1, 16], type:FLOAT32
  T#19(keras_gru_model/keras_gru_model_gru_1/while3) shape:[1, 16], type:FLOAT32
  T#20(keras_gru_model/keras_gru_model_gru_1/while4) shape:[10, 1, 16], type:FLOAT32
  T#21(StatefulPartitionedCall:0) shape:[1, 16], type:FLOAT32

Subgraph#1 keras_gru_model/keras_gru_model_gru_0/while_cond(T#1_0, T#1_1, T#1_2, T#1_3, T#1_4) -> [T#1_8]
  Op#0 LESS(T#1_0, T#1_5[10]) -> [T#1_6]
  Op#1 LESS(T#1_1, T#1_5[10]) -> [T#1_7]
  Op#2 LOGICAL_AND(T#1_6, T#1_7) -> [T#1_8]

Tensors of Subgraph#1
  T#1_0(keras_gru_model/keras_gru_model_gru_0/while_cond_arg0) shape:[], type:INT32
  T#1_1(keras_gru_model/keras_gru_model_gru_0/while_cond_arg1) shape:[], type:INT32
  T#1_2(keras_gru_model/keras_gru_model_gru_0/while_cond_arg2) shape:[10, 1, 16], type:FLOAT32
  T#1_3(keras_gru_model/keras_gru_model_gru_0/while_cond_arg3) shape:[1, 16], type:FLOAT32
  T#1_4(keras_gru_model/keras_gru_model_gru_0/while_cond_arg4) shape:[10, 1, 8], type:FLOAT32
  T#1_5(arith.constant7) shape:[], type:INT32 RO 4 bytes, buffer: 6, data:[10]
  T#1_6(keras_gru_model/keras_gru_model_gru_0/while/Less_1) shape:[], type:BOOL
  T#1_7(keras_gru_model/keras_gru_model_gru_0/while/Less) shape:[], type:BOOL
  T#1_8(keras_gru_model/keras_gru_model_gru_0/while/LogicalAnd) shape:[], type:BOOL

Subgraph#2 keras_gru_model/keras_gru_model_gru_0/while_body(T#2_0, T#2_1, T#2_2, T#2_3, T#2_4) -> [T#2_18, T#2_19, T#2_43, T#2_39, T#2_4]
  Op#0 ADD(T#2_0, T#2_11[1]) -> [T#2_18]
  Op#1 ADD(T#2_1, T#2_11[1]) -> [T#2_19]
  Op#2 FULLY_CONNECTED(T#2_3, T#2_10, T#2_8) -> [T#2_20]
  Op#3 STRIDED_SLICE(T#2_20, T#2_13[0, 0], T#2_14[0, 16], T#2_15[1, 1]) -> [T#2_21]
  Op#4 STRIDED_SLICE(T#2_20, T#2_14[0, 16], T#2_16[0, 32], T#2_15[1, 1]) -> [T#2_22]
  Op#5 STRIDED_SLICE(T#2_20, T#2_16[0, 32], T#2_13[0, 0], T#2_15[1, 1]) -> [T#2_23]
  Op#6 GATHER(T#2_4, T#2_1) -> [T#2_24]
  Op#7 FULLY_CONNECTED(T#2_24, T#2_9, T#2_7) -> [T#2_25]
  Op#8 SPLIT(T#2_12[-1], T#2_25) -> [T#2_26, T#2_27, T#2_28]
  Op#9 ADD(T#2_26, T#2_21) -> [T#2_29]
  Op#10 LOGISTIC(T#2_29) -> [T#2_30]
  Op#11 MUL(T#2_30, T#2_3) -> [T#2_31]
  Op#12 SUB(T#2_17, T#2_30) -> [T#2_32]
  Op#13 ADD(T#2_27, T#2_22) -> [T#2_33]
  Op#14 LOGISTIC(T#2_33) -> [T#2_34]
  Op#15 MUL(T#2_34, T#2_23) -> [T#2_35]
  Op#16 ADD(T#2_28, T#2_35) -> [T#2_36]
  Op#17 TANH(T#2_36) -> [T#2_37]
  Op#18 MUL(T#2_32, T#2_37) -> [T#2_38]
  Op#19 ADD(T#2_31, T#2_38) -> [T#2_39]
  Op#20 RESHAPE(T#2_1, T#2_6[1]) -> [T#2_40]
  Op#21 CONCATENATION(T#2_40, T#2_13[0, 0]) -> [T#2_41]
  Op#22 RESHAPE(T#2_39, T#2_5[1, 1, 16]) -> [T#2_42]
  Op#23 DYNAMIC_UPDATE_SLICE(T#2_2, T#2_42, T#2_41) -> [T#2_43]

Tensors of Subgraph#2
  T#2_0(keras_gru_model/keras_gru_model_gru_0/while_body_arg0) shape:[], type:INT32
  T#2_1(keras_gru_model/keras_gru_model_gru_0/while_body_arg1) shape:[], type:INT32
  T#2_2(keras_gru_model/keras_gru_model_gru_0/while_body_arg2) shape:[10, 1, 16], type:FLOAT32
  T#2_3(keras_gru_model/keras_gru_model_gru_0/while_body_arg3) shape:[1, 16], type:FLOAT32
  T#2_4(keras_gru_model/keras_gru_model_gru_0/while_body_arg4) shape:[10, 1, 8], type:FLOAT32
  T#2_5(arith.constant8) shape:[3], type:INT32 RO 12 bytes, buffer: 37, data:[1, 1, 16]
  T#2_6(arith.constant9) shape:[1], type:INT32 RO 4 bytes, buffer: 38, data:[1]
  T#2_7(arith.constant10) shape:[48], type:FLOAT32 RO 192 bytes, buffer: 39, data:[0.0814791, 0.0359037, 0.0254613, 0.0590346, 0.0656154, ...]
  T#2_8(arith.constant11) shape:[48], type:FLOAT32 RO 192 bytes, buffer: 40, data:[0.0814791, 0.0359037, 0.0254613, 0.0590346, 0.0656154, ...]
  T#2_9(arith.constant12) shape:[48, 8], type:FLOAT32 RO 1536 bytes, buffer: 41, data:[0.219533, -0.215511, 0.153912, 0.17535, -0.0406456, ...]
  T#2_10(arith.constant13) shape:[48, 16], type:FLOAT32 RO 3072 bytes, buffer: 42, data:[0.00963122, -0.0331773, -0.0775046, 0.0217532, 0.110299, ...]
  T#2_11(arith.constant14) shape:[], type:INT32 RO 4 bytes, buffer: 38, data:[1]
  T#2_12(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/split_1/split_dim) shape:[], type:INT32 RO 4 bytes, buffer: 44, data:[-1]
  T#2_13(arith.constant15) shape:[2], type:INT32 RO 8 bytes, buffer: 45, data:[0, 0]
  T#2_14(arith.constant16) shape:[2], type:INT32 RO 8 bytes, buffer: 46, data:[0, 16]
  T#2_15(arith.constant17) shape:[2], type:INT32 RO 8 bytes, buffer: 47, data:[1, 1]
  T#2_16(arith.constant18) shape:[2], type:INT32 RO 8 bytes, buffer: 48, data:[0, 32]
  T#2_17(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/sub/x) shape:[], type:FLOAT32 RO 4 bytes, buffer: 49, data:[1]
  T#2_18(keras_gru_model/keras_gru_model_gru_0/while/add_1) shape:[], type:INT32
  T#2_19(keras_gru_model/keras_gru_model_gru_0/while/add) shape:[], type:INT32
  T#2_20(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/MatMul_1;keras_gru_model/keras_gru_model_gru_0/while/gru_cell/add) shape:[1, 48], type:FLOAT32
  T#2_21(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/strided_slice) shape:[1, 16], type:FLOAT32
  T#2_22(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/strided_slice_1) shape:[1, 16], type:FLOAT32
  T#2_23(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/strided_slice_2) shape:[1, 16], type:FLOAT32
  T#2_24(keras_gru_model/keras_gru_model_gru_0/while/TensorArrayV2Read/TensorListGetItem) shape:[1, 8], type:FLOAT32
  T#2_25(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/MatMul;keras_gru_model/keras_gru_model_gru_0/while/gru_cell/BiasAdd) shape:[1, 48], type:FLOAT32
  T#2_26(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/split_1) shape:[1, 16], type:FLOAT32
  T#2_27(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/split_11) shape:[1, 16], type:FLOAT32
  T#2_28(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/split_12) shape:[1, 16], type:FLOAT32
  T#2_29(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/add_1) shape:[1, 16], type:FLOAT32
  T#2_30(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/Sigmoid) shape:[1, 16], type:FLOAT32
  T#2_31(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/mul_1) shape:[1, 16], type:FLOAT32
  T#2_32(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/sub) shape:[1, 16], type:FLOAT32
  T#2_33(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/add_2) shape:[1, 16], type:FLOAT32
  T#2_34(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/Sigmoid_1) shape:[1, 16], type:FLOAT32
  T#2_35(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/mul) shape:[1, 16], type:FLOAT32
  T#2_36(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/add_3) shape:[1, 16], type:FLOAT32
  T#2_37(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/Tanh) shape:[1, 16], type:FLOAT32
  T#2_38(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/mul_2) shape:[1, 16], type:FLOAT32
  T#2_39(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/add_4) shape:[1, 16], type:FLOAT32
  T#2_40(keras_gru_model/keras_gru_model_gru_0/while/TensorArrayV2Write/TensorListSetItem) shape:[1], type:INT32
  T#2_41(keras_gru_model/keras_gru_model_gru_0/while/TensorArrayV2Write/TensorListSetItem1) shape:[3], type:INT32
  T#2_42(keras_gru_model/keras_gru_model_gru_0/while/TensorArrayV2Write/TensorListSetItem2) shape:[1, 1, 16], type:FLOAT32
  T#2_43(keras_gru_model/keras_gru_model_gru_0/while/TensorArrayV2Write/TensorListSetItem3) shape:[10, 1, 16], type:FLOAT32

Subgraph#3 keras_gru_model/keras_gru_model_gru_1/while_cond(T#3_0, T#3_1, T#3_2, T#3_3, T#3_4) -> [T#3_8]
  Op#0 LESS(T#3_0, T#3_5[10]) -> [T#3_6]
  Op#1 LESS(T#3_1, T#3_5[10]) -> [T#3_7]
  Op#2 LOGICAL_AND(T#3_6, T#3_7) -> [T#3_8]

Tensors of Subgraph#3
  T#3_0(keras_gru_model/keras_gru_model_gru_1/while_cond_arg0) shape:[], type:INT32
  T#3_1(keras_gru_model/keras_gru_model_gru_1/while_cond_arg1) shape:[], type:INT32
  T#3_2(keras_gru_model/keras_gru_model_gru_1/while_cond_arg2) shape:[1, 1, 16], type:FLOAT32
  T#3_3(keras_gru_model/keras_gru_model_gru_1/while_cond_arg3) shape:[1, 16], type:FLOAT32
  T#3_4(keras_gru_model/keras_gru_model_gru_1/while_cond_arg4) shape:[10, 1, 16], type:FLOAT32
  T#3_5(arith.constant19) shape:[], type:INT32 RO 4 bytes, buffer: 6, data:[10]
  T#3_6(keras_gru_model/keras_gru_model_gru_1/while/Less_1) shape:[], type:BOOL
  T#3_7(keras_gru_model/keras_gru_model_gru_1/while/Less) shape:[], type:BOOL
  T#3_8(keras_gru_model/keras_gru_model_gru_1/while/LogicalAnd) shape:[], type:BOOL

Subgraph#4 keras_gru_model/keras_gru_model_gru_1/while_body(T#4_0, T#4_1, T#4_2, T#4_3, T#4_4) -> [T#4_17, T#4_18, T#4_39, T#4_38, T#4_4]
  Op#0 ADD(T#4_0, T#4_10[1]) -> [T#4_17]
  Op#1 ADD(T#4_1, T#4_10[1]) -> [T#4_18]
  Op#2 FULLY_CONNECTED(T#4_3, T#4_9, T#4_7) -> [T#4_19]
  Op#3 STRIDED_SLICE(T#4_19, T#4_12[0, 0], T#4_13[0, 16], T#4_14[1, 1]) -> [T#4_20]
  Op#4 STRIDED_SLICE(T#4_19, T#4_13[0, 16], T#4_15[0, 32], T#4_14[1, 1]) -> [T#4_21]
  Op#5 STRIDED_SLICE(T#4_19, T#4_15[0, 32], T#4_12[0, 0], T#4_14[1, 1]) -> [T#4_22]
  Op#6 GATHER(T#4_4, T#4_1) -> [T#4_23]
  Op#7 FULLY_CONNECTED(T#4_23, T#4_8, T#4_6) -> [T#4_24]
  Op#8 SPLIT(T#4_11[-1], T#4_24) -> [T#4_25, T#4_26, T#4_27]
  Op#9 ADD(T#4_25, T#4_20) -> [T#4_28]
  Op#10 LOGISTIC(T#4_28) -> [T#4_29]
  Op#11 MUL(T#4_29, T#4_3) -> [T#4_30]
  Op#12 SUB(T#4_16, T#4_29) -> [T#4_31]
  Op#13 ADD(T#4_26, T#4_21) -> [T#4_32]
  Op#14 LOGISTIC(T#4_32) -> [T#4_33]
  Op#15 MUL(T#4_33, T#4_22) -> [T#4_34]
  Op#16 ADD(T#4_27, T#4_34) -> [T#4_35]
  Op#17 TANH(T#4_35) -> [T#4_36]
  Op#18 MUL(T#4_31, T#4_36) -> [T#4_37]
  Op#19 ADD(T#4_30, T#4_37) -> [T#4_38]
  Op#20 RESHAPE(T#4_38, T#4_5[1, 1, 16]) -> [T#4_39]

Tensors of Subgraph#4
  T#4_0(keras_gru_model/keras_gru_model_gru_1/while_body_arg0) shape:[], type:INT32
  T#4_1(keras_gru_model/keras_gru_model_gru_1/while_body_arg1) shape:[], type:INT32
  T#4_2(keras_gru_model/keras_gru_model_gru_1/while_body_arg2) shape:[1, 1, 16], type:FLOAT32
  T#4_3(keras_gru_model/keras_gru_model_gru_1/while_body_arg3) shape:[1, 16], type:FLOAT32
  T#4_4(keras_gru_model/keras_gru_model_gru_1/while_body_arg4) shape:[10, 1, 16], type:FLOAT32
  T#4_5(arith.constant20) shape:[3], type:INT32 RO 12 bytes, buffer: 37, data:[1, 1, 16]
  T#4_6(arith.constant21) shape:[48], type:FLOAT32 RO 192 bytes, buffer: 91, data:[0.0657281, 0.0564496, 0.0723251, 0.0682931, 0.0464278, ...]
  T#4_7(arith.constant22) shape:[48], type:FLOAT32 RO 192 bytes, buffer: 92, data:[0.0657281, 0.0564496, 0.0723251, 0.0682931, 0.0464278, ...]
  T#4_8(arith.constant23) shape:[48, 16], type:FLOAT32 RO 3072 bytes, buffer: 93, data:[0.192636, 0.175464, -0.275955, -0.0770482, -0.170881, ...]
  T#4_9(arith.constant24) shape:[48, 16], type:FLOAT32 RO 3072 bytes, buffer: 94, data:[-0.0498264, -0.0692175, -0.150228, -0.0953597, -0.111006, ...]
  T#4_10(arith.constant25) shape:[], type:INT32 RO 4 bytes, buffer: 38, data:[1]
  T#4_11(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/split_1/split_dim) shape:[], type:INT32 RO 4 bytes, buffer: 44, data:[-1]
  T#4_12(arith.constant26) shape:[2], type:INT32 RO 8 bytes, buffer: 45, data:[0, 0]
  T#4_13(arith.constant27) shape:[2], type:INT32 RO 8 bytes, buffer: 46, data:[0, 16]
  T#4_14(arith.constant28) shape:[2], type:INT32 RO 8 bytes, buffer: 47, data:[1, 1]
  T#4_15(arith.constant29) shape:[2], type:INT32 RO 8 bytes, buffer: 48, data:[0, 32]
  T#4_16(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/sub/x) shape:[], type:FLOAT32 RO 4 bytes, buffer: 49, data:[1]
  T#4_17(keras_gru_model/keras_gru_model_gru_1/while/add_1) shape:[], type:INT32
  T#4_18(keras_gru_model/keras_gru_model_gru_1/while/add) shape:[], type:INT32
  T#4_19(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/MatMul_1;keras_gru_model/keras_gru_model_gru_1/while/gru_cell/add) shape:[1, 48], type:FLOAT32
  T#4_20(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/strided_slice) shape:[1, 16], type:FLOAT32
  T#4_21(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/strided_slice_1) shape:[1, 16], type:FLOAT32
  T#4_22(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/strided_slice_2) shape:[1, 16], type:FLOAT32
  T#4_23(keras_gru_model/keras_gru_model_gru_1/while/TensorArrayV2Read/TensorListGetItem) shape:[1, 16], type:FLOAT32
  T#4_24(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/MatMul;keras_gru_model/keras_gru_model_gru_1/while/gru_cell/BiasAdd) shape:[1, 48], type:FLOAT32
  T#4_25(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/split_1) shape:[1, 16], type:FLOAT32
  T#4_26(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/split_11) shape:[1, 16], type:FLOAT32
  T#4_27(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/split_12) shape:[1, 16], type:FLOAT32
  T#4_28(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/add_1) shape:[1, 16], type:FLOAT32
  T#4_29(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/Sigmoid) shape:[1, 16], type:FLOAT32
  T#4_30(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/mul_1) shape:[1, 16], type:FLOAT32
  T#4_31(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/sub) shape:[1, 16], type:FLOAT32
  T#4_32(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/add_2) shape:[1, 16], type:FLOAT32
  T#4_33(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/Sigmoid_1) shape:[1, 16], type:FLOAT32
  T#4_34(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/mul) shape:[1, 16], type:FLOAT32
  T#4_35(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/add_3) shape:[1, 16], type:FLOAT32
  T#4_36(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/Tanh) shape:[1, 16], type:FLOAT32
  T#4_37(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/mul_2) shape:[1, 16], type:FLOAT32
  T#4_38(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/add_4) shape:[1, 16], type:FLOAT32
  T#4_39(keras_gru_model/keras_gru_model_gru_1/while/TensorArrayV2Write/TensorListSetItem) shape:[1, 1, 16], type:FLOAT32
```

</details>

<br>

**The structure of the int8 models.** These listings show the same two models
after quantization. The analyzer does not print scales or zero points, and it
prints the data of int8 tensors as text characters instead of numbers, so
`data:[?, ., ., ...]` is not an error.

The `CustomGRU` model below was quantized with `quantize_gru_model()`. It still
has one subgraph with two operations:

```text
Subgraph#0 main(T#0) -> [T#11]
  Op#0 tflm.gru(T#0, T#12, T#3, T#5, T#6[3642, 1605, 1138, 2639, 2933, ...], T#7[4243, 1870, 1326, 3075, 3417, ...]) -> [T#10]
  Op#1 tflm.gru(T#10, T#4, T#1, T#2, T#8[5047, 4334, 5553, 5244, 3565, ...], T#9[6221, 5342, 6845, 6463, 4394, ...]) -> [T#11]

Tensors of Subgraph#0
  T#0(serving_default_inputs:0) shape:[1, 10, 8], type:INT8
  T#1(arith.constant) shape:[16, 48], type:INT8 RO 768 bytes, buffer: 4, data:[?, ., ., ., ., ...]
  T#2(arith.constant1) shape:[16, 48], type:INT8 RO 768 bytes, buffer: 5, data:[., ., @, ., ., ...]
  T#3(arith.constant2) shape:[8, 48], type:INT8 RO 384 bytes, buffer: 6, data:[M, ., ., i, ., ...]
  T#4(arith.constant3) shape:[1, 16], type:INT8 RO 16 bytes, buffer: 7, data:[., ., ., ., ., ...]
  T#5(custom_gru_model/custom_gru_model_gru_0/ReadVariableOp_1) shape:[16, 48], type:INT8 RO 768 bytes, buffer: 8, data:[., ., ., 4, ., ...]
  T#6(custom_gru_model/custom_gru_model_gru_0/strided_slice_1) shape:[48], type:INT32 RO 192 bytes, buffer: 9, data:[3642, 1605, 1138, 2639, 2933, ...]
  T#7(custom_gru_model/custom_gru_model_gru_0/strided_slice_2) shape:[48], type:INT32 RO 192 bytes, buffer: 10, data:[4243, 1870, 1326, 3075, 3417, ...]
  T#8(custom_gru_model/custom_gru_model_gru_1/strided_slice_1) shape:[48], type:INT32 RO 192 bytes, buffer: 11, data:[5047, 4334, 5553, 5244, 3565, ...]
  T#9(custom_gru_model/custom_gru_model_gru_1/strided_slice_2) shape:[48], type:INT32 RO 192 bytes, buffer: 12, data:[6221, 5342, 6845, 6463, 4394, ...]
  T#10(tfl.custom) shape:[1, 10, 16], type:INT8
  T#11(StatefulPartitionedCall:0) shape:[1, 16], type:INT8
  T#12(arith.constant3/0_1) shape:[1, 16], type:INT8 RO 16 bytes, buffer: 13, data:[., ., ., ., ., ...]
```

The differences from the float32 model are:

*   The input, the hidden states and the output are int8, and so are the
    weights. Each weight matrix takes a quarter of the space. The biases are
    int32, so their size is unchanged. No tensor is float32.
*   Each operation now has an initial state of its own, `T#12` and `T#4`. Their
    real values are still all zeros, but each one needs the scale and zero point
    of the hidden state of its own layer.
*   The input bias and the recurrent bias of a layer no longer start with the
    same numbers. Their real values are still the same, but their scales are
    different.

The `CustomGRU` model that was quantized with `litert-quantizer` has the same
operations, and tensors with the same shapes and types. The only differences are
the scale and zero point of the last layer's hidden state, and the scale of the
recurrent bias, which depends on it. [Int8 error in ULPs](#int8-error-in-ulps)
explains the reason.

The Keras GRU model was quantized with `litert-quantizer`. It still has five
subgraphs, but 63 operations instead of 55. The 8 new ones are `QUANTIZE` and
`DEQUANTIZE` operations, and 6 of them are in the loop bodies, so they run in
every time step. They are needed because the hidden states and the sequences
that the loops read and write are still float32.

<details>
<summary>Subgraphs and tensors of the Keras GRU int8 model</summary>

```text
Subgraph#0 main(T#0) -> [T#23]
  Op#0 DEQUANTIZE(T#0) -> [T#22]
  Op#1 RESHAPE(T#22, T#9[10, 1, 8]) -> [T#10]
  Op#2 WHILE(T#7[0], T#7[0], T#8, T#6, T#10, Cond: Subgraph#1, Body: Subgraph#2) -> [T#11, T#12, T#13, T#14, T#15]
  Op#3 WHILE(T#7[0], T#7[0], T#4, T#6, T#13, Cond: Subgraph#3, Body: Subgraph#4) -> [T#16, T#17, T#18, T#19, T#20]
  Op#4 STRIDED_SLICE(T#18, T#3[-1, 0, 0], T#2[0, 1, 16], T#1[1, 1, 1]) -> [T#21]
  Op#5 QUANTIZE(T#21) -> [T#23]

Tensors of Subgraph#0
  T#0(serving_default_inputs:0) shape:[1, 10, 8], type:INT8
  T#1(arith.constant) shape:[3], type:INT32 RO 12 bytes, buffer: 1, data:[1, 1, 1]
  T#2(arith.constant1) shape:[3], type:INT32 RO 12 bytes, buffer: 2, data:[0, 1, 16]
  T#3(arith.constant2) shape:[3], type:INT32 RO 12 bytes, buffer: 3, data:[-1, 0, 0]
  T#4(arith.constant3) shape:[1, 1, 16], type:FLOAT32 RO 64 bytes, buffer: 4, data:[0, 0, 0, 0, 0, ...]
  T#5(arith.constant4) shape:[], type:INT32 RO 4 bytes, buffer: 5, data:[10]
  T#6(arith.constant5) shape:[1, 16], type:FLOAT32 RO 64 bytes, buffer: 4, data:[0, 0, 0, 0, 0, ...]
  T#7(arith.constant6) shape:[], type:INT32 RO 4 bytes, buffer: 6, data:[0]
  T#8(keras_gru_model/keras_gru_model_gru_0/TensorArrayV2_1) shape:[10, 1, 16], type:FLOAT32 RO 640 bytes, buffer: 7, data:[0, 0, 0, 0, 0, ...]
  T#9(keras_gru_model/keras_gru_model_gru_0/transpose;) shape:[3], type:INT32 RO 12 bytes, buffer: 8, data:[10, 1, 8]
  T#10(keras_gru_model/keras_gru_model_gru_0/transpose;1) shape:[10, 1, 8], type:FLOAT32
  T#11(keras_gru_model/keras_gru_model_gru_0/while) shape:[], type:INT32
  T#12(keras_gru_model/keras_gru_model_gru_0/while1) shape:[], type:INT32
  T#13(keras_gru_model/keras_gru_model_gru_0/while2) shape:[10, 1, 16], type:FLOAT32
  T#14(keras_gru_model/keras_gru_model_gru_0/while3) shape:[1, 16], type:FLOAT32
  T#15(keras_gru_model/keras_gru_model_gru_0/while4) shape:[10, 1, 8], type:FLOAT32
  T#16(keras_gru_model/keras_gru_model_gru_1/while) shape:[], type:INT32
  T#17(keras_gru_model/keras_gru_model_gru_1/while1) shape:[], type:INT32
  T#18(keras_gru_model/keras_gru_model_gru_1/while2) shape:[1, 1, 16], type:FLOAT32
  T#19(keras_gru_model/keras_gru_model_gru_1/while3) shape:[1, 16], type:FLOAT32
  T#20(keras_gru_model/keras_gru_model_gru_1/while4) shape:[10, 1, 16], type:FLOAT32
  T#21(StatefulPartitionedCall:0) shape:[1, 16], type:FLOAT32
  T#22(serving_default_inputs:0_dequant) shape:[1, 10, 8], type:FLOAT32
  T#23(StatefulPartitionedCall:0_quantized) shape:[1, 16], type:INT8

Subgraph#1 keras_gru_model/keras_gru_model_gru_0/while_cond(T#1_0, T#1_1, T#1_2, T#1_3, T#1_4) -> [T#1_8]
  Op#0 LESS(T#1_0, T#1_5[10]) -> [T#1_6]
  Op#1 LESS(T#1_1, T#1_5[10]) -> [T#1_7]
  Op#2 LOGICAL_AND(T#1_6, T#1_7) -> [T#1_8]

Tensors of Subgraph#1
  T#1_0(keras_gru_model/keras_gru_model_gru_0/while_cond_arg0) shape:[], type:INT32
  T#1_1(keras_gru_model/keras_gru_model_gru_0/while_cond_arg1) shape:[], type:INT32
  T#1_2(keras_gru_model/keras_gru_model_gru_0/while_cond_arg2) shape:[10, 1, 16], type:FLOAT32
  T#1_3(keras_gru_model/keras_gru_model_gru_0/while_cond_arg3) shape:[1, 16], type:FLOAT32
  T#1_4(keras_gru_model/keras_gru_model_gru_0/while_cond_arg4) shape:[10, 1, 8], type:FLOAT32
  T#1_5(arith.constant7) shape:[], type:INT32 RO 4 bytes, buffer: 5, data:[10]
  T#1_6(keras_gru_model/keras_gru_model_gru_0/while/Less_1) shape:[], type:BOOL
  T#1_7(keras_gru_model/keras_gru_model_gru_0/while/Less) shape:[], type:BOOL
  T#1_8(keras_gru_model/keras_gru_model_gru_0/while/LogicalAnd) shape:[], type:BOOL

Subgraph#2 keras_gru_model/keras_gru_model_gru_0/while_body(T#2_0, T#2_1, T#2_2, T#2_3, T#2_4) -> [T#2_18, T#2_19, T#2_43, T#2_46, T#2_4]
  Op#0 ADD(T#2_0, T#2_11[1]) -> [T#2_18]
  Op#1 ADD(T#2_1, T#2_11[1]) -> [T#2_19]
  Op#2 QUANTIZE(T#2_3) -> [T#2_44]
  Op#3 FULLY_CONNECTED(T#2_44, T#2_10, T#2_8[4243, 1870, 1326, 3075, 3417, ...]) -> [T#2_20]
  Op#4 STRIDED_SLICE(T#2_20, T#2_13[0, 0], T#2_14[0, 16], T#2_15[1, 1]) -> [T#2_21]
  Op#5 STRIDED_SLICE(T#2_20, T#2_14[0, 16], T#2_16[0, 32], T#2_15[1, 1]) -> [T#2_22]
  Op#6 STRIDED_SLICE(T#2_20, T#2_16[0, 32], T#2_13[0, 0], T#2_15[1, 1]) -> [T#2_23]
  Op#7 GATHER(T#2_4, T#2_1) -> [T#2_24]
  Op#8 QUANTIZE(T#2_24) -> [T#2_45]
  Op#9 FULLY_CONNECTED(T#2_45, T#2_9, T#2_7[3642, 1605, 1138, 2639, 2933, ...]) -> [T#2_25]
  Op#10 SPLIT(T#2_12[-1], T#2_25) -> [T#2_26, T#2_27, T#2_28]
  Op#11 ADD(T#2_26, T#2_21) -> [T#2_29]
  Op#12 LOGISTIC(T#2_29) -> [T#2_30]
  Op#13 MUL(T#2_30, T#2_44) -> [T#2_31]
  Op#14 SUB(T#2_17, T#2_30) -> [T#2_32]
  Op#15 ADD(T#2_27, T#2_22) -> [T#2_33]
  Op#16 LOGISTIC(T#2_33) -> [T#2_34]
  Op#17 MUL(T#2_34, T#2_23) -> [T#2_35]
  Op#18 ADD(T#2_28, T#2_35) -> [T#2_36]
  Op#19 TANH(T#2_36) -> [T#2_37]
  Op#20 MUL(T#2_32, T#2_37) -> [T#2_38]
  Op#21 ADD(T#2_31, T#2_38) -> [T#2_39]
  Op#22 DEQUANTIZE(T#2_39) -> [T#2_46]
  Op#23 RESHAPE(T#2_1, T#2_6[1]) -> [T#2_40]
  Op#24 CONCATENATION(T#2_40, T#2_13[0, 0]) -> [T#2_41]
  Op#25 RESHAPE(T#2_46, T#2_5[1, 1, 16]) -> [T#2_42]
  Op#26 DYNAMIC_UPDATE_SLICE(T#2_2, T#2_42, T#2_41) -> [T#2_43]

Tensors of Subgraph#2
  T#2_0(keras_gru_model/keras_gru_model_gru_0/while_body_arg0) shape:[], type:INT32
  T#2_1(keras_gru_model/keras_gru_model_gru_0/while_body_arg1) shape:[], type:INT32
  T#2_2(keras_gru_model/keras_gru_model_gru_0/while_body_arg2) shape:[10, 1, 16], type:FLOAT32
  T#2_3(keras_gru_model/keras_gru_model_gru_0/while_body_arg3) shape:[1, 16], type:FLOAT32
  T#2_4(keras_gru_model/keras_gru_model_gru_0/while_body_arg4) shape:[10, 1, 8], type:FLOAT32
  T#2_5(arith.constant8) shape:[3], type:INT32 RO 12 bytes, buffer: 9, data:[1, 1, 16]
  T#2_6(arith.constant9) shape:[1], type:INT32 RO 4 bytes, buffer: 10, data:[1]
  T#2_7(arith.constant10) shape:[48], type:INT32 RO 192 bytes, buffer: 11, data:[3642, 1605, 1138, 2639, 2933, ...]
  T#2_8(arith.constant11) shape:[48], type:INT32 RO 192 bytes, buffer: 12, data:[4243, 1870, 1326, 3075, 3417, ...]
  T#2_9(arith.constant12) shape:[48, 8], type:INT8 RO 384 bytes, buffer: 13, data:[M, ., 6, =, ., ...]
  T#2_10(arith.constant13) shape:[48, 16], type:INT8 RO 768 bytes, buffer: 14, data:[., ., ., ., ., ...]
  T#2_11(arith.constant14) shape:[], type:INT32 RO 4 bytes, buffer: 10, data:[1]
  T#2_12(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/split_1/split_dim) shape:[], type:INT32 RO 4 bytes, buffer: 15, data:[-1]
  T#2_13(arith.constant15) shape:[2], type:INT32 RO 8 bytes, buffer: 16, data:[0, 0]
  T#2_14(arith.constant16) shape:[2], type:INT32 RO 8 bytes, buffer: 17, data:[0, 16]
  T#2_15(arith.constant17) shape:[2], type:INT32 RO 8 bytes, buffer: 18, data:[1, 1]
  T#2_16(arith.constant18) shape:[2], type:INT32 RO 8 bytes, buffer: 19, data:[0, 32]
  T#2_17(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/sub/x) shape:[], type:INT8 RO 1 bytes, buffer: 20, data:[.]
  T#2_18(keras_gru_model/keras_gru_model_gru_0/while/add_1) shape:[], type:INT32
  T#2_19(keras_gru_model/keras_gru_model_gru_0/while/add) shape:[], type:INT32
  T#2_20(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/MatMul_1;keras_gru_model/keras_gru_model_gru_0/while/gru_cell/add) shape:[1, 48], type:INT8
  T#2_21(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/strided_slice) shape:[1, 16], type:INT8
  T#2_22(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/strided_slice_1) shape:[1, 16], type:INT8
  T#2_23(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/strided_slice_2) shape:[1, 16], type:INT8
  T#2_24(keras_gru_model/keras_gru_model_gru_0/while/TensorArrayV2Read/TensorListGetItem) shape:[1, 8], type:FLOAT32
  T#2_25(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/MatMul;keras_gru_model/keras_gru_model_gru_0/while/gru_cell/BiasAdd) shape:[1, 48], type:INT8
  T#2_26(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/split_1) shape:[1, 16], type:INT8
  T#2_27(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/split_11) shape:[1, 16], type:INT8
  T#2_28(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/split_12) shape:[1, 16], type:INT8
  T#2_29(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/add_1) shape:[1, 16], type:INT8
  T#2_30(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/Sigmoid) shape:[1, 16], type:INT8
  T#2_31(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/mul_1) shape:[1, 16], type:INT8
  T#2_32(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/sub) shape:[1, 16], type:INT8
  T#2_33(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/add_2) shape:[1, 16], type:INT8
  T#2_34(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/Sigmoid_1) shape:[1, 16], type:INT8
  T#2_35(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/mul) shape:[1, 16], type:INT8
  T#2_36(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/add_3) shape:[1, 16], type:INT8
  T#2_37(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/Tanh) shape:[1, 16], type:INT8
  T#2_38(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/mul_2) shape:[1, 16], type:INT8
  T#2_39(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/add_4) shape:[1, 16], type:INT8
  T#2_40(keras_gru_model/keras_gru_model_gru_0/while/TensorArrayV2Write/TensorListSetItem) shape:[1], type:INT32
  T#2_41(keras_gru_model/keras_gru_model_gru_0/while/TensorArrayV2Write/TensorListSetItem1) shape:[3], type:INT32
  T#2_42(keras_gru_model/keras_gru_model_gru_0/while/TensorArrayV2Write/TensorListSetItem2) shape:[1, 1, 16], type:FLOAT32
  T#2_43(keras_gru_model/keras_gru_model_gru_0/while/TensorArrayV2Write/TensorListSetItem3) shape:[10, 1, 16], type:FLOAT32
  T#2_44(keras_gru_model/keras_gru_model_gru_0/while_body_arg3_quantized) shape:[1, 16], type:INT8
  T#2_45(keras_gru_model/keras_gru_model_gru_0/while/TensorArrayV2Read/TensorListGetItem_quantized) shape:[1, 8], type:INT8
  T#2_46(keras_gru_model/keras_gru_model_gru_0/while/gru_cell/add_4_dequant) shape:[1, 16], type:FLOAT32

Subgraph#3 keras_gru_model/keras_gru_model_gru_1/while_cond(T#3_0, T#3_1, T#3_2, T#3_3, T#3_4) -> [T#3_8]
  Op#0 LESS(T#3_0, T#3_5[10]) -> [T#3_6]
  Op#1 LESS(T#3_1, T#3_5[10]) -> [T#3_7]
  Op#2 LOGICAL_AND(T#3_6, T#3_7) -> [T#3_8]

Tensors of Subgraph#3
  T#3_0(keras_gru_model/keras_gru_model_gru_1/while_cond_arg0) shape:[], type:INT32
  T#3_1(keras_gru_model/keras_gru_model_gru_1/while_cond_arg1) shape:[], type:INT32
  T#3_2(keras_gru_model/keras_gru_model_gru_1/while_cond_arg2) shape:[1, 1, 16], type:FLOAT32
  T#3_3(keras_gru_model/keras_gru_model_gru_1/while_cond_arg3) shape:[1, 16], type:FLOAT32
  T#3_4(keras_gru_model/keras_gru_model_gru_1/while_cond_arg4) shape:[10, 1, 16], type:FLOAT32
  T#3_5(arith.constant19) shape:[], type:INT32 RO 4 bytes, buffer: 5, data:[10]
  T#3_6(keras_gru_model/keras_gru_model_gru_1/while/Less_1) shape:[], type:BOOL
  T#3_7(keras_gru_model/keras_gru_model_gru_1/while/Less) shape:[], type:BOOL
  T#3_8(keras_gru_model/keras_gru_model_gru_1/while/LogicalAnd) shape:[], type:BOOL

Subgraph#4 keras_gru_model/keras_gru_model_gru_1/while_body(T#4_0, T#4_1, T#4_2, T#4_3, T#4_4) -> [T#4_17, T#4_18, T#4_39, T#4_42, T#4_4]
  Op#0 ADD(T#4_0, T#4_10[1]) -> [T#4_17]
  Op#1 ADD(T#4_1, T#4_10[1]) -> [T#4_18]
  Op#2 QUANTIZE(T#4_3) -> [T#4_40]
  Op#3 FULLY_CONNECTED(T#4_40, T#4_9, T#4_7[6221, 5342, 6845, 6463, 4394, ...]) -> [T#4_19]
  Op#4 STRIDED_SLICE(T#4_19, T#4_12[0, 0], T#4_13[0, 16], T#4_14[1, 1]) -> [T#4_20]
  Op#5 STRIDED_SLICE(T#4_19, T#4_13[0, 16], T#4_15[0, 32], T#4_14[1, 1]) -> [T#4_21]
  Op#6 STRIDED_SLICE(T#4_19, T#4_15[0, 32], T#4_12[0, 0], T#4_14[1, 1]) -> [T#4_22]
  Op#7 GATHER(T#4_4, T#4_1) -> [T#4_23]
  Op#8 QUANTIZE(T#4_23) -> [T#4_41]
  Op#9 FULLY_CONNECTED(T#4_41, T#4_8, T#4_6[5047, 4334, 5553, 5244, 3565, ...]) -> [T#4_24]
  Op#10 SPLIT(T#4_11[-1], T#4_24) -> [T#4_25, T#4_26, T#4_27]
  Op#11 ADD(T#4_25, T#4_20) -> [T#4_28]
  Op#12 LOGISTIC(T#4_28) -> [T#4_29]
  Op#13 MUL(T#4_29, T#4_40) -> [T#4_30]
  Op#14 SUB(T#4_16, T#4_29) -> [T#4_31]
  Op#15 ADD(T#4_26, T#4_21) -> [T#4_32]
  Op#16 LOGISTIC(T#4_32) -> [T#4_33]
  Op#17 MUL(T#4_33, T#4_22) -> [T#4_34]
  Op#18 ADD(T#4_27, T#4_34) -> [T#4_35]
  Op#19 TANH(T#4_35) -> [T#4_36]
  Op#20 MUL(T#4_31, T#4_36) -> [T#4_37]
  Op#21 ADD(T#4_30, T#4_37) -> [T#4_38]
  Op#22 DEQUANTIZE(T#4_38) -> [T#4_42]
  Op#23 RESHAPE(T#4_42, T#4_5[1, 1, 16]) -> [T#4_39]

Tensors of Subgraph#4
  T#4_0(keras_gru_model/keras_gru_model_gru_1/while_body_arg0) shape:[], type:INT32
  T#4_1(keras_gru_model/keras_gru_model_gru_1/while_body_arg1) shape:[], type:INT32
  T#4_2(keras_gru_model/keras_gru_model_gru_1/while_body_arg2) shape:[1, 1, 16], type:FLOAT32
  T#4_3(keras_gru_model/keras_gru_model_gru_1/while_body_arg3) shape:[1, 16], type:FLOAT32
  T#4_4(keras_gru_model/keras_gru_model_gru_1/while_body_arg4) shape:[10, 1, 16], type:FLOAT32
  T#4_5(arith.constant20) shape:[3], type:INT32 RO 12 bytes, buffer: 9, data:[1, 1, 16]
  T#4_6(arith.constant21) shape:[48], type:INT32 RO 192 bytes, buffer: 21, data:[5047, 4334, 5553, 5244, 3565, ...]
  T#4_7(arith.constant22) shape:[48], type:INT32 RO 192 bytes, buffer: 22, data:[6221, 5342, 6845, 6463, 4394, ...]
  T#4_8(arith.constant23) shape:[48, 16], type:INT8 RO 768 bytes, buffer: 23, data:[?, :, ., ., ., ...]
  T#4_9(arith.constant24) shape:[48, 16], type:INT8 RO 768 bytes, buffer: 24, data:[., ., ., ., ., ...]
  T#4_10(arith.constant25) shape:[], type:INT32 RO 4 bytes, buffer: 10, data:[1]
  T#4_11(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/split_1/split_dim) shape:[], type:INT32 RO 4 bytes, buffer: 15, data:[-1]
  T#4_12(arith.constant26) shape:[2], type:INT32 RO 8 bytes, buffer: 16, data:[0, 0]
  T#4_13(arith.constant27) shape:[2], type:INT32 RO 8 bytes, buffer: 17, data:[0, 16]
  T#4_14(arith.constant28) shape:[2], type:INT32 RO 8 bytes, buffer: 18, data:[1, 1]
  T#4_15(arith.constant29) shape:[2], type:INT32 RO 8 bytes, buffer: 19, data:[0, 32]
  T#4_16(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/sub/x) shape:[], type:INT8 RO 1 bytes, buffer: 20, data:[.]
  T#4_17(keras_gru_model/keras_gru_model_gru_1/while/add_1) shape:[], type:INT32
  T#4_18(keras_gru_model/keras_gru_model_gru_1/while/add) shape:[], type:INT32
  T#4_19(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/MatMul_1;keras_gru_model/keras_gru_model_gru_1/while/gru_cell/add) shape:[1, 48], type:INT8
  T#4_20(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/strided_slice) shape:[1, 16], type:INT8
  T#4_21(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/strided_slice_1) shape:[1, 16], type:INT8
  T#4_22(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/strided_slice_2) shape:[1, 16], type:INT8
  T#4_23(keras_gru_model/keras_gru_model_gru_1/while/TensorArrayV2Read/TensorListGetItem) shape:[1, 16], type:FLOAT32
  T#4_24(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/MatMul;keras_gru_model/keras_gru_model_gru_1/while/gru_cell/BiasAdd) shape:[1, 48], type:INT8
  T#4_25(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/split_1) shape:[1, 16], type:INT8
  T#4_26(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/split_11) shape:[1, 16], type:INT8
  T#4_27(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/split_12) shape:[1, 16], type:INT8
  T#4_28(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/add_1) shape:[1, 16], type:INT8
  T#4_29(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/Sigmoid) shape:[1, 16], type:INT8
  T#4_30(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/mul_1) shape:[1, 16], type:INT8
  T#4_31(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/sub) shape:[1, 16], type:INT8
  T#4_32(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/add_2) shape:[1, 16], type:INT8
  T#4_33(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/Sigmoid_1) shape:[1, 16], type:INT8
  T#4_34(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/mul) shape:[1, 16], type:INT8
  T#4_35(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/add_3) shape:[1, 16], type:INT8
  T#4_36(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/Tanh) shape:[1, 16], type:INT8
  T#4_37(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/mul_2) shape:[1, 16], type:INT8
  T#4_38(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/add_4) shape:[1, 16], type:INT8
  T#4_39(keras_gru_model/keras_gru_model_gru_1/while/TensorArrayV2Write/TensorListSetItem) shape:[1, 1, 16], type:FLOAT32
  T#4_40(keras_gru_model/keras_gru_model_gru_1/while_body_arg3_quantized) shape:[1, 16], type:INT8
  T#4_41(keras_gru_model/keras_gru_model_gru_1/while/TensorArrayV2Read/TensorListGetItem_quantized) shape:[1, 16], type:INT8
  T#4_42(keras_gru_model/keras_gru_model_gru_1/while/gru_cell/add_4_dequant) shape:[1, 16], type:FLOAT32
```

</details>

### Summary of the results

The table compares the `CustomGRU` version of the
[example model](#the-example-model) with the version built from
`keras.layers.GRU`. The [Results](#results) section gives the details and
explains how each number was measured.

| Measurement | Keras GRU float32 | CustomGRU float32 | Keras GRU int8 | CustomGRU int8 |
|---|---:|---:|---:|---:|
| Largest error | 7.45e-08 | 6.71e-08 | 1.24e-02 | 5.18e-03 |
| Model size (bytes) | 30,036 | 13,612 | 23,896 | 6,112 |
| TFLM arena on a PC (bytes) | 13,464 | 10,168 | 14,496 | 4,448 |
| HiFi5 inference, reference kernels (ticks) | 478,522 | 209,350 | 1,199,129 | 306,997 |
| HiFi5 inference, optimized kernels (ticks) | 483,610 | 209,352 | 341,082 | 306,999 |

The `CustomGRU` model is better in every row. The last row deserves a comment:
`tflm.gru` has no optimized version for HiFi5 yet, so the `CustomGRU` columns
show the reference code even there, while the Keras GRU int8 model benefits from
Cadence's optimized library. `CustomGRU` int8 is still slightly faster.

### Design goals

*   **The same results as Keras.** A model should be trainable with `CustomGRU`,
    or trained with `keras.layers.GRU` and copied, and give the same outputs.
*   **One implementation of the arithmetic.** TFLM and LiteRT must give the same
    results, so that a model that has been checked in Python behaves in the same
    way on the device.
*   **Integer-only int8 inference.** Once the kernel is prepared, an int8 layer
    must run without any floating-point arithmetic.
*   **Refuse rather than guess.** A model that the kernels do not support must
    fail with an error message when it is prepared. It must never run and give
    wrong results.
*   **Few dependencies.** Building the LiteRT kernel needs neither TensorFlow
    nor LiteRT, only a small set of headers that are in this repository. Only
    the notebook script depends on TensorFlow.

## Architecture

### From a Keras layer to a running model

```
   CustomGRU(fused=True)                       gru.py
           |
           |  tf.lite.TFLiteConverter
           v
   float32 .tflite model with "tflm.gru" operations
           |
           |  optional: quantize_gru_model()   build_test_models.py
           |        or litert-quantizer        gru_litert_quantizer.py
           v
   int8 .tflite model with "tflm.gru" operations
           |
           +-----------------------------+
           v                             v
   TFLM interpreter              LiteRT interpreter
   kernels/gru.cc                libtflm_ops_plugin.so (gru.cc)
           |                             |
           +--------------+--------------+
                          v
                  gru_helper.cc: GruSequence(), GruStep()
```

The float32 model can be run as it is; the quantization step is optional. Both
kernels are thin. They check the model, collect its sizes and scales, provide
memory, and call `GruSequence()`.

### Source files

The code of the main files is at the end of this document, in the section
"Source code".

| File | Purpose |
|---|---|
| `python/tflite_micro/tflm/ops/gru.py` | The `CustomGRU` layer. Importing it also loads the LiteRT plugin library. |
| `tensorflow/lite/micro/kernels/gru_helper.h`, `tensorflow/lite/micro/kernels/gru_helper.cc` | The float32 and int8 computation that both kernels share. |
| `tensorflow/lite/micro/kernels/gru.cc` | The TFLM kernel. |
| `python/tflite_micro/tflm/lite/kernels/gru.cc` | The LiteRT plugin kernel. |
| `python/tflite_micro/tflm/lite/kernels/misc_utils.cc` | Definitions of the LiteRT functions that the plugin needs but that no LiteRT library exports. |
| `third_party/litert_c_headers` | The LiteRT headers that the plugin is built with. |
| `python/tflite_micro/tflm/ops/gru-notebook.py` | A script that trains, converts, quantizes, runs and compares the example models. |
| `python/tflite_micro/tflm/ops/build_test_models.py` | Builds the int8 test models. It also contains `quantize_gru_model()`. |
| `python/tflite_micro/tflm/ops/gru_litert_quantizer.py` | Teaches the `litert-quantizer` package about `tflm.gru`. |
| `python/tflite_micro/tflm/ops/gru_quant_test.py` | Tests the int8 kernels in both interpreters. |
| `tensorflow/lite/micro/kernels/gru_test.cc`, `tensorflow/lite/micro/kernels/gru_helper_test.cc` | C++ unit tests of the TFLM kernel and of the shared library. |

### Notation

This document uses the following symbols for sizes and values.

| Symbol | Meaning |
|---|---|
| `B` | Batch size |
| `T` | Number of time steps |
| `I` | Number of input features for each time step |
| `U` | Number of units, which is the size of the hidden state |
| `z`, `r` | Update gate and reset gate |
| `hh` | Candidate hidden state |
| `h_tm1`, `h` | Hidden state of the previous time step and of this one |
| `@` | Matrix multiplication |
| Qm.n | A 16-bit integer with `n` fractional bits, so its real value is the integer divided by 2^n |

Two terms are easy to confuse. A *time step* is one element of the sequence. An
*int8 step* is the difference between two neighboring int8 values, which is the
scale of the tensor.

## The GRU computation

### Equations

For each time step, a GRU computes two gates and a candidate, and then blends
the candidate with the previous hidden state:

```
z  = recurrent_activation(x @ K_z + h_tm1 @ RK_z + b_z)
r  = recurrent_activation(x @ K_r + h_tm1 @ RK_r + b_r)
hh = activation(...)                      see the next section
h  = z * h_tm1 + (1 - z) * hh
```

`K` is the kernel, which is multiplied by the input `x`. `RK` is the recurrent
kernel, which is multiplied by the hidden state. The weights for `z`, `r` and
the candidate are next to each other in one matrix, in the gate order
`[z, r, h]`, so the kernel has the shape `(I, 3U)` and the recurrent kernel has
the shape `(U, 3U)`. This is the layout that Keras uses.

By default, `activation` is tanh and `recurrent_activation` is sigmoid.

### The two reset_after modes

Keras supports two variants of the GRU, which differ in where the reset gate is
applied:

```
reset_after = True   (Keras default)
    hh = activation(x @ K_h + b_h + r * (h_tm1 @ RK_h + rb_h))

reset_after = False
    hh = activation(x @ K_h + b_h + (r * h_tm1) @ RK_h)
```

With `reset_after=True`, the gate is applied to the *result* of the recurrent
matrix multiply. The multiply therefore does not depend on `r`, and one multiply
can cover all three gates. This variant has a second bias, `rb`, for the
recurrent part.

With `reset_after=False`, the gate is applied to the hidden state *before* the
multiply. The gates `z` and `r` have to be computed first, so each time step
needs two smaller matrix multiplies. Keras has no recurrent bias in this mode.

The layer and both kernels support both variants.

## The CustomGRU Keras layer

### Parameters and weights

`CustomGRU` accepts every parameter of `keras.layers.GRU` whose default is not
`None`, except `use_cudnn`, `unroll` and `go_backwards`. The supported ones are
`units`, `activation`, `recurrent_activation`, `use_bias`, the three
initializers, `dropout`, `recurrent_dropout`, `return_sequences`,
`return_state`, `stateful` and `reset_after`. Regularizers, constraints and
`seed`, whose defaults are `None`, are not supported.

It adds one parameter, `fused`, which is `False` by default. When it is `True`,
the converter produces a `tflm.gru` operation. `fused` changes nothing about
training or about the results in Keras. It is saved in the layer's
configuration, so a model that is saved and loaded again is still fused.

The weights have the same shapes and order as those of `keras.layers.GRU`:

| Weight | Shape |
|---|---|
| `kernel` | `(I, 3U)` |
| `recurrent_kernel` | `(U, 3U)` |
| `bias` with `reset_after=True` | `(2, 3U)`: the input bias, then the recurrent bias |
| `bias` with `reset_after=False` | `(3U,)` |

This makes it possible to copy weights between the two layers with
`get_weights()` and `set_weights()`. An existing model can therefore be moved to
`CustomGRU` without training it again, and the two layers can be compared value
for value.

### One function for the whole sequence

All of the work that involves the time steps is in one method,
`_gru_sequence()`. It multiplies the input of every time step by the kernel,
loops over the time steps with `tf.while_loop`, and returns the output.

The method receives the weights as arguments instead of reading the layer's
variables. This is what fusing requires: the arguments of the function become
the inputs of the operation, so everything that the kernel needs has to be an
argument.

### How fusing works

When `fused=True`, the layer wraps the method in a `tf.function` with the
`experimental_implements` argument:

```
name: "tflm.gru"
attr {key: "tfl_fusable_op"        value { b: true } }
attr {key: "activation"            value { i: 4 } }
attr {key: "recurrent_activation"  value { i: 6 } }
attr {key: "reset_after"           value { b: true } }
```

The `tfl_fusable_op` attribute tells the TFLite converter that it can replace
the function with a custom operation of that name, instead of converting what is
inside it. The converter stores the other attributes in the operation's custom
options, where the kernels can read them. Only settings that the kernels cannot
find out from the tensors are attributes; sizes, for example, are not.

In Keras itself, the function still runs as ordinary TensorFlow code. The same
code therefore defines what the layer does during training and what the kernels
have to reproduce.

The kernels support four activations: linear, relu, sigmoid and tanh. A fused
layer with any other activation raises a `ValueError` when it is created. The
error comes this early because the alternative would be a model that trains and
converts without a problem and then fails on the device.

### Details that make the conversion work

Some lines in the layer and in the notebook look unnecessary, but the conversion
fails or gives an unusable model without them.

*   **Missing biases become zeros.** Every argument of a fusable function must
    be a tensor, so `None` is not allowed. When `use_bias=False`, or when
    `reset_after=False` and there is no recurrent bias, a fused layer passes
    zeros. The operation then always has the same six inputs, which keeps the
    kernels simple.
*   **`tf.ensure_shape()` on the output.** The output sequence is built in a
    `TensorArray` whose size is only known when the model runs, so its number of
    time steps would be unknown in the converted model. TFLM takes the sizes of
    tensors from the model and cannot change them, so the shape has to be
    complete. `set_shape()` is not enough, because it only changes what Python
    knows about the tensor. `tf.ensure_shape()` adds an operation that the
    converter can see.
*   **A `trackable_obj` for `from_concrete_functions()`.** Without one, the
    converter uses an older path that expands every function, so `tflm.gru` is
    never fused. The Keras model cannot be used for this, because TensorFlow
    does not track the variables of Keras 3. The notebook passes a `tf.Module`
    that holds the variables of the traced function.
    `TFLiteConverter.from_keras_model()` does not need this.
*   **A fixed batch size.** The input of the model must have a fixed batch size,
    for the same reason that the number of time steps must be known.

### Dropout

Input dropout is applied to the inputs before the fused function, so the
function does not know about it. Recurrent dropout applies to the hidden state
at every time step, so its mask has to reach the loop. When a layer is trained
with recurrent dropout, it calls the unwrapped `_gru_sequence()` and passes the
mask to it.

This does not affect the converted model. Dropout is only active in training,
and a converted model is an inference model, so `tflm.gru` never needs a mask.

### Returned and carried states

`return_state` and `stateful` need the hidden state after the last time step.
The layer takes it from the output, because it is always there:

*   With `return_sequences=True`, it is the last time step of the output, so the
    layer adds a slice. If nothing uses the state, the converter removes the
    slice.
*   With `return_sequences=False`, it is the whole output.

A stateful layer stores this state in a variable that is not trainable and uses
it as the initial state of the next batch. All of this is outside the fused
function, so the kernels do not know whether a layer is stateful.

## The tflm.gru operation

### Inputs and output

| Index | Tensor | Shape | Float32 model | Int8 model |
|---|---|---|---|---|
| Input 0 | Input sequence | `(B, T, I)` | float32 | int8 |
| Input 1 | Initial hidden state | `(B, U)` | float32 | int8 |
| Input 2 | Kernel | `(I, 3U)` | float32 | int8 |
| Input 3 | Recurrent kernel | `(U, 3U)` | float32 | int8 |
| Input 4 | Input bias | `(3U)` | float32 | int32 |
| Input 5 | Recurrent bias | `(3U)` | float32 | int32 |
| Output 0 | Output with `return_sequences=True` | `(B, T, U)` | float32 | int8 |
| Output 0 | Output with `return_sequences=False` | `(B, U)` | float32 | int8 |

There is no attribute for `return_sequences`, because the kernels can tell from
the number of dimensions of the output. Storing it a second time would only make
it possible for the two to disagree. When `reset_after` is false, the recurrent
bias is present but ignored.

### Why there is only one output

An earlier version of the operation had a second output for the final hidden
state. It was removed for three reasons:

*   It was redundant, because the final state is always part of the first
    output.
*   In most models nothing used it. `litert-quantizer` cannot quantize a tensor
    that is never used, so it left the tensor as float32, and the int8 kernels
    then refused the model.
*   The kernels are simpler without it.

A model that was converted with the earlier version has two outputs. The kernels
refuse it, and it has to be converted again.

### Custom options

The custom options are a FlexBuffer map with three entries.

| Key | Type | Values |
|---|---|---|
| `activation` | int | 0 linear, 1 relu, 4 tanh, 6 sigmoid |
| `recurrent_activation` | int | The same values |
| `reset_after` | bool | |

The numbers are those of the `TfLiteFusedActivation` enumeration in
`tensorflow/lite/micro/builtin_op_data.h`. TFLite already defines these values,
so the design did not need an enumeration of its own.

The two kernels read the map differently. The LiteRT kernel looks up each entry
by its name. The TFLM kernel uses TFLM's small `FlexbufferWrapper`, which reads
entries by position, and a FlexBuffer map stores its entries in the alphabetical
order of their names. **If you add or rename an attribute, you must update the
positions in the TFLM kernel.** To catch a mismatch, the kernel refuses a map
that does not have exactly three entries.

### What the kernels check

Both kernels check the model once, when it is prepared, and refuse it with a
message if a check fails.

| Check | Reason |
|---|---|
| Six inputs and one output | Detects models from the earlier two-output version. |
| Every tensor is float32, or int8 with int32 biases | A mixture, such as float32 with int8 weights, is not implemented. |
| Every shape matches `B`, `T`, `I` and `U` | A wrong shape would make the kernel read or write outside a tensor. |
| Supported activations | See [How fusing works](#how-fusing-works). |
| Int8: one scale for each tensor | The arithmetic does not use per-channel scales. |
| Int8: the initial state and the output have the same scale and zero point | The hidden state is copied between them without being rescaled. |
| Int8: the zero points of the kernels and biases are 0 | The arithmetic ignores them. |
| Int8: the scale of each bias is the product of the two scales that it belongs to, within a tolerance of 1e-5 | The bias is added directly to the sum of the products. The tolerance allows for tools that round the product differently. |
| Int8: the scales fit the fixed-point formats | See [Multipliers](#multipliers). |

The checks matter most for int8. A model that breaks one of those rules would
otherwise run normally and give wrong numbers, which is much harder to notice
than an error message.

The two kernels differ in one check. TFLM requires the model to contain the
complete shape of the output, because it cannot resize tensors. LiteRT can
resize them, so the plugin kernel sets the shape itself.

## The shared computation: gru_helper

### Why it is shared

Both kernels call the same C++ functions, so their results are identical, not
only similar. In the tests of the int8 models, the outputs of TFLM and LiteRT
have to be exactly equal. If they ever differ, the fault must be in how one of
the kernels passes its tensors, sizes or settings, and not in the arithmetic.

`gru_helper` is a separate Bazel library, so the plugin can link it without
linking all of the TFLM kernels. It calls TFLM's reference implementations of
fully connected, transpose, tanh and logistic instead of having its own loops.
That code is already tested, and the int8 functions are those that the int8 LSTM
kernel uses.

### GruSequence()

`GruSequence()` is the C++ version of the layer's `_gru_sequence()`. It does the
following:

1.  **It transposes both weight matrices.** The fully connected function needs
    its weights as `(output size, input size)`, while Keras stores them the
    other way around. The transposed copies are in scratch memory and are made
    again for every inference. The advantage is that other operations can use
    that memory between inferences. The disadvantage is the time for the
    transpose; see
    [Limitations and possible improvements](#limitations-and-possible-improvements).
2.  **It changes the order of the input to time-major** if there is more than
    one batch. The values of one time step are then next to each other, as the
    matrix multiply needs them. With one batch, the two orders are the same, so
    the input is used without a copy.
3.  **It multiplies the input of every time step by the kernel** and adds the
    input bias. This result is called the *input projection*. It does not depend
    on the hidden state, so it can be computed for all time steps at once, which
    takes one or two large matrix multiplies instead of one for each time step.
    The cost is the memory for `T * B * 3U` values.
4.  **It copies the initial state** to the place where the hidden state is kept.
5.  **It loops over the time steps.** For each one it calls `GruStep()`, which
    updates the hidden state in place, and copies the new state to the output if
    the layer returns sequences.

When the layer returns only the last state, the output itself is used to hold
the hidden state, so there is no extra buffer and no copy at the end. When it
returns sequences, the hidden state is kept in scratch memory instead, because
in the output the values of one time step are not next to each other if there is
more than one batch.

The float32 and int8 versions share all of the steps that only move data,
through a template function called `RunSequence()`. Each version supplies its
own code for the input projection and for one time step. This keeps the two
versions from drifting apart.

### GruStep()

`GruStep()` computes one time step for all batches. The activations are computed
in place, in the buffer that holds the result of the matrix multiply, so the
function needs very little memory of its own. The buffers of the previous and
the new hidden state can be the same, because each new value is written only
after every use of the old one.

### Scratch memory

Both kernels ask the helper how much scratch memory it needs. TFLM takes it from
the arena, where other operations can use the same memory at other times. The
LiteRT kernel uses a `std::vector`.

The float32 layout, in values of 4 bytes, is:

| Part | Number of values | Present when |
|---|---|---|
| Transposed kernel | `3U * I` | Always |
| Transposed recurrent kernel | `3U * U` | Always |
| Time-major input | `T * B * I` | `B > 1` |
| Input projection | `T * B * 3U` | Always |
| Hidden state | `B * U` | `return_sequences` is true |
| `GruStep()` | `B * 3U`, or `B * 4U` if `reset_after` is false | Always |

The int8 layout is:

| Part | Type | Number of values | Present when |
|---|---|---|---|
| Recurrent multipliers | int32 | `3U` | `reset_after` is true |
| Recurrent shifts | int | `3U` | `reset_after` is true |
| Input projection of the gates | int16 | `T * B * 2U` | Always |
| Input projection of the candidate | int16 | `T * B * U` | Always |
| `GruStep()` | int16 | `B * 3U`, or `B * 4U` if `reset_after` is false | Always |
| Transposed kernel | int8 | `3U * I` | Always |
| Transposed recurrent kernel | int8 | `3U * U` | Always |
| Time-major input | int8 | `T * B * I` | `B > 1` |
| Hidden state | int8 | `B * U` | `return_sequences` is true |

The int8 parts are in the order of the size of their type, with the largest
first. Every part is then correctly aligned whatever the sizes of the others,
and no padding is needed.

For the two layers of the [example model](#the-example-model) (`B` = 1,
`T` = 10, `U` = 16), this gives:

| Layer | `I` | Returns sequences | Float32 scratch (bytes) | Int8 scratch (bytes) |
|---|---:|---|---:|---:|
| First | 8 | Yes | 6,784 | 2,608 |
| Second | 16 | No | 8,256 | 2,976 |

## The int8 design

### Tensor formats

| Tensor | Type | Scale | Zero point |
|---|---|---|---|
| Input | int8 | `S_x`, covers the range of the input | Any |
| Initial state and output | int8 | `S_h`, covers the range of the hidden state | Any, the same for both |
| Kernel | int8 | `S_k`, from the largest weight | 0 |
| Recurrent kernel | int8 | `S_rk`, from the largest weight | 0 |
| Input bias | int32 | `S_x * S_k` | 0 |
| Recurrent bias | int32 | `S_h * S_rk` | 0 |

The **hidden state has a single scale** for all time steps, because the state
that one time step produces is the input of the next.

The **weights have a zero point of 0**, as the TFLite quantization specification
requires. A different zero point would also add a term to every multiply that
depends on the input.

There is **one scale for each weight matrix**, although each matrix holds the
weights of three gates. If the weights of one gate are much larger than the
others, the smaller ones use only a few of the 255 available values and lose
precision. A separate scale for each gate would avoid this, and the arithmetic
could support it with small changes. It has not been done because no model has
shown a need for it, and the model file would have to store those scales as
per-channel scales.

### Why the intermediate values are int16

Each time step starts with int8 values, uses int16 values inside, and ends with
int8 values:

```
int8 input and state
    -> matrix multiplies           -> int16 input part and recurrent part
    -> add the two together        -> int16 inputs of the activations
    -> tanh and sigmoid            -> int16 gates and candidate
    -> blend with the old state    -> int8 state
```

The reason is the error that rounding causes. Rounding a value to int8 adds an
error of up to half an int8 step. If every intermediate result were rounded to
int8, as happens when a GRU is built from separate int8 operations, those errors
would add up. In a GRU this is worse than in other layers, because the hidden
state carries the errors of each time step into all of the later ones. This
design rounds to int8 only once for each time step, at the very end, where it
cannot be avoided.

The [results](#int8-error-in-ulps) show the effect: the mean error of the
`CustomGRU` int8 models is about half that of the Keras GRU int8 model, which
rounds many times in each time step.

### Number formats inside a time step

The input of each activation is the sum of two values, which this document calls
the *input part* and the *recurrent part*:

*   The **input part** comes from the input of the time step. It is the result
    of `x @ K` plus the input bias.
*   The **recurrent part** comes from the previous hidden state. It is the
    result of `h_tm1 @ RK` plus the recurrent bias. For the candidate, it also
    includes the reset gate.

The two are computed separately, as int16 values, and then added. The table
shows the format of each value:

| Value | Format | Reason |
|---|---|---|
| Input of the gates' activation | Q3.12, range [-8, 8) | The format that TFLM's int16 tanh and logistic functions take. |
| Input of the candidate's activation, for tanh and sigmoid | Q3.12 | The same. |
| Input of the candidate's activation, for relu and linear | Depends on the scale of the hidden state | See below. |
| The input part and the recurrent part | One fractional bit fewer, so twice the range | See below. |
| Results of tanh and sigmoid | Q0.15, range [-1, 1) | The format that the same functions return. |
| Results of relu and linear | The format of their input | These functions do not change the format. |

Values that do not fit in the range are limited to its ends. For tanh and
sigmoid this costs almost nothing, because outside [-8, 8) both functions are
within 0.0004 of their limits.

**Why the input part and the recurrent part have twice the range.** The two can
be large and have opposite signs. For example, 4 + (-20) = -16 closes a sigmoid
gate completely. If each of them were first limited to [-8, 8), the sum would be
4 + (-8) = -4, and the gate would stay open by 0.018. That is enough to move the
new state by several int8 steps. The number of bits was chosen by measuring
layers with random weights:

| Fewer fractional bits (`kPartShift`) | Result |
|---:|---|
| 0 | Errors of up to 154 int8 steps in layers with large weights. |
| 1 (used) | No such errors above 1 int8 step. |
| 2 or 3 | Larger errors again, because the input part and the recurrent part are rounded more coarsely. |

**Why relu and linear have a format of their own.** The results of tanh and
sigmoid are never outside [-1, 1], but the results of relu and linear can have
any size. A fixed format would be too small for some layers and too coarse for
others. The hidden state is a blend of the previous state and the candidate, so
its scale shows roughly how large the candidate is. The format is therefore
chosen to cover at least 8 times the largest hidden state
(`kCandidateHeadroom`), rounded up to a power of 2. The extra room is needed
because the candidate can be larger than any state, for example when `1 - z` is
small.

### Multipliers

`PrepareGruInt8()` turns the scales into five fixed-point multipliers. It is
called once, when the model is prepared, and does all of the floating-point
work, so inference uses only integers. In the table, `C` is the number of
fractional bits of the candidate's activation input, `G` that of the gates, and
`A` that of the candidate after its activation. With the default activations,
`C` = 12, `G` = 15 and `A` = 15.

| Multiplier | Real value | Converts |
|---|---|---|
| `gate_input` | `S_x * S_k * 2^11` | `x @ K` to the input part of the gates |
| `candidate_input` | `S_x * S_k * 2^(C-1)` | `x @ K` to the input part of the candidate |
| `gate_recurrent` | `S_h * S_rk * 2^11` | `h_tm1 @ RK` to the recurrent part of the gates |
| `candidate_recurrent` with `reset_after=True` | `S_h * S_rk * 2^(C-1)` | `h_tm1 @ RK` to the recurrent part of the candidate |
| `candidate_recurrent` with `reset_after=False` | `S_h * S_rk * 2^(C-1-(G-8))` | `(r * h_tm1) @ RK` to the recurrent part of the candidate |
| `candidate_to_state` | `2^(7-A) / S_h` | The candidate to int8 steps with 7 more fractional bits |

`PrepareGruInt8()` returns `false`, and the kernels refuse the model, if a scale
is not a positive finite number, if a zero point is not an int8 value, or if a
multiplier is 128 or more. A multiplier that large could overflow the
fixed-point functions. It would also mean that the scales do not suit the
formats, so the results would be meaningless.

### One matrix multiply for each time step

With `reset_after=True`, one matrix multiply can compute the recurrent part of
all three gates. In int8 there is a complication: the candidate can need a
different format from the gates, and therefore a different multiplier. A first
version of the code used two matrix multiplies for this reason.

The current version uses one call of `FullyConnectedPerChannel()`, which takes a
separate multiplier for each row of the weights. That function exists for
weights with per-channel scales, but it combines the scale of the weights and
the scale of the result in one multiplier, so it can equally be used for results
in different formats. The first `2U` rows get `gate_recurrent`, and the last `U`
rows get `candidate_recurrent`.

`GruSequence()` writes these multipliers to scratch memory once for each
inference. They need `24 * U` bytes, which is 384 bytes for the
[example model](#the-example-model). They are in scratch memory because their
number depends on the layer, while the structure that the kernel keeps between
inferences has a fixed size. The results are identical to those of the version
with two multiplies.

With `reset_after=False`, two multiplies are always needed, as explained in
[The two reset_after modes](#the-two-reset_after-modes). In this mode, the
product of the reset gate and the hidden state is kept as int16. Rounding it to
int8 would add an error for every unit, and the matrix multiply that follows
would multiply those errors by the weights and add them up.

### The new hidden state

The last calculation of a time step is `h = z * h_tm1 + (1 - z) * hh`. The
previous state and the candidate have different scales, so both are first
converted to int8 steps with 7 additional fractional bits (`kStateExtraBits`).
With 7 bits, the previous state still fits in 16 bits, and the error from
rounding the candidate to 1/128 of an int8 step is negligible.

The two products are added before the extra bits are removed, so the new state
is rounded only once. The rounding is to the nearest value. Simply shifting the
bits out would always round down, and the hidden state would then drift downward
a little more with every time step.

The final value is limited to the int8 range. This happens when the model sees
values outside the range that it was calibrated with.

## The kernels

### The TFLM kernel

The TFLM kernel has the usual three functions:

*   `GruInit()` allocates the kernel's data and reads the custom options.
    `GruInit()` cannot return an error, so if the options are not valid it
    returns a null pointer and `GruPrepare()` reports the failure.
*   `GruPrepare()` checks the tensors, computes the int8 multipliers if they are
    needed, and requests the scratch buffer.
*   `GruEval()` gets the data of the tensors and calls `GruSequence()`.

A program registers the kernel with `AddGru()` of `MicroMutableOpResolver`. It
is already registered in the TFLM Python interpreter, in the benchmark tool and
in the resolver that the tests use.

This is a reference kernel. There is no optimized version for any processor yet.

### The LiteRT plugin kernel

The plugin makes it possible to run `tflm.gru` models with LiteRT's Python
interpreter. It is needed to check a converted model on a PC, and to calibrate a
model for quantization. It is a shared library, `libtflm_ops_plugin.so`, which
is loaded when `gru.py` is imported. To use it:

```python
from ai_edge_litert.interpreter import InterpreterWithCustomOps
from tflite_micro.python.tflite_micro.tflm.ops.gru import TFLM_OPS_REGISTERER

interpreter = InterpreterWithCustomOps(
  model_path="model.tflite", custom_op_registerers=[TFLM_OPS_REGISTERER]
)
```

**The opaque interface.** The kernel uses LiteRT's opaque C interface
(`TfLiteOperator`, `TfLiteOpaqueContext`, `TfLiteOpaqueNode` and
`TfLiteOpaqueTensor`). It never sees the contents of LiteRT's structures, only
functions that read them, so it does not depend on how they are laid out in
memory. It also needs very few headers. They are in
`third_party/litert_c_headers`, so building the plugin requires neither LiteRT
nor TensorFlow. The functions themselves are found in LiteRT's own library when
the plugin is loaded.

**The version check.** One part is not opaque. To register the kernel, LiteRT's
Python interpreter gives the plugin a C++ object, a `MutableOpResolver`. No
LiteRT library exports the function `AddCustom()` that adds a kernel to it, so
[misc_utils.cc](#misc_utilscc) defines that function. It changes an object that
belongs to LiteRT, so the headers must be from exactly the LiteRT version that
is running. With a different version it could corrupt memory. For this reason,
`gru.py` checks that the installed `ai-edge-litert` package is version 2.5.0
before it loads the plugin, and raises an error if it is not.

To move to a newer LiteRT version, update the headers with `sync.sh`, compare
`misc_utils.cc` with LiteRT's own code, and change the version in `gru.py` and
in `gru_notebook_requirements.in`.

## Quantizing a model

### Why the TFLite converter does not do it

To choose int8 scales, a tool first runs the float32 model on sample data and
records the range of every tensor. This is called calibration. The TFLite
converter does it with its own interpreter, which has no `tflm.gru` kernel, so
it stops with an "unresolved custom ops" error. Models with `keras.layers.GRU`
do not work either, because of their `WHILE` operations.

Models are therefore converted to float32 first and quantized afterwards. There
are two methods, and both produce a model that is int8 throughout.

### Method 1: quantize_gru_model()

`quantize_gru_model()` in [build_test_models.py](#build_test_modelspy) rewrites
the tensors of each `tflm.gru` operation with TFLM's
[model editor](#model_editorpy). The caller supplies the range of the input and
of each layer's hidden state.

A companion function, `gru_layer_states()`, computes the hidden states. It
copies the weights of each layer to a `keras.layers.GRU` that returns every
hidden state, and runs it on the sample data. The scale of the hidden state
therefore covers *all* time steps, even for a layer that returns only the last.

This method only supports models that consist of a chain of `tflm.gru`
operations with constant weights, biases and initial states.

### Method 2: litert-quantizer

[`gru_litert_quantizer.py`](#gru_litert_quantizerpy) extends the
`litert-quantizer` package, which does not know `tflm.gru`. It adds two things:

*   **A kernel for the calibration.** The package creates its own interpreters
    and offers no way to give them a custom kernel. The context manager
    `interpreter_with_tflm_gru()` temporarily replaces the interpreter class
    that the package uses with one that includes the plugin, and restores the
    original afterwards.
*   **The int8 format of the operation.** `_materialize_tflm_gru()` tells the
    package which scale each of the seven tensors gets. The most important rule
    is that the initial state gets the scale of the output. Its own values are
    all zeros in these models, so they say nothing about the range.

The recipe for such a model must set `skip_checks` in its rule for `CUSTOM_OP`.
This is an ordinary recipe setting, which the package intends for advanced
users. It is needed because the package otherwise refuses int8 activations for
custom operations.

The scales themselves come from the package's own functions, the same ones that
it uses for its built-in operations.

**The non-public interfaces.** The documentation of `litert-quantizer` describes
recipes and two classes, `Quantizer` and `CalibrationInterpreter`. They are
enough for a model of built-in operations, but none of them lets a user add a
custom operation. The extension therefore also uses parts of the package that
its documentation does not mention. Their names do not mark them as private, but
nothing promises that they will stay the same. There are four.

*   **The class that the package creates its interpreters from.** Every
    interpreter of the package is created by one function,
    `create_tfl_interpreter()` in `tfl_interpreter_utils`. It calls
    `Interpreter(...)` from the `ai_edge_litert.interpreter` module, and neither
    it nor the two public classes have an argument for a custom kernel. Without
    the kernel, the calibration fails, because it has to run the model. The
    quantization fails too, because it creates an interpreter to list the
    model's tensors.

    `interpreter_with_tflm_gru()` replaces the name `Interpreter` in that module
    with `InterpreterWithCustomOps`, which is LiteRT's own public class for this
    purpose. `Interpreter` is public as well. What is not public is the fact
    that the package looks it up there each time. Replacing the class, and not
    `create_tfl_interpreter()`, leaves all the settings that the package chooses
    for its interpreters unchanged.

*   **The list of custom operations that may be quantized.** The package skips
    every custom operation whose name is not in
    `default_policy.QUANTIZABLE_CUSTOM_OPS`. In version 0.13.0, the list has one
    entry, `"moe"`. There is no function for adding a name, and no setting in a
    recipe has the same effect, so the extension appends `"tflm.gru"` to the
    list itself. Without this, `tflm.gru` would stay float32, and no error would
    be reported.

*   **The registration of an operation's functions.**
    `algorithm_manager.register_quantized_op()` tells the package which
    functions calibrate and quantize a kind of operation. It is clearly meant
    for adding operations, and is probably the least likely of the four to
    change, but the documentation does not mention it. The package calls the
    registered function with four fixed arguments and expects a list of its own
    `TensorTransformationParams` objects, so the extension depends on those too.

    All custom operations count as one kind, `CUSTOM_OP`. Registering
    `_materialize_tflm_gru()` therefore replaces the package's function for
    `moe`. A program that imports the extension cannot quantize `moe` operations
    with the same algorithm.

*   **The functions that compute the int8 formats.** The extension calls the
    functions in the table below, which the package uses for its built-in
    operations.

| Function | Module | What the extension uses it for |
|---|---|---|
| `init_qsvs()`, `min_max_calibrate()` | `naive_min_max_quantize` | Recording the range of each tensor. They are registered without changes. |
| `get_tensor_quant_params()` | `naive_min_max_quantize` | The scales and zero points of the input, the output and the two weight tensors, and the int8 values of the weights |
| `uniform_quantize()` | `uniform_quantize_tensor` | The int8 values of the initial state, with the scale of the output |
| `symmetric_quantize_bias_tensor()` | `uniform_quantize_tensor` | The int32 biases and their scales |
| `get_tensor_transformation_params()` | `common_utils` | Describing the change to each tensor in the form that the package expects |
| `get_tensor_name()`, `get_tensor_data()` | `tfl_flatbuffer_utils` | Reading the names and the constant data of the tensors |

The extension could have computed the scales with code of its own. It uses the
package's functions because the package also chooses scales for the same
tensors. For example, it handles the input of the model separately from the
operation that reads it. If the two results were different, the tensor would
have to be converted from one scale to the other. Calling the same functions
makes them agree.

The notebook script uses one more undocumented function, `min_max_update()` in
`qsv_utils`. It passes the function to `CalibrationInterpreter`, so that the
calibration keeps the smallest and largest value over all samples. The default
is a moving average, which depends on the order of the samples.

**How the risk is limited.** Changing the package itself was the alternative,
but a modified copy would have to be maintained and updated. The extension is
safer to keep, for three reasons:

*   The version of the package is fixed at 0.13.0, so nothing can change without
    a deliberate upgrade.
*   The interpreter class is only replaced inside the `with` statement, and the
    original is restored even after an error.
*   The comment at the top of the file lists what to check before an upgrade.
    Check in particular that the new models really are int8, because an
    operation that the package skips does not cause an error. Check also whether
    the package has gained a public way to add a custom kernel or to allow a
    custom operation. That would make the first two of the four interfaces
    unnecessary.

### Choosing a method

The two methods differ in how they find the range of the hidden state, which
determines its int8 scale. `quantize_gru_model()` uses the hidden states of
every time step. `litert-quantizer` can only measure the tensors of the model,
and the hidden states inside a `tflm.gru` operation are not tensors.

This matters for a layer that returns only its last hidden state. The output of
such a layer contains the last time step and nothing else, so `litert-quantizer`
chooses a scale that fits the last time step. An earlier hidden state can be
larger than the largest value that this scale can represent. The kernel then
replaces it with that largest value, which adds an error to the time steps that
follow. The same happens to values that are too small.

| | `quantize_gru_model()` | `litert-quantizer` |
|---|---|---|
| Range of the hidden state | All time steps | The operation's output only |
| Models with other operations | Not supported | The package supports them, but it has only been tried with `tflm.gru` models here |
| Depends on non-public parts of a package | No | Yes |
| Largest error in the [example model](#the-example-model) | 5.18e-03 | 7.52e-03 |
| Mean error in the [example model](#the-example-model) | 1.19e-03 | 1.19e-03 |

For a model that contains only GRU layers, `quantize_gru_model()` is the safer
choice. In the [example model](#the-example-model), its largest error is about
30% smaller, while the mean errors of the two methods are almost the same.

## Testing

| Test | What it covers |
|---|---|
| `gru_test.cc` (18 tests) | The TFLM kernel in float32 and int8: both `reset_after` modes, all four activations, sequences and last outputs, batch sizes 1 and 2, and the refusal of unsupported types, scales, shapes and options. |
| `gru_helper_test.cc` (12 tests) | Cases that a model cannot easily reach: null biases, shared state and output buffers, values that saturate, and scales that `PrepareGruInt8()` must reject. |
| [gru_quant_test.py](#gru_quant_testpy) | Int8 models with one GRU layer, converted by the TFLite converter and quantized with `quantize_gru_model()`, run in both interpreters. |
| [gru-notebook.py](#gru-notebookpy) | Trained models from training to inference, in both interpreters. |

The expected values in `gru_test.cc` come from `keras.layers.GRU`, not from
`CustomGRU` or from the kernels. An error in the design would otherwise be
present on both sides of the comparison and stay hidden.

`gru_quant_test.py` runs 64 valid int8 models, one for every combination of the
four activations, the four recurrent activations, `reset_after` and
`return_sequences`. Each has 16 units, 20 time steps and a batch size of 2. For
every model, the outputs of LiteRT and TFLM must be exactly equal, and no output
may differ from `keras.layers.GRU` by more than 2 int8 steps. All 64 pass:

| `reset_after` | `return_sequences` | Models | Largest error (int8 steps) | Average of the mean errors (int8 steps) |
|---|---|---:|---:|---:|
| True | True | 16 | 1.698 | 0.271 |
| True | False | 16 | 1.015 | 0.285 |
| False | True | 16 | 1.465 | 0.269 |
| False | False | 16 | 1.029 | 0.259 |

It also runs 32 models that each have one unsupported change, such as a scale
that is wrong by 1%. Both kernels refuse all 32.

`gru_quant_test.py` runs only as part of the notebook, because it needs
TensorFlow to build its models.

## Results

All results are for the [example model](#the-example-model) and were measured in
December 2026.

### Training and test setup

[The example model](#the-example-model) shows the code of the two models. This
table lists their properties, and the data that they were trained and tested
with.

| Property | Value |
|---|---|
| Layers | 2 GRU layers of 16 units; the first returns sequences |
| Input | Batch size 1, 10 time steps, 8 features |
| Settings | The Keras defaults: tanh, sigmoid, `reset_after=True`, biases |
| Parameters | 2,880 |
| Training | 1,024 random samples, 3 epochs, the same initial weights for both models |
| Calibration | 256 training samples |
| Test data | 256 samples with 16 outputs each, so 4,096 output values |

After training, the predictions of the two Keras models differ by at most
5.96e-08, which confirms that the two layers compute the same function.

Each model is converted in two ways, with `from_concrete_functions()` and with
`from_keras_model()`. The errors, arena sizes and speeds of the two conversions
are identical, so the tables below show one row for both. Only the file sizes
differ slightly.

The Keras GRU int8 model is not int8 throughout. The operations in its loop
bodies are int8, but its hidden states and the sequence between its two layers
are float32, for the reason given in [The problem](#the-problem). Keep this in
mind when comparing it with the `CustomGRU` int8 models.

### Model error

The error is the absolute difference between an output of the converted model
and the same output of the Keras float32 model that it was converted from. Int8
outputs are converted back to real values first.

**Float32 models**

| Model | Interpreter | Largest error | Mean error |
|---|---|---:|---:|
| CustomGRU | LiteRT | 6.705523e-08 | 1.277391e-08 |
| CustomGRU | TFLM | 6.705523e-08 | 1.277391e-08 |
| Keras GRU | LiteRT | 7.450581e-08 | 1.328658e-08 |
| Keras GRU | TFLM | 7.450581e-08 | 1.321803e-08 |

**Int8 models**

| Model | Quantized with | Interpreter | Largest error | Mean error |
|---|---|---|---:|---:|
| CustomGRU | `quantize_gru_model()` | LiteRT | 5.176506e-03 | 1.191888e-03 |
| CustomGRU | `quantize_gru_model()` | TFLM | 5.176506e-03 | 1.191888e-03 |
| CustomGRU | `litert-quantizer` | LiteRT | 7.515386e-03 | 1.191534e-03 |
| CustomGRU | `litert-quantizer` | TFLM | 7.515386e-03 | 1.191534e-03 |
| Keras GRU | `litert-quantizer` | LiteRT | 1.237947e-02 | 2.422481e-03 |
| Keras GRU | `litert-quantizer` | TFLM | 1.237947e-02 | 2.416300e-03 |

`CustomGRU` gives the same errors in LiteRT and TFLM because both use
`gru_helper`. The Keras GRU models use each interpreter's own kernels, so their
errors differ slightly.

To put the int8 errors in proportion: the trained model itself differs from the
training targets by 8.58e-02 on average, which is about 70 times the mean error
that int8 adds to `CustomGRU`.

### Float32 error in ULPs

A ULP ("unit in the last place") is the distance between two neighboring values
of a number format. An error in ULPs shows how close a result is to the best
that the format can do. For float32, the size of a ULP depends on the size of
the value, so the error can be expressed in two ways. Both are useful.

**Full-scale ULPs.** Here, one unit is the ULP of the largest outputs. The
largest output of these models has a magnitude of 0.329. Float32 values between
0.25 and 0.5 are 2^-25, or about 2.98e-08, apart. This is the better measure of
the overall accuracy, because every output is measured with the same unit.

| Model | Interpreter | Mean | 99th percentile | Maximum |
|---|---|---:|---:|---:|
| CustomGRU | LiteRT and TFLM | 0.43 | 1.50 | 2.25 |
| Keras GRU | LiteRT | 0.45 | 1.50 | 2.50 |
| Keras GRU | TFLM | 0.44 | 1.50 | 2.50 |

The table covers two converted float32 models: the one made from `CustomGRU`
layers and the one made from `keras.layers.GRU` layers. Each is compared with
the trained Keras model that it was converted from. For both, every output is
within 2.5 ULPs of the original, in LiteRT and in TFLM. Differences of this size
are normal for float32. They come from adding numbers in a different order and
from different implementations of tanh and sigmoid.

**ULPs of each output.** This measure uses the same two converted models. It
compares each output with the same output of the trained Keras model that the
converted model was made from, and shows how close together the two float32
values are:

*   A distance of 0 means that the two values are identical.
*   A distance of 1 means that they are neighbors: float32 has no other value
    between them.
*   A distance of 2 means that there is one other float32 value between them,
    and so on.

Each converted model produces 4,096 output values for the test data. The table
shows how many of them are at each distance when the model runs in TFLM.

| Distance (ULPs) | CustomGRU outputs | CustomGRU share | Keras GRU outputs | Keras GRU share |
|---|---:|---:|---:|---:|
| 0 (identical) | 587 | 14.3% | 580 | 14.2% |
| 1 | 801 | 19.6% | 752 | 18.4% |
| 2 | 713 | 17.4% | 745 | 18.2% |
| 3–4 | 742 | 18.1% | 724 | 17.7% |
| 5–8 | 572 | 14.0% | 585 | 14.3% |
| 9–16 | 330 | 8.1% | 364 | 8.9% |
| 17–32 | 173 | 4.2% | 168 | 4.1% |
| 33–64 | 94 | 2.3% | 89 | 2.2% |
| 65 or more | 84 | 2.1% | 89 | 2.2% |

The median distance is 2 ULPs for both converted models. The largest distances
are 5,824 ULPs for the `CustomGRU` model and 6,400 for the Keras GRU model.
These look alarming but are harmless. They belong to outputs that are very close
to 0, where float32 values are extremely close together. An absolute error of
1e-08 is then thousands of ULPs, although it is no larger than the errors of the
other outputs.

The conclusion is that `CustomGRU` is as accurate in float32 as the operations
that the converter makes from `keras.layers.GRU`.

### Int8 error in ULPs

For an int8 tensor, neighboring values are always the same distance apart: the
scale of the tensor. One int8 ULP is therefore one int8 step of the model's
output.

| Model | Quantized with | Scale of the output (1 ULP) | Zero point |
|---|---|---:|---:|
| CustomGRU | `quantize_gru_model()` | 0.002654 | 4 |
| CustomGRU | `litert-quantizer` | 0.002490 | 12 |
| Keras GRU | `litert-quantizer` | 0.002490 | 12 |

The first scale is slightly larger because it covers the hidden states of all
time steps, and not only of the last.

The next table shows the error compared with the Keras float32 outputs. No int8
model can have a maximum of less than about 0.5 ULP, because rounding the final
result alone costs that much.

| Model | Quantized with | Interpreter | Mean | 99th percentile | Maximum |
|---|---|---|---:|---:|---:|
| CustomGRU | `quantize_gru_model()` | LiteRT and TFLM | 0.45 | 1.48 | 1.95 |
| CustomGRU | `litert-quantizer` | LiteRT and TFLM | 0.48 | 1.57 | 3.02 |
| Keras GRU | `litert-quantizer` | LiteRT | 0.97 | 3.23 | 4.97 |
| Keras GRU | `litert-quantizer` | TFLM | 0.97 | 3.16 | 4.97 |

The next table answers a slightly different question: how far is each TFLM int8
output from the best possible int8 value, which is the Keras float32 output
rounded to int8? The distances are whole numbers.

| Distance (ULPs) | CustomGRU, `quantize_gru_model()` | CustomGRU, `litert-quantizer` | Keras GRU, `litert-quantizer` |
|---:|---:|---:|---:|
| 0 (best possible) | 62.57% | 59.96% | 31.93% |
| 1 | 36.52% | 38.60% | 46.73% |
| 2 | 0.90% | 1.42% | 17.31% |
| 3 | 0 | 0.02% | 3.61% |
| 4 | 0 | 0 | 0.37% |
| 5 | 0 | 0 | 0.05% |

About 60% of the `CustomGRU` outputs are the best possible int8 value, and about
99% are at most 1 ULP away from it. For the Keras GRU model, the shares are 32%
and 79%. The most likely reason is the one given in
[Why the intermediate values are int16](#why-the-intermediate-values-are-int16):
that model rounds its
intermediate results to int8 many times in each time step, while `tflm.gru`
rounds once.

With `litert-quantizer`, a single output of the 4,096 is 3 ULPs away. This is
the output that causes the larger maximum.

### Model size

The sizes are those of the `.tflite` files in bytes. *Concrete* and *Keras* are
the two conversions, with `from_concrete_functions()` and `from_keras_model()`.
The aligned sizes are after running the alignment tool, which a model needs
before it can run on an embedded target. [HiFi5 benchmarks](#hifi5-benchmarks)
explains why.

| Model | Concrete | Keras | Concrete, aligned | Keras, aligned |
|---|---:|---:|---:|---:|
| Keras GRU float32 | 30,036 | 30,100 | 29,792 | 29,840 |
| CustomGRU float32 | 13,612 | 13,644 | 13,680 | 13,712 |
| Keras GRU int8 | 23,896 | 23,976 | 23,408 | 23,504 |
| CustomGRU int8, `quantize_gru_model()` | 6,112 | 6,144 | 6,064 | 6,096 |
| CustomGRU int8, `litert-quantizer` | 6,072 | 6,104 | 6,096 | 6,128 |

The `CustomGRU` model is 2.2 times smaller in float32 and 3.9 times smaller in
int8. The weights are not the reason, since they are the same in both models:
11,520 bytes in float32. The difference is the description of the graph:

| Contents of the float32 model | Keras GRU | CustomGRU |
|---|---:|---:|
| Subgraphs | 5 | 1 |
| Operations | 55 | 2 |
| Kinds of operations | 15 | 1 |
| Tensors | 124 | 12 |

The number of *kinds* of operations also matters for the size of the program,
because a program has to include a kernel for each kind. The sizes of the
kernels in the program were not measured.

### Arena size

The arena is the memory that TFLM uses for everything except the model and the
program. Its *head* holds tensors and scratch buffers, and the same memory is
used again by different operations. Its *tail* holds persistent data that is
needed for as long as the interpreter exists.

**On a 64-bit PC**, as reported by the TFLM Python interpreter, in bytes:

| Model | Head | Tail | Total | Compared with the Keras GRU of the same type |
|---|---:|---:|---:|---:|
| Keras GRU float32 | 3,152 | 10,312 | 13,464 | |
| CustomGRU float32 | 8,960 | 1,208 | 10,168 | 24% smaller |
| Keras GRU int8 | 3,152 | 11,344 | 14,496 | |
| CustomGRU int8, either method | 3,152 | 1,296 | 4,448 | 69% smaller |

**On HiFi5**, as reported by the benchmark tool, in bytes:

| Model | Total, reference kernels | Total, optimized kernels |
|---|---:|---:|
| Keras GRU float32 | 11,816 | 11,912 |
| CustomGRU float32 | 11,688 | 11,688 |
| Keras GRU int8 | 12,460 | 14,092 |
| CustomGRU int8, either method | 5,932 | 5,932 |

Do not compare the two tables with each other. Pointers have different sizes on
the two machines, and the benchmark tool always reserves room for 100 resource
variables, while the Python interpreter reserves only what the model needs.

The two kinds of model use the arena in opposite ways:

*   **The Keras GRU models have a large tail**, because each of their many
    operations and tensors needs persistent data. That memory can never be used
    for anything else.
*   **The CustomGRU models have a small tail and a larger head.** In the
    [example model](#the-example-model), the head is exactly what the second
    layer needs. In float32 this is 8,256 bytes of scratch memory, 640 bytes for
    its input and 64 bytes for its output, which add up to 8,960 bytes. In a
    larger model, other operations can use the same memory at other times.

The head of a `CustomGRU` model grows with the number of time steps, because the
input projection is stored for all of them, and with the size of the weights,
because of the transposed copies. A float32 layer with many units can therefore
need more arena memory than the equivalent Keras GRU layer. On HiFi5, the two
float32 models already need almost the same amount.

### HiFi5 benchmarks

**How it was measured**

*   The models ran in TFLM's generic benchmark tool
    (`tensorflow/lite/micro/tools/benchmarking`) on the Cadence instruction set
    simulator (`xt-run`), and not on real hardware. The core was
    `PRD_H5_RDO_07_01_2022`, with the RI-2022.9 tools.
*   *Reference* means the build configuration `xtensa-hifi5`, which uses only
    TFLM's portable reference kernels. *Optimized* means `xtensa-hifi5-nnlib`,
    which uses the kernels that are optimized for HiFi5 with Cadence's NN
    library.
*   Times are in the ticks that the benchmark tool reports, for one inference on
    random input. Fewer ticks are better.
*   The outputs of every model were identical with the reference and the
    optimized kernels.
*   The optimized kernels need data that is aligned in memory. The Python code
    that writes `.tflite` files ignores the alignment that the TFLite schema
    asks for, so the models were first passed through the tool
    `tensorflow/lite/micro/tools/tflite_flatbuffer_align.py`. Without this step,
    the optimized fully connected kernel fails for the Keras GRU int8 models.
    The reference results were measured without this step.
*   For the Keras GRU models, the total that the tool prints is too high. It
    adds the time of each `WHILE` operation and also the times of the operations
    inside it, which counts them twice. The tables count them once.

**Reference kernels**

The *speed factor* is the number of ticks of the Keras GRU model divided by the
number of ticks of the model in that row. A factor above 1 means faster than the
Keras GRU model.

| Model | Inference (ticks) | Speed factor vs. Keras GRU float32 | Speed factor vs. Keras GRU of the same type | Preparation (ticks) |
|---|---:|---:|---:|---:|
| Keras GRU float32 | 478,522 | 1.00 | 1.00 | 299,206 |
| CustomGRU float32 | 209,350 | 2.29 | 2.29 | 15,349 |
| Keras GRU int8 | 1,199,129 | 0.40 | 1.00 | 372,781 |
| CustomGRU int8, `quantize_gru_model()` | 306,997 | 1.56 | 3.91 | 22,475 |
| CustomGRU int8, `litert-quantizer` | 306,997 | 1.56 | 3.91 | 22,460 |

**Optimized kernels**

| Model | Inference (ticks) | Speed factor vs. Keras GRU float32 | Speed factor vs. Keras GRU of the same type | Preparation (ticks) |
|---|---:|---:|---:|---:|
| Keras GRU float32 | 483,610 | 1.00 | 1.00 | 301,514 |
| CustomGRU float32 | 209,352 | 2.31 | 2.31 | 15,361 |
| Keras GRU int8 | 341,082 | 1.42 | 1.00 | 684,998 |
| CustomGRU int8, `quantize_gru_model()` | 306,999 | 1.58 | 1.11 | 22,483 |
| CustomGRU int8, `litert-quantizer` | 306,999 | 1.58 | 1.11 | 22,468 |

*Preparation* is the time for `AllocateTensors()`, which runs once when the
program starts.

**Time in each tflm.gru operation**

| Model | First layer (ticks) | Second layer (ticks) |
|---|---:|---:|
| CustomGRU float32 | 72,691 | 136,659 |
| CustomGRU int8 | 145,079 | 161,918 |

These are the times with the reference kernels. With the optimized kernels, each
is at most 1 tick longer.

**Time in each kind of operation, Keras GRU models**

The operations with the most ticks are shown. "Other" includes the time that the
`WHILE` operations spend on starting the loop bodies and copying their tensors,
so each column adds up to the inference time in the tables above.

| Operation | Times run (float32 / int8) | Float32 reference | Float32 optimized | Int8 reference | Int8 optimized |
|---|---:|---:|---:|---:|---:|
| `FULLY_CONNECTED` | 40 / 40 | 114,640 | 114,880 | 252,560 | 30,190 |
| `LOGISTIC` | 40 / 40 | 70,364 | 70,684 | 247,942 | 9,320 |
| `ADD` | 120 / 120 | 40,840 | 40,720 | 203,340 | 53,760 |
| `TANH` | 20 / 20 | 30,811 | 30,811 | 127,695 | 4,660 |
| `MUL` | 60 / 60 | 34,620 | 34,800 | 79,440 | 30,720 |
| `SUB` | 20 / 20 | 11,020 | 11,000 | 46,620 | 11,780 |
| `STRIDED_SLICE` | 61 / 61 | 39,209 | 39,575 | 39,589 | 39,775 |
| `QUANTIZE` and `DEQUANTIZE` | 0 / 62 | 0 | 0 | 61,785 | 16,617 |
| Other | | 137,018 | 141,140 | 140,158 | 144,260 |
| Total | | 478,522 | 483,610 | 1,199,129 | 341,082 |

**What the results show**

*   **Fusing makes float32 inference 2.3 times faster.** The arithmetic is
    essentially the same, but one call replaces hundreds. In the Keras GRU
    model, 87,368 ticks, or 18%, are spent in the two `WHILE` operations but
    outside the operations in their bodies. `STRIDED_SLICE` and the operations
    that manage the loop take more time on top of that. `CustomGRU` also
    multiplies the input of all time steps by the kernel at once, so it calls
    the fully connected function 22 times instead of 40.
*   **Fusing also makes the program start faster.** Preparation is about 17 to
    30 times faster, because there are only two operations to prepare.
*   **The optimized kernels do not help float32.** The optimized float32
    versions of `FULLY_CONNECTED` and `MUL` are only compiled when
    `INCLUDE_FLOAT_OPT` is defined, and no build file defines it.
*   **The optimized kernels do not change CustomGRU**, because `tflm.gru` has no
    optimized version. `gru_helper` calls the reference functions directly.
*   **The Keras GRU int8 model becomes 3.5 times faster with the optimized
    kernels.** It is then almost as fast as `CustomGRU` int8, which uses only
    reference code. The two activations show the largest gains: about 27 times
    faster for both.
*   **CustomGRU int8 is slower than CustomGRU float32** on this core. The int8
    code has to scale and round every result in software, while the core has a
    floating-point unit. On a processor without one, the result can be the
    opposite. The time within the operation has not been profiled.

The last three points suggest that an optimized `tflm.gru` kernel for HiFi5
would have a large effect. The Keras GRU int8 model shows how much faster the
same calculations are with Cadence's library.

## How to reproduce the results

**Unit tests**

```bash
bazel test //tensorflow/lite/micro/kernels:gru_test \
  //tensorflow/lite/micro/kernels:gru_helper_test
```

**Training, conversion, quantization, errors and arena sizes on a PC**

```bash
bazel run //python/tflite_micro/tflm/ops:gru-notebook
```

The script trains both [example models](#the-example-model) and saves the
converted ones in `/tmp`, for example as `/tmp/custom_gru_concrete.tflite` and
`/tmp/custom_gru_concrete_int8.tflite`. It prints the largest and the mean
errors, and the use of the arena. It uses fixed random seeds. The Python
packages that it needs are listed in
[gru_notebook_requirements.in](#gru_notebook_requirementsin). The exact versions
of those packages and of everything that they depend on are fixed in
`gru_notebook_requirements.txt`, in the same directory as the script.

The notebook does not print errors in ULPs. Those in this document were computed
from the same models and test data by a separate script that is not part of the
repository. It uses these definitions:

*   Full-scale float32 ULPs: `abs(output - keras_output) / 2**-25`.
*   Float32 ULPs of each output: the number of float32 values from one result to
    the other, which is the difference of their bit patterns when both have the
    same sign.
*   Int8 ULPs: `abs(output - keras_output) / output_scale`.
*   Distance from the best int8 value: the difference between the int8 output
    and the Keras output quantized with the scale and zero point of the output.

**HiFi5 benchmarks**

These need the Cadence tools and a license. First align the model:

```bash
bazel build //tensorflow/lite/micro/tools:tflite_flatbuffer_align
bazel-bin/tensorflow/lite/micro/tools/tflite_flatbuffer_align \
  /tmp/custom_gru_concrete_int8.tflite /tmp/custom_gru_aligned.tflite
```

Then build the benchmark tool and the script that starts the simulator. Use
`xtensa-hifi5` for the reference kernels, or `xtensa-hifi5-nnlib` for the
optimized ones:

```bash
bazel build --config=xtensa-hifi5-nnlib \
  //tensorflow/lite/micro/tools/benchmarking:tflm_benchmark \
  //tensorflow/lite/micro/tools/toolchains/xtensa:run_hifi5
bazel-bin/tensorflow/lite/micro/tools/toolchains/xtensa/run_hifi5 \
  bazel-bin/tensorflow/lite/micro/tools/benchmarking/tflm_benchmark \
  /tmp/custom_gru_aligned.tflite
```

The scripts find the Cadence tools through the environment variables
`XTENSA_BASE`, `XTENSA_TOOLS_VERSION` and `LM_LICENSE_FILE`.

The results in this document are for a different core and tools version from the
ones that the repository uses by default. They were made after changing the
files in `tensorflow/lite/micro/tools/toolchains/xtensa` to use the core
`PRD_H5_RDO_07_01_2022` and version `RI-2022.9-linux` of the tools. With the
default settings, the numbers will be different.

## Limitations and possible improvements

**Limitations**

*   The activations can only be linear, relu, sigmoid and tanh.
*   The model must have a fixed batch size and a fixed number of time steps.
*   In int8, there is one scale for each tensor. Per-channel scales are not
    supported.
*   Int8 weights with float32 or int16 activations are not supported.
*   The LiteRT plugin works with version 2.5.0 of `ai-edge-litert` only.
*   With `litert-quantizer`, the scale of a layer that returns only its last
    hidden state does not take the earlier hidden states into account.

**Possible improvements**

These are smaller changes. [Things TBD](#things-tbd) describes the larger ones.

| Improvement | Benefit | Cost |
|---|---|---|
| Transposing the weights once, in the converter or in `GruPrepare()` | No transpose in each inference | In the converter: a new weight layout and a new version of the operation. In `GruPrepare()`: persistent memory for the copies |
| Computing the input projection for each time step instead of all at once | A smaller head, because the input projection is stored for one time step and not for all of them. Its size no longer depends on the number of time steps, although the sizes of the input and output sequences still do | More calls of the matrix multiply, each with fewer rows. The total number of multiplications stays the same, so the cost is the overhead of the extra calls. It could be larger with an optimized kernel, which may be faster with many rows at once |
| A separate scale for the weights of each gate | More precision when the gates have weights of very different sizes | Per-channel scales in the model and changes to both kernels |

## Things TBD

This section describes four pieces of work that have not been started. For each
one, it explains why the work is useful, what already exists, and what has to be
done or decided. Nothing here has been implemented or measured, so the designs
are proposals.

| Item | What it would make possible |
|---|---|
| [16x8 quantization support](#16x8-quantization-support) | More accurate integer models, with weights of the same size |
| [Optimized Xtensa kernel support](#optimized-xtensa-kernel-support) | Faster inference on HiFi processors |
| [Improved quantization tooling](#improved-quantization-tooling) | Quantizing more kinds of models, with fewer steps and fewer risks |
| [CustomGRUStep class](#customgrustep-class) | Models that process a stream, one time step at a time |

The items affect each other. Both quantization tools, `quantize_gru_model()` and
`litert-quantizer`, already produce working int8 `CustomGRU` models. For the
other items, their state is different:

*   **16x8 models.** `litert-quantizer`, with the extension in this repository
    and a suitable recipe, can already produce them. `quantize_gru_model()`
    cannot. The main missing piece is support in the kernels.
*   **Int8 models that receive their hidden state as an input**, as a
    `CustomGRUStep` model would. Neither tool can produce them yet.

### 16x8 quantization support

**What it is.** In a 16x8 model, the weights are int8, as they are now, but the
input, the hidden state and the output are int16.

**Why it is useful.** The hidden state is the one value that an int8 model
rounds to int8 in every time step, and the error is carried into all later time
steps. An int16 state has 256 times as many values, so this error would almost
disappear. That can matter for long sequences, and for models in which int8 is
not accurate enough. The weights would not grow. The input, state and output
tensors would double in size.

**What already exists.** Much of the arithmetic is ready, because the values
inside a time step are already int16:

*   `MatMul()` in `gru_helper.cc` already accepts int16 input with an int64
    accumulator. `GruStep()` uses it when `reset_after` is false.
*   The calculation of the new hidden state uses int64 sums, which are large
    enough for an int16 state.
*   TFLM's LSTM kernel supports the same combination of types, so it can serve
    as an example.
*   `litert-quantizer`, with the extension in this repository, can already
    produce the models. The extension needs no changes.

Whether `litert-quantizer` quantizes the `tflm.gru` operations depends on the
`skip_checks` setting in the recipe, which is explained in
[Method 2: litert-quantizer](#method-2-litert-quantizer). The package's own 16x8
recipe, `static_wi8_ai16`, was tried with and without it:

| Recipe | `tflm.gru` operations in the result | Do the kernels accept the model? |
|---|---|---|
| `static_wi8_ai16`, unchanged | float32. The quantizer skips them without an error. It only adds conversions at the input and output of the model. | Yes, as float32 operations |
| `static_wi8_ai16`, with `skip_checks` set to true | 16x8: int16 input, state and output with a zero point of 0, int8 weights and int64 biases | No, because they do not support int16 yet |

The package's int8 recipe, `static_wi8_ai8`, also leaves the `tflm.gru`
operations as float32 when it is used unchanged.

**What has to be done**

1.  Define the format of the tensors. TFLite's rules for 16x8 are int16 with a
    zero point of 0 for the input, state and output, and int64 for the biases.
2.  Add int16 versions of `GruStep()`, `GruSequence()` and the function that
    prepares the multipliers. Making the int8 versions into templates would
    avoid a second copy of the code.
3.  Accept the new types in both kernels, and check them as strictly as the int8
    ones.
4.  Add a 16x8 recipe with `skip_checks` for `litert-quantizer` to the notebook,
    and add 16x8 to `quantize_gru_model()`.
5.  Add tests. `gru_quant_test.py` can compare the new models with Keras in the
    same way as the int8 models.

**What has to be decided.** The formats inside a time step were chosen for an
int8 state. The input of tanh or sigmoid is the sum of an
[input part and a recurrent part](#number-formats-inside-a-time-step). Each of
them has 11 fractional bits, so rounding each one adds an error of up to
0.00024. For a hidden state between -1 and 1, one int16 step is only 0.00003.
The rounding of these two values, and no longer that of the state, could then
limit the accuracy. Adding them as int32 values and rounding only the sum would
reduce this error. Measurements should show whether it is necessary.

### Optimized Xtensa kernel support

**Why it is useful.** `tflm.gru` runs only reference code on every processor.
The [HiFi5 benchmarks](#hifi5-benchmarks) show what this costs: Cadence's
library makes the Keras GRU int8 model 3.5 times faster, and does nothing for
`CustomGRU`.

**What already exists.** Cadence's NN library for HiFi5, in the version that
this repository uses, contains functions for most of the int8 calculations.
There are two ways to use them.

**Option 1: one call for the whole sequence.** The library has a function for an
int8 GRU, `xa_nn_gru_sym8sxasym8s()`. It applies the reset gate after the matrix
multiply, as `reset_after=True` does, and it takes the weights of each gate
separately. It would be the least code, but it differs from `gru_helper`:

| | `gru_helper` | `xa_nn_gru_sym8sxasym8s()` |
|---|---|---|
| `reset_after` | True or false | True only |
| Activations | linear, relu, sigmoid, tanh | tanh, with sigmoid for the gates |
| Output | The sequence or the last state | The sequence only |
| Matrix multiplies for each time step | 1 with `reset_after=True` | 3, one for each gate |
| Largest value that `x @ K` and `h_tm1 @ RK` can each have, before they are added | 16 | 8 |

The last row is a risk for accuracy. The results of the two matrix multiplies,
with their biases, are added to give the input of tanh or sigmoid. A result that
is too large is replaced by the largest value allowed, which makes the sum
wrong. [Number formats inside a time step](#number-formats-inside-a-time-step)
explains that a limit of 8 caused errors of up to 154 int8 steps in layers with
large weights. The function could therefore be suitable for some models only.

**Option 2: the same algorithm with optimized functions.** An Xtensa version of
`gru_helper` would keep the structure of the reference code, and call a library
function for each calculation:

| Calculation | Library function |
|---|---|
| int8 matrix multiply with int16 result | `xa_nn_matmul_sym8sxasym8s_sym16s()` |
| int16 tanh and sigmoid | `xa_nn_vec_tanh_sym16s_sym16s()`, `xa_nn_vec_sigmoid_sym16s_sym16s()` |
| Adding the results of the two matrix multiplies | New code with HiFi intrinsics, because the sum has a different format from the two values. `xa_nn_elm_add_16x16_16()` needs all three to have the same format |
| New hidden state | `xa_nn_gru_hidden_state_update_8()`, or new code with HiFi intrinsics |

Option 2 is the better starting point, because it supports every setting of the
layer and keeps the number formats that were chosen for accuracy. One detail
needs attention. The reference code uses a separate multiplier for each row of
the weights, and the matrix multiply in the table has only one for all rows.
With the default activations the multipliers of all rows are equal, so one call
is enough. With relu or linear, two calls are needed.

**What has to be done**

1.  Profile the reference code on HiFi5, so that the most expensive parts are
    optimized first. This has not been done yet.
2.  Write the Xtensa version, for `tensorflow/lite/micro/kernels/xtensa`, and
    add it to the Bazel and Make builds.
3.  Run `gru_test` and `gru_helper_test` on the simulator, and repeat the
    benchmarks.
4.  Check the library for HiFi3 and HiFi4. Only the one for HiFi5 has been
    examined.

**What has to be decided.** The outputs of LiteRT and TFLM are now exactly
equal, because both use the same code. An optimized kernel may round
differently. The project has to decide whether it must match the reference code
exactly, or how large a difference is acceptable.

Float32 needs a separate decision. The optimized float32 versions of some
existing kernels are not compiled, because no build file defines
`INCLUDE_FLOAT_OPT`.

### Improved quantization tooling

**Why it is useful.** Each of the two methods in
[Quantizing a model](#quantizing-a-model) has a weakness that the other does not
have. `quantize_gru_model()` measures all hidden states, but it only accepts
models that consist of `tflm.gru` operations. `litert-quantizer` accepts models
with other operations, but it only sees the last hidden state of some layers,
and the extension for it depends on non-public parts of the package.

**What has to be done**

*   **Give `litert-quantizer` the range of all hidden states.**
    `gru_layer_states()` already computes them from the Keras model. The
    extension could use that range for the output of each `tflm.gru` operation,
    in place of the range from the calibration. This should remove the
    difference in accuracy between the two methods.
*   **Replace the non-public interfaces.** This needs two additions to
    `litert-quantizer` itself: a way to give its interpreters a custom kernel,
    and a way to register a custom operation by its name. The second would also
    let `tflm.gru` and `moe` be used together. Both could be proposed to the
    developers of the package.
*   **Report operations that were not quantized.** `litert-quantizer` leaves an
    operation that it skips as float32 without an error. A check after the
    quantization should list every operation that still has float32 tensors.
*   **Support an initial state that is not constant.** Both methods read the
    values of the initial state from the model. In a streaming model it is an
    input, so it has no stored values and only needs a scale.
*   **Support 16x8 in `quantize_gru_model()`.** `litert-quantizer` can already
    produce these models, as described above.
*   **Move `quantize_gru_model()` out of the test code.** It is in
    `build_test_models.py`, whose main purpose is to build models for the tests.
    A module of its own, with a command-line tool, would be easier to find and
    to use.

### CustomGRUStep class

**What it is.** `CustomGRUStep` would be a Keras layer that computes a single
time step. The caller passes it the input of that time step and the previous
hidden state, and it returns the new hidden state:

```python
# x_t: (batch, features), h_tm1: (batch, units), h_t: (batch, units)
h_t = CustomGRUStep(units, fused=True)([x_t, h_tm1])
```

**Why it is useful.** Many embedded applications, such as keyword detection or
noise reduction, receive their data continuously and have to respond after every
time step. `CustomGRU` needs the whole sequence before it can start. A streaming
model also needs less memory, because the input projection is stored for one
time step and not for all of them.

It should already be possible to build a similar model, by using `CustomGRU`
with a sequence length of 1, an explicit initial state and
`return_sequences=False`. The output is then the new hidden state. This has not
been tried. `CustomGRUStep` would make this simpler, because it has no time
dimension and shows the state clearly as an input and an output.

**How it would be used**

1.  Train a model with `CustomGRU` or `keras.layers.GRU` on complete sequences,
    as before.
2.  Build a second model with `CustomGRUStep` layers, in which the previous
    state of each layer is an input of the model and its new state is an output.
3.  Copy the weights with `get_weights()` and `set_weights()`. This requires the
    new layer to use the same weights, in the same order.
4.  Convert the second model. The application runs it once for each time step,
    and passes the states that it returns to the next run.

Keeping the states outside the model makes it easy for an application to reset
them, or to process several streams with one model.

**What has to be decided**

*   **Which operation it becomes.** The layer could be converted to `tflm.gru`
    with one time step, which needs no new kernel. It could also become a new
    operation, for example `tflm.gru_step`, whose kernel calls `GruStep()`
    directly. The first choice is less work, so it is the better one to start
    with.
*   **When the weights are transposed.** The kernels transpose both weight
    matrices in every call. For a whole sequence this cost is shared by all time
    steps. In a streaming model it is paid in each one, and with a batch size of
    1 it moves as many values as the matrix multiplies have multiplications. The
    improvement in
    [Limitations and possible improvements](#limitations-and-possible-improvements)
    that transposes the weights only once is therefore much more important here.

**What needs care in int8**

*   The state that a model returns is the input of its next run, so the two must
    have the same scale and zero point. The kernels already require this.
*   The range of the state must be measured over long sequences. The states of
    the first few time steps can be smaller than those that follow.
*   An application must start with a state whose real value is 0. In int8 this
    is the zero point of the state, and not the number 0.
*   The quantization tools must accept an initial state that is not constant.
    See [Improved quantization tooling](#improved-quantization-tooling).

**How to test it.** Running `CustomGRUStep` once for each time step must give
the same results as `CustomGRU` with `return_sequences=True`. In int8, with the
same scales, the results should be exactly equal, because `GruSequence()` also
computes one time step after the other with `GruStep()`.

## Source code

This section contains the main source files that the rest of the document refers
to, as they were in December 2026. The code is folded; select "Show the code" to
see it. The files are complete, unless the text says that only a part is shown.
If a copy here differs from the file in the repository, the file in the
repository is the correct one.

### gru.py

`python/tflite_micro/tflm/ops/gru.py`

The `CustomGRU` layer, and the code that loads the LiteRT plugin library.

<details>
<summary>Show the code</summary>

```python
# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""CustomGRU: a Keras GRU layer that can be fused as the "tflm.gru" op.

CustomGRU is a Keras layer that re-implements keras.layers.GRU using only
standard Keras and TensorFlow operations (matmul, split, activations and a
tf.while_loop over the time axis), so the GRU math is explicit.

Weights use the same layout as keras.layers.GRU, so weights can be copied
between the two layers with get_weights()/set_weights():
  kernel:           (input_dim, 3 * units), gate order [z, r, h]
  recurrent_kernel: (units, 3 * units),     gate order [z, r, h]
  bias:             (2, 3 * units) when reset_after=True (row 0 is the input
                    bias, row 1 the recurrent bias), else (3 * units,)
All weights and biases are trainable.

Supported keras.layers.GRU parameters (those whose default is not None):
  units, activation, recurrent_activation, use_bias, kernel_initializer,
  recurrent_initializer, bias_initializer, dropout, recurrent_dropout,
  return_sequences, return_state, stateful, reset_after
Not supported: use_cudnn, unroll, go_backwards, and the parameters whose
default is None (regularizers, constraints, seed).
Added parameter: fused (default False), described below.

All computation over the time steps (the input projection, the time-major
transposes and the tf.while_loop with each step's GRU math) is in one
method, _gru_sequence(), which receives the weights as tensor arguments
rather than reading the layer's variables. When the layer is created with
fused=True, its _fuse_if_enabled() method wraps that method in
  tf.function(experimental_implements=(
      'name: "tflm.gru" attr {key: "tfl_fusable_op" value { b: true } } ...'))
so that the TFLite converter can turn it into one "tflm.gru" operation,
whose six inputs are the input sequence, initial hidden state, kernel,
recurrent kernel, input bias and recurrent bias. The recurrent dropout mask
is not one of them: recurrent dropout applies only during training, so
training with recurrent dropout calls the unwrapped _gru_sequence() with the
mask instead, and the converted (inference) model never needs it.

The operation has a single output: the output of the layer. The final hidden
state, which return_state and stateful require, does not need an output of its
own. With return_sequences, it is the last time step of the output; otherwise,
it is the entire output. In both cases, call() extracts it from the output.
A separate output for the final hidden state would go unused in most models,
and the LiteRT quantizer cannot quantize a tensor that is never used.

The layer's activation, recurrent_activation and reset_after are further
attributes in that string, which the converter stores as the operation's
custom options for the kernels to read. The kernels support the linear, relu,
sigmoid and tanh activations, so a fused layer accepts only those.

fused is saved in the layer's config, so a model saved and loaded again
keeps it.

The layer is used by gru-notebook.py and build_test_models.py, next to this
file. Converted models with "tflm.gru" operations run with the TFLM kernel
(tensorflow/lite/micro/kernels/gru.cc) and the LiteRT plugin kernel
(python/tflite_micro/tflm/lite/kernels/gru.cc).

Importing this module loads the LiteRT plugin library, so that converted
models can then be run with
  ai_edge_litert.interpreter.InterpreterWithCustomOps(
      ..., custom_op_registerers=[TFLM_OPS_REGISTERER])
The import fails if the installed LiteRT is not the version that the plugin
was built for.
"""

import ctypes
import importlib.metadata
import os

# Not used by name: importing it loads the libLiteRt.so library that provides
# the LiteRT runtime functions the plugin library calls.
import ai_edge_litert  # noqa: F401
import keras
import tensorflow as tf

# The activations that the "tflm.gru" kernels support, with the values that the
# operation's attributes store them as: those of the TfLiteFusedActivation enum
# (tensorflow/lite/micro/builtin_op_data.h). The kernels' list of them is
# IsSupportedGruActivation() in tensorflow/lite/micro/kernels/gru_helper.cc.
_FUSED_ACTIVATIONS = {
  keras.activations.linear: 0,  # kTfLiteActNone
  keras.activations.relu: 1,  # kTfLiteActRelu
  keras.activations.tanh: 4,  # kTfLiteActTanh
  keras.activations.sigmoid: 6,  # kTfLiteActSigmoid
}

# Name of the function in the plugin library that adds the "tflm.gru" kernel to
# a LiteRT interpreter's op resolver, for InterpreterWithCustomOps'
# custom_op_registerers.
TFLM_OPS_REGISTERER = "RegisterTflmGru"

# Plugin library with the LiteRT kernel for the "tflm.gru" custom operation
# (python/tflite_micro/tflm/lite/kernels, built by Bazel as a data dependency
# of the targets that use this module).
_TFLM_OPS_PLUGIN = os.path.join(
  os.path.dirname(os.path.abspath(__file__)),
  "../lite/kernels/libtflm_ops_plugin.so",
)

# The LiteRT version that the plugin's headers (third_party/litert_c_headers)
# are from.
_TFLM_OPS_LITERT_VERSION = "2.5.0"


def _load_tflm_ops_plugin():
  """Loads the plugin library, after checking the LiteRT version.

  The plugin adds its kernel to an object that belongs to LiteRT, so it works
  only with the LiteRT version its headers are from, and could corrupt memory
  with any other. The library is loaded with RTLD_GLOBAL so that the LiteRT
  interpreter can find the TFLM_OPS_REGISTERER function by name.

  Raises:
    RuntimeError: the installed LiteRT is not _TFLM_OPS_LITERT_VERSION.
  """
  litert_version = importlib.metadata.version("ai-edge-litert")
  if litert_version != _TFLM_OPS_LITERT_VERSION:
    raise RuntimeError(
      f"{os.path.basename(_TFLM_OPS_PLUGIN)} needs ai-edge-litert "
      f"{_TFLM_OPS_LITERT_VERSION}, but {litert_version} is installed"
    )
  ctypes.CDLL(_TFLM_OPS_PLUGIN, mode=ctypes.RTLD_GLOBAL)


_load_tflm_ops_plugin()


@keras.saving.register_keras_serializable(package="tflm_custom_gru")
class CustomGRU(keras.layers.Layer):
  """Gated Recurrent Unit layer built from standard TensorFlow operations.

  Inputs have shape (batch, timesteps, features). The output is the last
  hidden state, shape (batch, units), or the full hidden state sequence,
  shape (batch, timesteps, units), when return_sequences=True. When
  return_state=True the layer returns [output, final_state].

  The layer is called as layer(inputs, initial_state=None, training=None).
  """

  def __init__(
    self,
    units,
    activation="tanh",
    recurrent_activation="sigmoid",
    use_bias=True,
    kernel_initializer="glorot_uniform",
    recurrent_initializer="orthogonal",
    bias_initializer="zeros",
    dropout=0.0,
    recurrent_dropout=0.0,
    return_sequences=False,
    return_state=False,
    stateful=False,
    reset_after=True,
    fused=False,
    **kwargs,
  ):
    super().__init__(**kwargs)
    if units <= 0:
      raise ValueError(f"units must be a positive integer, got {units}")
    self.units = int(units)
    self.activation = keras.activations.get(activation)
    self.recurrent_activation = keras.activations.get(recurrent_activation)
    self.use_bias = use_bias
    self.kernel_initializer = keras.initializers.get(kernel_initializer)
    self.recurrent_initializer = keras.initializers.get(recurrent_initializer)
    self.bias_initializer = keras.initializers.get(bias_initializer)
    # Clamp the dropout rates to [0, 1], as keras.layers.GRU does.
    self.dropout = min(1.0, max(0.0, dropout))
    self.recurrent_dropout = min(1.0, max(0.0, recurrent_dropout))
    self.return_sequences = return_sequences
    self.return_state = return_state
    self.stateful = stateful
    self.reset_after = reset_after
    self.fused = fused
    self.input_spec = keras.layers.InputSpec(ndim=3)
    # _gru_sequence() without a recurrent dropout mask, wrapped as the
    # fusable "tflm.gru" op when fused.
    self._gru_sequence_fn = self._fuse_if_enabled(
      self._gru_sequence_without_dropout
    )

  def build(self, input_shape):
    input_dim = input_shape[-1]
    self.kernel = self.add_weight(
      name="kernel",
      shape=(input_dim, 3 * self.units),
      initializer=self.kernel_initializer,
      trainable=True,
    )
    self.recurrent_kernel = self.add_weight(
      name="recurrent_kernel",
      shape=(self.units, 3 * self.units),
      initializer=self.recurrent_initializer,
      trainable=True,
    )
    if self.use_bias:
      if self.reset_after:
        bias_shape = (2, 3 * self.units)
      else:
        bias_shape = (3 * self.units,)
      self.bias = self.add_weight(
        name="bias",
        shape=bias_shape,
        initializer=self.bias_initializer,
        trainable=True,
      )
    else:
      self.bias = None
    if self.stateful:
      batch_size = input_shape[0]
      if batch_size is None:
        raise ValueError(
          "A stateful CustomGRU needs a fixed batch size, e.g. "
          "keras.Input(shape=..., batch_size=...)."
        )
      # The hidden state carried from one batch to the next. It is layer
      # state, not a weight, so it is not trainable.
      self.hidden_state = self.add_weight(
        name="hidden_state",
        shape=(batch_size, self.units),
        initializer="zeros",
        trainable=False,
      )
    self.built = True

  def _step(self, x_t, h_tm1, recurrent_kernel, recurrent_bias, rec_dp_mask):
    """Computes one GRU time step.

    Args:
      x_t: input projection for this step, x @ kernel + input bias, with
        shape (batch, 3 * units) and gate order [z, r, h].
      h_tm1: hidden state from the previous step, shape (batch, units).
      recurrent_kernel: recurrent weights, shape (units, 3 * units).
      recurrent_bias: recurrent bias, shape (3 * units,), or None.
      rec_dp_mask: recurrent dropout mask, shape (batch, units), or None.

    Returns:
      The new hidden state, shape (batch, units).
    """
    h_rec = h_tm1 if rec_dp_mask is None else h_tm1 * rec_dp_mask
    x_z, x_r, x_h = tf.split(x_t, 3, axis=-1)

    if self.reset_after:
      # The reset gate is applied after the recurrent matmul.
      rec = tf.matmul(h_rec, recurrent_kernel)
      if recurrent_bias is not None:
        rec = rec + recurrent_bias
      rec_z, rec_r, rec_h = tf.split(rec, 3, axis=-1)
      z = self.recurrent_activation(x_z + rec_z)
      r = self.recurrent_activation(x_r + rec_r)
      hh = self.activation(x_h + r * rec_h)
    else:
      # The reset gate is applied to the hidden state before the matmul.
      rec_zr = tf.matmul(h_rec, recurrent_kernel[:, : 2 * self.units])
      rec_z, rec_r = tf.split(rec_zr, 2, axis=-1)
      z = self.recurrent_activation(x_z + rec_z)
      r = self.recurrent_activation(x_r + rec_r)
      rec_h = tf.matmul(r * h_rec, recurrent_kernel[:, 2 * self.units :])
      hh = self.activation(x_h + rec_h)

    return z * h_tm1 + (1.0 - z) * hh

  def _fuse_if_enabled(self, gru_sequence_fn):
    """Wraps gru_sequence_fn as the fusable "tflm.gru" op when self.fused.

    Called once, from __init__(), with the bound method
    self._gru_sequence_without_dropout; the result is stored as
    self._gru_sequence_fn, which call() uses whenever there is no recurrent
    dropout mask. Each layer gets its own wrapped function, so fused and
    unfused layers, and fused layers with different settings, can be mixed.

    The layer settings that the "tflm.gru" kernels cannot tell from the
    operation's tensors are attributes of the operation. The TFLite converter
    stores every attribute but tfl_fusable_op in the operation's custom
    options, a flexbuffer map with the attribute names as its keys. The TFLM
    kernel reads the options by their position in the alphabetical order of the
    names, so it must be updated if an attribute is added or renamed.

    Raises:
      ValueError: an activation is not one that the kernels support.
    """
    if not self.fused:
      return gru_sequence_fn
    activation = self._fused_activation("activation")
    recurrent_activation = self._fused_activation("recurrent_activation")
    reset_after = "true" if self.reset_after else "false"
    return tf.function(
      experimental_implements=(
        'name: "tflm.gru" '
        'attr {key: "tfl_fusable_op" value { b: true } } '
        f'attr {{key: "activation" value {{ i: {activation} }} }} '
        'attr {key: "recurrent_activation" '
        f"value {{ i: {recurrent_activation} }} }} "
        f'attr {{key: "reset_after" value {{ b: {reset_after} }} }}'
      )
    )(gru_sequence_fn)

  def _fused_activation(self, name):
    """Returns the _FUSED_ACTIVATIONS value of the activation attribute name."""
    activation = getattr(self, name)
    if activation not in _FUSED_ACTIVATIONS:
      supported = ", ".join(sorted(f.__name__ for f in _FUSED_ACTIVATIONS))
      raise ValueError(
        f"CustomGRU with fused=True supports only these activations: "
        f"{supported}; got {name}={keras.activations.serialize(activation)}"
      )
    return _FUSED_ACTIVATIONS[activation]

  def _gru_sequence_without_dropout(
    self, inputs, h0, kernel, recurrent_kernel, input_bias, recurrent_bias
  ):
    """Calls _gru_sequence() with no recurrent dropout mask.

    This is the function wrapped as the fusable "tflm.gru" operation, so its
    six arguments are the operation's six inputs. Every argument of that
    function must be a tensor (None is not allowed), which is why the mask is
    left out of the signature rather than passed as None.
    """
    return self._gru_sequence(
      inputs, h0, kernel, recurrent_kernel, input_bias, recurrent_bias
    )

  def _gru_sequence(
    self,
    inputs,
    h0,
    kernel,
    recurrent_kernel,
    input_bias,
    recurrent_bias,
    rec_dp_mask=None,
  ):
    """Runs the GRU over all time steps of inputs.

    Holds all of the layer's computation that involves the time steps and the
    loop over them, so that it can be wrapped as the "tflm.gru" fusable
    operation (see _fuse_if_enabled()). All weights arrive as tensor
    arguments; nothing here reads the layer's variables.

    Args:
      inputs: input sequences, shape (batch, timesteps, input_dim), with any
        input dropout already applied.
      h0: initial hidden state, shape (batch, units).
      kernel: input weights, shape (input_dim, 3 * units).
      recurrent_kernel: recurrent weights, shape (units, 3 * units).
      input_bias: input bias, shape (3 * units,), or None.
      recurrent_bias: recurrent bias, shape (3 * units,), or None.
      rec_dp_mask: recurrent dropout mask, shape (batch, units), or None.
        Only given when training with recurrent dropout, and never to the
        fused function.

    Returns:
      The hidden state sequence, shape (batch, timesteps, units), when
      return_sequences=True, else the last hidden state, shape (batch, units).
    """
    # Project the inputs for all time steps at once, then make the result
    # time-major: (timesteps, batch, 3 * units).
    x_proj = tf.matmul(inputs, kernel)
    if input_bias is not None:
      x_proj = x_proj + input_bias
    x_proj = tf.transpose(x_proj, [1, 0, 2])
    timesteps = tf.shape(x_proj)[0]

    def step(t, h_tm1):
      return self._step(
        x_proj[t], h_tm1, recurrent_kernel, recurrent_bias, rec_dp_mask
      )

    if self.return_sequences:
      # A declared element shape lets the TFLite converter lower the
      # TensorArray to builtin TFLite operations when the batch size is fixed.
      outputs_ta = tf.TensorArray(
        inputs.dtype, size=timesteps, element_shape=h0.shape
      )

      def body(t, h_tm1, ta):
        h = step(t, h_tm1)
        return t + 1, h, ta.write(t, h)

      _, _, outputs_ta = tf.while_loop(
        lambda t, h, ta: t < timesteps,
        body,
        (tf.constant(0), h0, outputs_ta),
      )
      # Back to batch-major: (batch, timesteps, units).
      output = tf.transpose(outputs_ta.stack(), [1, 0, 2])
      # The TensorArray's size is the dynamic timesteps tensor, so the
      # stacked output loses its static time dimension. Restore the static
      # shape from inputs and h0, so the converted model stores the output of a
      # fused "tflm.gru" operation as (batch, timesteps, units), not with an
      # unknown time dimension: TFLM sizes tensors from the model and cannot
      # resize them. tf.ensure_shape() is used rather than set_shape()
      # because it adds an operation whose result type the TFLite converter
      # sees; set_shape() only changes the shape known to Python.
      output = tf.ensure_shape(
        output, [inputs.shape[0], inputs.shape[1], h0.shape[-1]]
      )
    else:
      _, output = tf.while_loop(
        lambda t, h: t < timesteps,
        lambda t, h: (t + 1, step(t, h)),
        (tf.constant(0), h0),
      )

    return output

  def call(self, inputs, initial_state=None, training=None):
    inputs = tf.convert_to_tensor(inputs)
    dtype = inputs.dtype
    batch_size = tf.shape(inputs)[0]

    # Initial hidden state: an explicit initial_state wins, then the carried
    # state of a stateful layer, then zeros.
    if initial_state is not None:
      if isinstance(initial_state, (list, tuple)):
        initial_state = initial_state[0]
      h0 = tf.cast(initial_state, dtype)
    elif self.stateful:
      h0 = tf.cast(tf.convert_to_tensor(self.hidden_state), dtype)
    else:
      h0 = tf.zeros([batch_size, self.units], dtype=dtype)

    # Dropout masks are drawn once per call and reused at every time step.
    if training and 0.0 < self.dropout < 1.0:
      dp_mask = tf.nn.dropout(tf.ones_like(inputs[:, 0, :]), rate=self.dropout)
      inputs = inputs * tf.expand_dims(dp_mask, axis=1)
    rec_dp_mask = None
    if training and 0.0 < self.recurrent_dropout < 1.0:
      rec_dp_mask = tf.nn.dropout(tf.ones_like(h0), rate=self.recurrent_dropout)

    kernel = tf.cast(tf.convert_to_tensor(self.kernel), dtype)
    recurrent_kernel = tf.cast(
      tf.convert_to_tensor(self.recurrent_kernel), dtype
    )
    input_bias = None
    recurrent_bias = None
    if self.use_bias:
      bias = tf.cast(tf.convert_to_tensor(self.bias), dtype)
      if self.reset_after:
        input_bias, recurrent_bias = bias[0], bias[1]
      else:
        input_bias = bias

    if rec_dp_mask is not None:
      # Training with recurrent dropout: the mask is applied at every time
      # step, so it must reach the loop. Run the unwrapped _gru_sequence(),
      # which the fused "tflm.gru" operation never sees.
      output = self._gru_sequence(
        inputs,
        h0,
        kernel,
        recurrent_kernel,
        input_bias,
        recurrent_bias,
        rec_dp_mask,
      )
    else:
      if self.fused:
        # Every argument of the fusable "tflm.gru" function must be a
        # tensor, so missing biases are replaced by zeros. This keeps the
        # fused operation's inputs the same in every configuration.
        bias_shape = [3 * self.units]
        if input_bias is None:
          input_bias = tf.zeros(bias_shape, dtype=dtype)
        if recurrent_bias is None:
          recurrent_bias = tf.zeros(bias_shape, dtype=dtype)
      output = self._gru_sequence_fn(
        inputs,
        h0,
        kernel,
        recurrent_kernel,
        input_bias,
        recurrent_bias,
      )

    # The last hidden state is the last time step of the output, or all of it. A
    # model that does not use it gets no operation for it: the TFLite converter
    # removes the slice.
    h_last = output[:, -1, :] if self.return_sequences else output

    if self.stateful:
      self.hidden_state.assign(tf.cast(h_last, self.hidden_state.dtype))

    if self.return_state:
      return [output, h_last]
    return output

  def compute_output_shape(self, input_shape):
    batch_size = input_shape[0]
    state_shape = (batch_size, self.units)
    if self.return_sequences:
      output_shape = (batch_size, input_shape[1], self.units)
    else:
      output_shape = state_shape
    if self.return_state:
      return [output_shape, state_shape]
    return output_shape

  def reset_state(self):
    """Resets the carried hidden state of a stateful layer to zeros."""
    if self.stateful and self.built:
      self.hidden_state.assign(tf.zeros_like(self.hidden_state))

  def reset_states(self):
    """Alias for reset_state(), the Keras 2 name."""
    self.reset_state()

  def get_config(self):
    config = super().get_config()
    config.update(
      {
        "units": self.units,
        "activation": keras.activations.serialize(self.activation),
        "recurrent_activation": keras.activations.serialize(
          self.recurrent_activation
        ),
        "use_bias": self.use_bias,
        "kernel_initializer": keras.initializers.serialize(
          self.kernel_initializer
        ),
        "recurrent_initializer": keras.initializers.serialize(
          self.recurrent_initializer
        ),
        "bias_initializer": keras.initializers.serialize(self.bias_initializer),
        "dropout": self.dropout,
        "recurrent_dropout": self.recurrent_dropout,
        "return_sequences": self.return_sequences,
        "return_state": self.return_state,
        "stateful": self.stateful,
        "reset_after": self.reset_after,
        "fused": self.fused,
      }
    )
    return config
```

</details>

### gru_helper.h

`tensorflow/lite/micro/kernels/gru_helper.h`

The interface of the computation that both kernels share.

<details>
<summary>Show the code</summary>

```cpp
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
```

</details>

### gru_helper.cc

`tensorflow/lite/micro/kernels/gru_helper.cc`

The float32 and int8 computation that both kernels share.

<details>
<summary>Show the code</summary>

```cpp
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
```

</details>

### gru.cc (TFLM kernel)

`tensorflow/lite/micro/kernels/gru.cc`

The TFLM kernel.

<details>
<summary>Show the code</summary>

```cpp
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
// Output:
//   0 output:           (batch_size, time_steps, units) when the layer returns
//                       sequences, else (batch_size, units)
// The final hidden state is not a separate output, because it is the last time
// step of the output, or all of it. Models converted when it was one have two
// outputs and are rejected: they must be converted again.
//
// Custom options, a flexbuffer map made by the TFLite converter from the
// attributes that CustomGRU gives the operation:
//   activation:           TfLiteFusedActivation value (int)
//   recurrent_activation: TfLiteFusedActivation value (int)
//   reset_after:          bool
// The activations can be linear (kTfLiteActNone), relu, tanh or sigmoid.
//
// return_sequences is taken from the rank of the output. TFLM cannot resize
// tensors, so the output shape in the model must be static and match the input
// shapes.
//
// Types: either every tensor is float32, or they are int8 with int32 biases. An
// int8 layer must have the quantization that gru_helper.h describes:
//   - one scale and zero point per tensor; there is no per-channel quantization
//   - initial state and output: the same scale and zero point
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
constexpr int kGruNumOutputs = 1;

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
                              const TfLiteTensor* output,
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

  // The hidden state of one time step is copied to the output, and is the input
  // of the next time step, without being rescaled.
  if (!IsPerTensorQuantized(output) ||
      output->params.scale != state->params.scale ||
      output->params.zero_point != state->params.zero_point) {
    MicroPrintf(
        "GRU output must have the same quantization as the initial state");
    return kTfLiteError;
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
                          const TfLiteTensor* output, GruParams* params) {
  for (int i = 0; i < kGruNumInputs; ++i) {
    TF_LITE_ENSURE(context, inputs[i] != nullptr);
  }
  TF_LITE_ENSURE(context, output != nullptr);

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
  TF_LITE_ENSURE_TYPES_EQ(context, output->type, type);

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

  // The layer returns the whole sequence when the output has a time dimension.
  // The output is written in full, so its shape in the model must be the actual
  // shape: a dimension the converter left unknown (stored as 1) would leave the
  // output buffer too small.
  const bool return_sequences = NumDimensions(output) == 3;
  const int sequence_dims[] = {batch_size, time_steps, units};
  const bool output_ok = return_sequences ? HasDims(output, 3, sequence_dims)
                                          : HasDims(output, 2, state_dims);
  if (!output_ok) {
    MicroPrintf(
        "GRU output must have the static shape (%d, %d, %d) or "
        "(%d, %d)",
        batch_size, time_steps, units, batch_size, units);
    return kTfLiteError;
  }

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
  TfLiteTensor* output =
      micro_context->AllocateTempOutputTensor(node, kGruOutputTensor);

  TfLiteStatus status = SetGruParams(context, inputs, output, &data->params);
  if (status == kTfLiteOk) {
    size_t scratch_size;
    if (inputs[kGruInputTensor]->type == kTfLiteInt8) {
      status =
          SetGruInt8Params(inputs, output, data->params, &data->int8_params);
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
  if (output != nullptr) {
    micro_context->DeallocateTempTfLiteTensor(output);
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
                  static_cast<int32_t*>(scratch));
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
```

</details>

### gru.cc (LiteRT plugin kernel)

`python/tflite_micro/tflm/lite/kernels/gru.cc`

The LiteRT plugin kernel.

<details>
<summary>Show the code</summary>

```cpp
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
// Output:
//   0 output:           (batch_size, time_steps, units) when the layer returns
//                       sequences, else (batch_size, units)
// The final hidden state is not a separate output, because it is the last time
// step of the output, or all of it. Models converted when it was one have two
// outputs and are rejected: they must be converted again.
//
// Custom options, a flexbuffer map made by the TFLite converter from the
// attributes that CustomGRU gives the operation:
//   activation:           TfLiteFusedActivation value (int)
//   recurrent_activation: TfLiteFusedActivation value (int)
//   reset_after:          bool
// The activations can be linear (kTfLiteActNone), relu, tanh or sigmoid.
//
// return_sequences is taken from the rank of the output.
//
// Types: either every tensor is float32, or they are int8 with int32 biases. An
// int8 layer must have the quantization that gru_helper.h describes:
//   - one scale and zero point per tensor; there is no per-channel quantization
//   - initial state and output: the same scale and zero point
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
constexpr int kNumOutputs = 1;

struct OpData {
  micro::GruParams params = {};
  // Only set, in Prepare(), when the layer is int8.
  micro::GruInt8Params int8_params = {};
  // GruSequence() scratch buffers, sized in Prepare(). Only the one for the
  // type of the layer is used.
  std::vector<float> scratch;
  std::vector<int32_t> int8_scratch;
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
                           const TfLiteOpaqueTensor* output,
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

  // The hidden state of one time step is copied to the output, and is the input
  // of the next time step, without being rescaled.
  const TfLiteQuantizationParams output_params =
      TfLiteOpaqueTensorGetQuantizationParams(output);
  if (!IsPerTensorQuantized(output) || output_params.scale != state.scale ||
      output_params.zero_point != state.zero_point) {
    TF_LITE_OPAQUE_KERNEL_LOG(context,
                              "tflm.gru output must have the same "
                              "quantization as the initial state");
    return kTfLiteError;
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
  TfLiteOpaqueTensor* output =
      TfLiteOpaqueNodeGetOutput(context, node, kOutputTensor);
  TF_LITE_OPAQUE_ENSURE(context, output != nullptr);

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
  TF_LITE_OPAQUE_ENSURE_EQ(context, TfLiteOpaqueTensorType(output), type);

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

  // The layer returns the whole sequence when the output has a time dimension.
  const int output_num_dims = TfLiteOpaqueTensorNumDims(output);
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
        SetInt8Params(context, inputs, output, params, &data->int8_params));
    // The size in bytes may not be a multiple of the vector's type, so round it
    // up.
    data->int8_scratch.resize((micro::GruSequenceInt8ScratchBufferSize(params) +
                               sizeof(int32_t) - 1) /
                              sizeof(int32_t));
  } else {
    data->scratch.resize(micro::GruSequenceScratchBufferSize(params) /
                         sizeof(float));
  }

  // Set the output shape; the converter can leave its time dimension unknown.
  const int sequence_dims[] = {batch_size, time_steps, units};
  const int state_dims[] = {batch_size, units};
  if (return_sequences) {
    TF_LITE_ENSURE_STATUS(ResizeTensor(context, output, 3, sequence_dims));
  } else {
    TF_LITE_ENSURE_STATUS(ResizeTensor(context, output, 2, state_dims));
  }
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
```

</details>

### misc_utils.cc

`python/tflite_micro/tflm/lite/kernels/misc_utils.cc`

The LiteRT functions that the plugin has to define itself.

<details>
<summary>Show the code</summary>

```cpp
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

// Definitions of the LiteRT functions that the kernels need but that no
// LiteRT library exports. The declarations are LiteRT's own, from
// tflite/mutable_op_resolver.h.
//
// These work on a tflite::MutableOpResolver made by the LiteRT runtime, so
// they must do exactly what the runtime's own versions do, and the headers in
// third_party/litert_c_headers must be from the LiteRT version that runs.

#include <stddef.h>

#include <initializer_list>

#include "tflite/core/c/common.h"
#include "tflite/mutable_op_resolver.h"
#include "tflite/schema/schema_generated.h"
#include "tflite/util.h"

namespace tflite {

// Hashes the keys of the resolver's custom operator map, so the result must be
// the same as the runtime's, which looks the operators up.
size_t CombineHashes(std::initializer_list<size_t> hashes) {
  size_t result = 0;
  for (size_t hash : hashes) {
    result ^= hash + 0x9e3779b97f4a7800ULL + (result << 10) + (result >> 4);
  }
  return result;
}

void MutableOpResolver::AddCustom(const char* name,
                                  const TfLiteRegistration* registration,
                                  int version) {
  TfLiteRegistration new_registration = *registration;
  new_registration.builtin_code = BuiltinOperator_CUSTOM;
  new_registration.custom_name = name;
  new_registration.version = version;
  custom_ops_[{name, version}] = new_registration;
  may_directly_contain_user_defined_ops_ = true;
}

}  // namespace tflite
```

</details>

### build_test_models.py

`python/tflite_micro/tflm/ops/build_test_models.py`

Builds the int8 test models. It also contains `quantize_gru_model()`.

<details>
<summary>Show the code</summary>

```python
# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Builds int8 quantized "tflm.gru" models, for testing and for the notebook.

Most of this file builds the models that gru_quant_test.py runs. Each model is a
TFLite flatbuffer with a single operation, "tflm.gru", in the int8 format that
the TFLM kernel (tensorflow/lite/micro/kernels/gru.cc) and the LiteRT plugin
kernel (python/tflite_micro/tflm/lite/kernels/gru.cc) support. There are two
sets:
  - build_quantized_models(): valid models, one for every combination of the
    GRU settings, with inputs to run them on and the outputs to expect.
  - build_unsupported_models(): copies of one valid model, each with one
    change to a type, scale or zero point that the kernels must refuse.

Why the models are not quantized by the TFLite converter: to choose the
scales, the converter's int8 quantization first runs the float32 model on
sample data. It does that with its own interpreter, which has no "tflm.gru"
kernel, so it fails with "unresolved custom ops". Instead, each model is built
in three steps:
  1. A Keras model with one fused CustomGRU layer (gru.py) is converted to a
     float32 TFLite model with tf.lite.TFLiteConverter.
  2. keras.layers.GRU, with the same weights, runs on the sample inputs. The
     smallest and largest hidden state it computes give the range that the
     int8 hidden states must cover. It is also the independent reference for
     the outputs to expect, as none of its code is shared with CustomGRU or
     with the kernels.
  3. quantize_gru_model() edits the float32 TFLite model with TFLM's model
     editor (tensorflow/lite/micro/tools/model_editor.py), giving every tensor
     its int8 or int32 type, scale, zero point and data.

Everything random comes from fixed seeds, so every run builds the same models.

Steps 2 and 3 are separate functions, gru_layer_states() and
quantize_gru_model(), which also work for models with several GRU layers.
gru-notebook.py, next to this file, uses them to quantize its own trained
models, as well as building the test models.
"""

import contextlib
import dataclasses
import io

import keras
import numpy as np
import tensorflow as tf
from tflite_micro.python.tflite_micro.tflm.ops.gru import CustomGRU
from tflite_micro.tensorflow.lite.micro.python import (
  schema_py_generated as tflite,
)
from tflite_micro.tensorflow.lite.micro.tools import model_editor

# Seeds of the sample inputs and of the initial weights.
_INPUT_SEED = 0
_WEIGHT_SEED = 1

# Shape of the models' input: (batch, timesteps, features). The four sizes,
# with _NUM_UNITS, are all different, so mixing up two dimensions cannot go
# unnoticed. With 20 steps, an error that builds up from step to step shows.
_INPUT_SHAPE = (2, 20, 8)
_NUM_UNITS = 16

# The activations that the "tflm.gru" kernels support, used for both the
# activation and the recurrent activation.
_ACTIVATIONS = ("linear", "relu", "sigmoid", "tanh")

# Factor for the kernel and recurrent kernel of models that use linear or
# relu. Those activations do not limit the hidden state, which with full-size
# weights can grow at every step, until the int8 scale that covers it is too
# coarse for a useful comparison.
_UNLIMITED_ACTIVATION_WEIGHT_FACTOR = 0.35

# The biases are drawn uniformly from [-_MAX_BIAS, _MAX_BIAS]. The Keras
# default, all zeros, would hide errors in how the kernels use them.
_MAX_BIAS = 0.3

# The tensors of a "tflm.gru" operation: its six inputs, then its output.
_GRU_TENSOR_NAMES = (
  "input",
  "initial state",
  "kernel",
  "recurrent kernel",
  "input bias",
  "recurrent bias",
  "output",
)


@dataclasses.dataclass(frozen=True)
class QuantizedModel:
  """A valid int8 model, with inputs and the outputs to expect for them.

  Attributes:
    activation, recurrent_activation, reset_after, return_sequences: the GRU
      settings, as for keras.layers.GRU.
    tflite_model: the TFLite flatbuffer, as bytes. Its input and output are
      int8.
    inputs: float32 sample inputs, shape _INPUT_SHAPE, to be quantized with
      the scale and zero point of the model's input.
    expected_outputs: the float32 outputs of keras.layers.GRU for inputs, with
      the same settings and the weights before quantization.
  """

  activation: str
  recurrent_activation: str
  reset_after: bool
  return_sequences: bool
  tflite_model: bytes
  inputs: np.ndarray
  expected_outputs: np.ndarray


@dataclasses.dataclass(frozen=True)
class UnsupportedModel:
  """An int8 model that the kernels must refuse.

  Attributes:
    tensor_name: the changed tensor, one of _GRU_TENSOR_NAMES.
    change: what was changed, for printing.
    tflite_model: the TFLite flatbuffer, as bytes.
  """

  tensor_name: str
  change: str
  tflite_model: bytes


def build_quantized_models():
  """Builds one valid int8 model for every combination of GRU settings.

  The combinations are all pairs of _ACTIVATIONS, with reset_after and
  return_sequences each True and False: 64 models. All run on the same inputs.

  Returns:
    A list of QuantizedModel.
  """
  return [
    _build_quantized_model(
      activation, recurrent_activation, reset_after, return_sequences
    )
    for reset_after in (True, False)
    for return_sequences in (True, False)
    for activation in _ACTIVATIONS
    for recurrent_activation in _ACTIVATIONS
  ]


def build_unsupported_models():
  """Builds the int8 models that the kernels must refuse.

  Each is a copy of one valid model (the keras.layers.GRU default settings,
  with return_sequences=True) with a single change. The kernels rely on the
  rules that these changes break, so a kernel that accepted one of the models
  would compute wrong results without any error:
    - "scale x 1.01" and "zero point - 1": the initial state and the output
      must have the same scale and zero point, because the kernels copy hidden
      states between them. The scale of a bias must be the product of the
      scales of the two tensors it is added to the product of. 1% is far more
      than the rounding errors the kernels must tolerate.
    - "zero point 1": the kernels ignore the zero points of the weights and
      biases, so they must be 0.
    - "per-channel": the kernels use one scale for each tensor.
    - "no quantization": an int8 or int32 tensor without scale.
    - "int16": a type that is not supported for that tensor. Constant data is
      converted too, so that its size still fits the tensor's shape. LiteRT
      would otherwise refuse the model itself, before asking the kernel.
    - "scale x 1e4": an input scale so large that the input projection does
      not fit the kernels' fixed-point formats. The input bias scale is
      changed to match, so that this is the only thing wrong.

  Returns:
    A list of UnsupportedModel.
  """
  valid_model = _build_quantized_model(
    "tanh", "sigmoid", reset_after=True, return_sequences=True
  ).tflite_model

  def multiply_scale(tensor, factor):
    tensor.quantization.scales = [factor * tensor.quantization.scales[0]]

  def decrease_zero_point(tensor):
    tensor.quantization.zero_points = [tensor.quantization.zero_points[0] - 1]

  def set_zero_point_1(tensor):
    tensor.quantization.zero_points = [1]

  def make_per_channel(tensor):
    # The same scale for every channel, so only the format is unsupported.
    num_channels = tensor.shape[-1]
    tensor.quantization = model_editor.Quantization(
      scales=tensor.quantization.scales * num_channels,
      zero_points=tensor.quantization.zero_points * num_channels,
      axis=len(tensor.shape) - 1,
    )

  def remove_quantization(tensor):
    # Empty lists, because the editor keeps the scales that a tensor was read
    # with when its quantization is None.
    tensor.quantization = model_editor.Quantization(scales=[], zero_points=[])

  def make_int16(tensor):
    # Only constant tensors have data. The buffer of the others is empty.
    values = tensor.array if tensor.buffer else None
    tensor.dtype = tflite.TensorType.INT16
    if values is not None:
      tensor.array = values.astype(np.int16)

  # (description, function that changes a tensor, the tensors to change)
  changes = (
    (
      "scale x 1.01",
      lambda tensor: multiply_scale(tensor, 1.01),
      ("initial state", "input bias", "recurrent bias", "output"),
    ),
    (
      "zero point - 1",
      decrease_zero_point,
      ("initial state", "output"),
    ),
    (
      "zero point 1",
      set_zero_point_1,
      ("kernel", "recurrent kernel", "input bias", "recurrent bias"),
    ),
    ("per-channel", make_per_channel, _GRU_TENSOR_NAMES),
    ("no quantization", remove_quantization, _GRU_TENSOR_NAMES),
    ("int16", make_int16, _GRU_TENSOR_NAMES),
  )

  models = []
  for change, change_tensor, tensor_names in changes:
    for tensor_name in tensor_names:
      model = model_editor.read(valid_model)
      change_tensor(_gru_tensors(model)[0][tensor_name])
      models.append(UnsupportedModel(tensor_name, change, bytes(model.build())))

  model = model_editor.read(valid_model)
  tensors = _gru_tensors(model)[0]
  multiply_scale(tensors["input"], 1e4)
  multiply_scale(tensors["input bias"], 1e4)
  models.append(UnsupportedModel("input", "scale x 1e4", bytes(model.build())))
  return models


def gru_layer_states(model, inputs):
  """Computes every hidden state of a model's GRU layers.

  Runs each layer as a keras.layers.GRU with the same settings and weights that
  returns every hidden state, even if the layer itself returns only the last,
  because the int8 scale of the hidden states must cover them all.

  Args:
    model: a keras.Model of GRU layers (CustomGRU or keras.layers.GRU), each
      with the output of the layer before it as its input. The hidden states
      start from zero, so stateful layers are not supported.
    inputs: float32 inputs, shape (batch, timesteps, features). The batch size
      does not have to be the model's.

  Returns:
    A list with one float32 array for each GRU layer, in order, of shape (batch,
    timesteps, units).
  """
  layer_states = []
  for layer in model.layers:
    if isinstance(layer, keras.layers.InputLayer):
      continue
    states_layer = keras.layers.GRU(
      units=layer.units,
      activation=layer.activation,
      recurrent_activation=layer.recurrent_activation,
      use_bias=layer.use_bias,
      reset_after=layer.reset_after,
      return_sequences=True,
    )
    states_layer.build(inputs.shape)
    states_layer.set_weights(layer.get_weights())
    inputs = keras.ops.convert_to_numpy(states_layer(inputs))
    layer_states.append(inputs)
  return layer_states


def quantize_gru_model(float_model, input_range, state_ranges):
  """Converts a float32 model of "tflm.gru" operations to int8.

  Rewrites the seven tensors of each operation in the format that the kernels
  support:
    - input: int8. For the first operation, with the scale and zero point that
      cover input_range. For the others it is the output of the operation
      before, so it already has a scale and zero point.
    - initial state and output: int8, both with the same scale and zero point,
      which cover the operation's state range.
    - kernel and recurrent kernel: int8, zero point 0, each with the smallest
      scale at which its largest weight fits in [-127, 127].
    - input bias: int32, zero point 0, scale = input scale * kernel scale.
    - recurrent bias: int32, zero point 0, scale = state scale * recurrent
      kernel scale.
  The input and output of the whole model become int8 as well: no QUANTIZE or
  DEQUANTIZE operations are added.

  Args:
    float_model: the TFLite flatbuffer, as bytes. All its operations must be
      "tflm.gru", with constant weights, biases and initial state, and each
      must have the output of the operation before as its input.
    input_range: (smallest, largest) input value.
    state_ranges: a list with the (smallest, largest) hidden state value of
      each operation, in order. gru_layer_states() computes the hidden states.

  Returns:
    The int8 TFLite flatbuffer, as bytes.

  Raises:
    ValueError: float_model is not such a model, or state_ranges does not have
      one range for each of its operations.
  """
  model = model_editor.read(float_model)
  operators = _gru_operators(model)
  if len(operators) != len(state_ranges):
    raise ValueError(
      f"The model has {len(operators)} tflm.gru operations, but there are "
      f"{len(state_ranges)} state ranges"
    )
  (layer_input,) = model.subgraphs[0].inputs
  input_scale, input_zero_point = _asymmetric_int8_quantization(*input_range)
  for operator, state_range in zip(operators, state_ranges, strict=True):
    if operator.inputs[0] is not layer_input:
      raise ValueError("The tflm.gru operations must follow each other")
    _separate_shared_constants(operator, operators)
    # The hidden states of this operation are the input of the next.
    input_scale, input_zero_point = _quantize_gru_operator(
      operator, input_scale, input_zero_point, state_range
    )
    layer_input = operator.outputs[0]
  # Leave the float32 weights out of the int8 model.
  model_editor.prune_buffers(model)
  return bytes(model.build())


def _separate_shared_constants(operator, operators):
  """Gives an operation its own copy of constants that others use too.

  The converter stores equal constants once. The initial states of stacked
  layers, all zeros, are therefore usually one tensor, but each operation needs
  it with its own scale. The last operation to be separated is by then the only
  user of the original tensor, and keeps it.

  Args:
    operator: the model_editor.Operator whose inputs to separate. Its first
      input is not constant and is left alone.
    operators: all operations of the model.
  """
  for i, tensor in enumerate(operator.inputs[1:], start=1):
    num_uses = sum(
      used is tensor for other in operators for used in other.inputs
    )
    if num_uses > 1:
      # A new tensor is added after the existing ones when the model is built,
      # so the numbers of those do not change. The model's signature refers to
      # its input and output by number.
      operator.inputs[i] = tensor.copy(f"{tensor.name}/{operator.index}_{i}")


def _quantize_gru_operator(
  operator, input_scale, input_zero_point, state_range
):
  """Rewrites the tensors of one "tflm.gru" operation as int8 and int32.

  Args:
    operator: the model_editor.Operator. No other operation may use its
      constant inputs.
    input_scale, input_zero_point: the int8 quantization of its input.
    state_range: (smallest, largest) hidden state value.

  Returns:
    The (scale, zero point) of its hidden states.
  """
  tensors = _operator_tensors(operator)
  # Read all constants before changing any, as tensors may share a buffer.
  constants = {
    name: tensors[name].array
    for name in (
      "initial state",
      "kernel",
      "recurrent kernel",
      "input bias",
      "recurrent bias",
    )
  }

  state_scale, state_zero_point = _asymmetric_int8_quantization(*state_range)
  kernel_scale = _symmetric_int8_scale(constants["kernel"])
  recurrent_kernel_scale = _symmetric_int8_scale(constants["recurrent kernel"])

  int8 = tflite.TensorType.INT8
  int32 = tflite.TensorType.INT32
  formats = {
    "input": (int8, input_scale, input_zero_point),
    "initial state": (int8, state_scale, state_zero_point),
    "kernel": (int8, kernel_scale, 0),
    "recurrent kernel": (int8, recurrent_kernel_scale, 0),
    "input bias": (int32, input_scale * kernel_scale, 0),
    "recurrent bias": (int32, state_scale * recurrent_kernel_scale, 0),
    "output": (int8, state_scale, state_zero_point),
  }
  for name, (dtype, scale, zero_point) in formats.items():
    tensor = tensors[name]
    tensor.dtype = dtype
    tensor.quantization = model_editor.Quantization(float(scale), zero_point)
    if name in constants:
      limits = np.iinfo(tensor.numpy_dtype)
      values = np.round(constants[name] / scale) + zero_point
      values = np.clip(values, limits.min, limits.max)
      # A new buffer, as the float32 one may be shared with another tensor.
      tensor.buffer = model_editor.Buffer(
        values.astype(tensor.numpy_dtype).tobytes()
      )
  return state_scale, state_zero_point


def _build_quantized_model(
  activation, recurrent_activation, reset_after, return_sequences
):
  """Builds the QuantizedModel with the given GRU settings.

  Follows the three steps of the module docstring. The weights are drawn as
  the GRU layers draw them by default (Glorot uniform kernel, orthogonal
  recurrent kernel), and scaled down for linear and relu; the biases are
  uniform.
  """
  settings = {
    "units": _NUM_UNITS,
    "activation": activation,
    "recurrent_activation": recurrent_activation,
    "reset_after": reset_after,
  }
  layer = CustomGRU(
    **settings,
    kernel_initializer=keras.initializers.GlorotUniform(seed=_WEIGHT_SEED),
    recurrent_initializer=keras.initializers.Orthogonal(seed=_WEIGHT_SEED),
    bias_initializer=keras.initializers.RandomUniform(
      -_MAX_BIAS, _MAX_BIAS, seed=_WEIGHT_SEED
    ),
    return_sequences=return_sequences,
    fused=True,
  )
  model_input = keras.Input(shape=_INPUT_SHAPE[1:], batch_size=_INPUT_SHAPE[0])
  model = keras.Model(model_input, layer(model_input))
  if {activation, recurrent_activation} & {"linear", "relu"}:
    for weight in (layer.kernel, layer.recurrent_kernel):
      weight.assign(weight * _UNLIMITED_ACTIVATION_WEIGHT_FACTOR)

  converter = tf.lite.TFLiteConverter.from_keras_model(model)
  converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
  # The converter prints several lines about each model, which would bury the
  # script's own output. Errors are still raised as exceptions.
  with contextlib.redirect_stdout(io.StringIO()):
    float_model = converter.convert()

  inputs = (
    np.random.default_rng(_INPUT_SEED)
    .uniform(-1.0, 1.0, _INPUT_SHAPE)
    .astype(np.float32)
  )
  (states,) = gru_layer_states(model, inputs)

  return QuantizedModel(
    activation=activation,
    recurrent_activation=recurrent_activation,
    reset_after=reset_after,
    return_sequences=return_sequences,
    tflite_model=quantize_gru_model(
      float_model,
      input_range=(inputs.min(), inputs.max()),
      state_ranges=[(states.min(), states.max())],
    ),
    inputs=inputs,
    expected_outputs=states if return_sequences else states[:, -1],
  )


def _gru_operators(model):
  """Returns the operations of a model, which must all be "tflm.gru".

  Args:
    model: a model_editor.Model.

  Raises:
    ValueError: the model has other operations, or none.
  """
  operators = [op for graph in model.subgraphs for op in graph.operators]
  if {op.custom_code for op in operators} != {"tflm.gru"}:
    raise ValueError("The operations of the model must all be tflm.gru")
  return operators


def _operator_tensors(operator):
  """Returns a dict from each of _GRU_TENSOR_NAMES to its tensor."""
  return dict(
    zip(_GRU_TENSOR_NAMES, operator.inputs + operator.outputs, strict=True)
  )


def _gru_tensors(model):
  """Returns the _operator_tensors() of each of a model's operations."""
  return [_operator_tensors(operator) for operator in _gru_operators(model)]


def _asymmetric_int8_quantization(smallest, largest):
  """Returns the int8 (scale, zero point) that cover a range of values.

  The range is extended to include 0 if needed, so that 0 has an exact int8
  value. That matters for the initial state, which is all zeros.
  """
  smallest = min(float(smallest), 0.0)
  largest = max(float(largest), 0.0)
  scale = np.float32((largest - smallest) / 255)
  zero_point = int(np.clip(round(-128 - smallest / scale), -128, 127))
  return scale, zero_point


def _symmetric_int8_scale(weights):
  """Returns the scale at which the largest weight becomes 127 or -127."""
  return np.float32(np.abs(weights).max() / 127)
```

</details>

### gru_litert_quantizer.py

`python/tflite_micro/tflm/ops/gru_litert_quantizer.py`

The extension of the `litert-quantizer` package.

<details>
<summary>Show the code</summary>

```python
# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Lets the LiteRT quantizer quantize "tflm.gru" operations to int8.

The LiteRT quantizer (the litert-quantizer package) quantizes a float32 TFLite
model in two steps. Calibration runs the model on sample data, to find the
smallest and largest value of every tensor. Quantization then chooses the scales
and zero points, and rewrites the tensors. Neither step works for "tflm.gru"
without help, and this module adds what is missing:
  - Calibration has to run the "tflm.gru" kernel, but the quantizer creates its
    own LiteRT interpreters and has no way to give them a custom kernel.
    interpreter_with_tflm_gru() makes it use interpreters that have the kernel.
  - Quantization has to know the int8 format of the "tflm.gru" kernels, which
    differs from what the quantizer does by default: the initial state must
    have the scale of the output, and the biases are int32 with scales that
    depend on those of other tensors. _materialize_tflm_gru() is the function
    that says so. Importing this module registers it.

A recipe for such models needs a rule for the operation "CUSTOM_OP" with
"skip_checks" set in its "op_config". Without that, the quantizer refuses it:
int8 activations are not in its list of what custom operations support. For
example:
  with gru_litert_quantizer.interpreter_with_tflm_gru():
    ... calibrate and quantize as for any other model ...

Upgrading litert-quantizer: this was written for version 0.13.0, the one in
gru_notebook_requirements.in. It uses these parts of the package, which the
package's documentation does not mention and which could change without notice:
  - default_policy.QUANTIZABLE_CUSTOM_OPS, the list of the custom operations
    that the quantizer does not skip.
  - tfl_interpreter_utils creating every interpreter as tfl.Interpreter(...).
  - algorithm_manager.register_quantized_op(), which registers the functions for
    an operation. It is clearly meant for adding operations, so it is probably
    the least likely of these to change.
  - The functions that _register_tflm_gru() registers and that
    _materialize_tflm_gru() calls, and the arguments and result of the latter.
gru-notebook.py uses one more, in the calibration for this package:
  - qsv_utils.min_max_update(), which keeps the smallest and largest value over
    all samples.
After an upgrade, check that Section 27 of gru-notebook.py still works and that
its models are int8, because an operation that the quantizer skips stays
float32 without an error. Check also whether the package has gained a way to
give its interpreters a kernel, which would replace interpreter_with_tflm_gru().
"""

import contextlib
import dataclasses
import functools

from ai_edge_litert.interpreter import InterpreterWithCustomOps
from litert_quantizer import algorithm_manager, default_policy, qtyping
from litert_quantizer.algorithms.uniform_quantize import (
  naive_min_max_quantize,
  uniform_quantize_tensor,
)
from litert_quantizer.algorithms.utils import common_utils
from litert_quantizer.utils import (
  tfl_flatbuffer_utils,
  tfl_interpreter_utils,
)
from tflite_micro.python.tflite_micro.tflm.ops.gru import TFLM_OPS_REGISTERER

# The operation's name in a TFLite model.
_TFLM_GRU = "tflm.gru"

# The operation's inputs, in order, then its only output.
_NUM_INPUTS = 6
_NUM_OUTPUTS = 1


def _materialize_tflm_gru(
  op_info,
  graph_info,
  tensor_name_to_qsv,
  tensor_quant_params_cache,
):
  """Chooses the int8 or int32 format of each tensor of a "tflm.gru" operation.

  The quantizer calls this once for every custom operation it quantizes. It
  returns what to do with each tensor, and the quantizer then rewrites the
  model. Stacked layers need nothing special: the tensor between two operations
  gets the same format as the output of one and the input of the other, because
  both are chosen from the range of that tensor.

  The format is the one that the kernels require, described at the top of
  tensorflow/lite/micro/kernels/gru.cc:
    - input, initial state and output: int8 with a scale and zero point.
    - kernel and recurrent kernel: int8 with a scale.
    - biases: int32, with the scale of the product they are added to.
  The scales come from the quantizer's own functions, the same that it uses for
  its built-in operations. Only which tensor gets which scale is decided here.

  The initial state has to get the output's scale and zero point, because the
  kernels copy the hidden state between them without rescaling. Its own values
  cannot be used for it: they are all zeros in these models. The quantizer has
  the range of the output only, and not of the hidden states inside the
  operation. For a layer that returns sequences these are the same. For one that
  returns the last hidden state, the output's range does not include the earlier
  ones, and those outside it are limited to its ends.

  Args:
    op_info: the operation and its "op_config" from the recipe.
    graph_info: the model's tensors and their data.
    tensor_name_to_qsv: the smallest and largest value of each tensor, by name,
      from the calibration.
    tensor_quant_params_cache: not used. The quantizer passes it to every such
      function.

  Returns:
    A list with one qtyping.TensorTransformationParams for each tensor.

  Raises:
    ValueError: the operation does not have the tensors of a "tflm.gru".
  """
  del tensor_quant_params_cache
  op = op_info.op
  if len(op.inputs) != _NUM_INPUTS or len(op.outputs) != _NUM_OUTPUTS:
    raise ValueError(
      f"Expected a {_TFLM_GRU} operation with {_NUM_INPUTS} inputs and "
      f"{_NUM_OUTPUTS} output, got {len(op.inputs)} and {len(op.outputs)}"
    )
  tensors = [graph_info.subgraph_tensors[i] for i in [*op.inputs, *op.outputs]]
  names = [tfl_flatbuffer_utils.get_tensor_name(tensor) for tensor in tensors]
  # The data of the constant tensors, and None for the others.
  data = [
    tfl_flatbuffer_utils.get_tensor_data(tensor, graph_info.buffers)
    for tensor in tensors
  ]
  input_name, output_name = names[0], names[_NUM_INPUTS]
  _, initial_state, kernel, recurrent_kernel, input_bias, recurrent_bias, _ = (
    data
  )

  def activation_params(name):
    return naive_min_max_quantize.get_tensor_quant_params(
      op_info,
      op_info.op_quant_config.activation_tensor_config,
      tensor_qsv=tensor_name_to_qsv[name],
    )

  def weight_params(weights):
    return naive_min_max_quantize.get_tensor_quant_params(
      op_info,
      op_info.op_quant_config.weight_tensor_config,
      tensor_content=weights,
    )

  input_params = activation_params(input_name)
  output_params = activation_params(output_name)
  initial_state_params = dataclasses.replace(
    output_params,
    quantized_data=uniform_quantize_tensor.uniform_quantize(
      initial_state, output_params
    ),
  )
  kernel_params = weight_params(kernel)
  recurrent_kernel_params = weight_params(recurrent_kernel)
  # The hidden state is what the recurrent kernel is multiplied by.
  params = [
    input_params,
    initial_state_params,
    kernel_params,
    recurrent_kernel_params,
    uniform_quantize_tensor.symmetric_quantize_bias_tensor(
      input_bias, input_params, kernel_params
    ),
    uniform_quantize_tensor.symmetric_quantize_bias_tensor(
      recurrent_bias, output_params, recurrent_kernel_params
    ),
    output_params,
  ]
  return [
    common_utils.get_tensor_transformation_params(
      names[i],
      op_info,
      is_inbounding_tensor=i < _NUM_INPUTS,
      quant_params=params[i],
      is_constant=data[i] is not None,
    )
    for i in range(_NUM_INPUTS + _NUM_OUTPUTS)
  ]


def _register_tflm_gru():
  """Makes the quantizer use _materialize_tflm_gru() for "tflm.gru".

  The quantizer has two separate settings for this, neither of them enough
  alone. One is the list of the custom operations that it does not skip, by
  name. There is no function for adding to it. The other is the function for
  each kind of operation and algorithm, where all custom operations are one
  kind, CUSTOM_OP. Registering ours therefore replaces the one for "moe", the
  only custom operation that the quantizer supports itself, so a program that
  imports this module cannot quantize "moe" operations with this algorithm.

  The functions for the calibration are the ones that the quantizer uses for its
  built-in operations: they only record the values of an operation's tensors.
  """
  if _TFLM_GRU not in default_policy.QUANTIZABLE_CUSTOM_OPS:
    default_policy.QUANTIZABLE_CUSTOM_OPS.append(_TFLM_GRU)
  algorithm_manager.register_quantized_op(
    algorithm_manager.AlgorithmName.MIN_MAX_UNIFORM_QUANT,
    qtyping.TFLOperationName.CUSTOM_OP,
    naive_min_max_quantize.init_qsvs,
    calibration_func=naive_min_max_quantize.min_max_calibrate,
    materialize_func=_materialize_tflm_gru,
  )


_register_tflm_gru()


@contextlib.contextmanager
def interpreter_with_tflm_gru():
  """Makes the LiteRT quantizer's interpreters able to run "tflm.gru".

  To be used in a with statement around both the calibration and the
  quantization. The calibration runs the model. The quantization does not, but
  it also creates an interpreter for it, to list its tensors, which fails if an
  operation has no kernel.

  How: the quantizer creates its interpreters with the Interpreter class of the
  ai_edge_litert.interpreter module. That name is replaced with
  InterpreterWithCustomOps, which is a subclass of it, with the kernel plugin
  library that gru.py loads. The original is put back at the end, also after an
  error, so that code outside the with statement is not affected. Within it,
  other code that looks up the class in that module gets the replacement too,
  which only means that its interpreters can also run "tflm.gru".
  """
  interpreter_module = tfl_interpreter_utils.tfl
  original = interpreter_module.Interpreter
  interpreter_module.Interpreter = functools.partial(
    InterpreterWithCustomOps, custom_op_registerers=[TFLM_OPS_REGISTERER]
  )
  try:
    yield
  finally:
    interpreter_module.Interpreter = original
```

</details>

### gru_quant_test.py

`python/tflite_micro/tflm/ops/gru_quant_test.py`

The test of the int8 kernels in both interpreters.

<details>
<summary>Show the code</summary>

```python
# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests of the int8 "tflm.gru" kernels, run through their interpreters.

Two kernels implement the operation: TFLM's (tensorflow/lite/micro/kernels/
gru.cc), run here with TFLM's Python interpreter, and the LiteRT plugin's
(python/tflite_micro/tflm/lite/kernels/gru.cc), run with LiteRT's interpreter.
The unit tests in gru_test.cc and gru_helper_test.cc cover the TFLM kernel and
the arithmetic that both share, on tensors made by hand. These tests add what
those cannot: complete TFLite models, the LiteRT kernel, and a comparison of
the two.

The models come from build_test_models.py. There are two tests, each of which
prints a table with one row for each model, and raises AssertionError at the
end if any model failed:
  - test_quantized_models(): valid models must give the right outputs.
  - test_unsupported_models(): models that the kernels do not support must be
    refused.

Called by gru-notebook.py, next to this file. It has no Bazel test target of
its own, because only the notebook depends on TensorFlow.
"""

import numpy as np
from ai_edge_litert.interpreter import InterpreterWithCustomOps
from tflite_micro.python.tflite_micro import runtime as tflm_runtime
from tflite_micro.python.tflite_micro.tflm.ops.gru import TFLM_OPS_REGISTERER

# The largest difference allowed between an int8 output and the Keras float32
# output, in steps of the int8 output, i.e. in multiples of its scale. Rounding
# the final result alone costs up to 0.5. The rest is for the rounded inputs,
# weights and earlier hidden states.
_MAX_ERROR_STEPS = 2.0

# Part of the interpreters' error text when a kernel refuses a model.
_REFUSED_BY_LITERT = "(tflm.gru) failed to prepare"
_REFUSED_BY_TFLM = "TFLM failed to allocate tensors"


def test_quantized_models(models):
  """Checks the outputs of valid int8 models in both interpreters.

  For each model, the sample inputs are quantized with the scale and zero
  point that the interpreter reports for the model's input, and run. The
  checks are:
    - The LiteRT and TFLM outputs are int8 and exactly equal. The kernels
      share their arithmetic, so any difference means that one of them passes
      it the wrong tensors, sizes or settings.
    - No output is further than _MAX_ERROR_STEPS from the Keras float32
      output. This finds errors that both kernels have in common.

  Args:
    models: a list of build_test_models.QuantizedModel.

  Raises:
    AssertionError: a model failed a check, or models is empty.
  """
  assert models, "No models to test"
  row = "{:<12}{:<22}{:<13}{:<18}{:>11}{:>12}{:>13}  {}"
  print(
    row.format(
      "activation",
      "recurrent_activation",
      "reset_after",
      "return_sequences",
      "max error",
      "mean error",
      "LiteRT=TFLM",
      "result",
    )
  )
  num_failed = 0
  for model in models:
    litert_outputs, scale, zero_point = _run_with_litert(
      model.tflite_model, model.inputs
    )
    tflm_outputs = _run_with_tflm(model.tflite_model, model.inputs)
    identical = (
      litert_outputs.dtype == tflm_outputs.dtype == np.int8
      and np.array_equal(litert_outputs, tflm_outputs)
    )
    # The shapes must match before subtracting: numpy could otherwise repeat
    # one of the arrays to fit the other.
    if litert_outputs.shape == model.expected_outputs.shape:
      # In int8 steps, without rounding the expected outputs.
      errors = np.abs(
        litert_outputs.astype(np.float64)
        - zero_point
        - model.expected_outputs / scale
      )
    else:
      errors = np.array([np.inf])
    passed = identical and errors.max() <= _MAX_ERROR_STEPS
    num_failed += not passed
    print(
      row.format(
        model.activation,
        model.recurrent_activation,
        str(model.reset_after),
        str(model.return_sequences),
        f"{errors.max():.3f}",
        f"{errors.mean():.3f}",
        "yes" if identical else "NO",
        "ok" if passed else "FAILED",
      )
    )
  print(
    f"{len(models)} int8 models, {num_failed} failed (errors in int8 steps, "
    f"compared with Keras; at most {_MAX_ERROR_STEPS} allowed)"
  )
  if num_failed:
    raise AssertionError(f"{num_failed} int8 tflm.gru models failed")


def test_unsupported_models(models):
  """Checks that both interpreters refuse the unsupported int8 models.

  A kernel refuses a model by returning an error when the interpreter prepares
  it, which the interpreter turns into a RuntimeError. Only the text of that
  error (_REFUSED_BY_LITERT, _REFUSED_BY_TFLM) counts as refused, so a model
  that fails in some other way does not pass the test. LiteRT's text names the
  "tflm.gru" operation. TFLM's does not, but its kernel prints the reason to
  stderr, among the lines that appear between the rows of the table.

  Args:
    models: a list of build_test_models.UnsupportedModel.

  Raises:
    AssertionError: a model was not refused, or models is empty.
  """
  assert models, "No models to test"
  row = "{:<18}{:<17}{:<10}{:<10}{}"
  print(row.format("tensor", "change", "LiteRT", "TFLM", "result"))
  num_failed = 0
  for model in models:
    litert_refused = _is_refused(
      _make_litert_interpreter, model.tflite_model, _REFUSED_BY_LITERT
    )
    tflm_refused = _is_refused(
      tflm_runtime.Interpreter.from_bytes, model.tflite_model, _REFUSED_BY_TFLM
    )
    passed = litert_refused and tflm_refused
    num_failed += not passed
    print(
      row.format(
        model.tensor_name,
        model.change,
        "refused" if litert_refused else "ACCEPTED",
        "refused" if tflm_refused else "ACCEPTED",
        "ok" if passed else "FAILED",
      )
    )
  print(f"{len(models)} unsupported int8 models, {num_failed} failed")
  if num_failed:
    raise AssertionError(
      f"{num_failed} unsupported int8 tflm.gru models were not refused"
    )


def _is_refused(make_interpreter, tflite_model, refused_text):
  """Returns whether make_interpreter(tflite_model) fails with refused_text.

  A RuntimeError with any other text is raised again.
  """
  try:
    make_interpreter(tflite_model)
  except RuntimeError as error:
    if refused_text not in str(error):
      raise
    return True
  return False


def _make_litert_interpreter(tflite_model):
  """Returns a LiteRT interpreter with the plugin kernel, ready to run."""
  interpreter = InterpreterWithCustomOps(
    model_content=tflite_model, custom_op_registerers=[TFLM_OPS_REGISTERER]
  )
  interpreter.allocate_tensors()
  return interpreter


def _run_with_litert(tflite_model, inputs):
  """Runs an int8 model on float32 inputs with LiteRT.

  Returns:
    (outputs, scale, zero point): the int8 outputs, with the scale and zero
    point that the interpreter reports for them.
  """
  interpreter = _make_litert_interpreter(tflite_model)
  input_details = interpreter.get_input_details()[0]
  output_details = interpreter.get_output_details()[0]
  interpreter.set_tensor(
    input_details["index"], _quantize(inputs, *input_details["quantization"])
  )
  interpreter.invoke()
  outputs = interpreter.get_tensor(output_details["index"])
  return outputs, *output_details["quantization"]


def _run_with_tflm(tflite_model, inputs):
  """Runs an int8 model on float32 inputs with TFLM, returns int8 outputs."""
  interpreter = tflm_runtime.Interpreter.from_bytes(tflite_model)
  quantization = interpreter.get_input_details(0)["quantization_parameters"]
  interpreter.set_input(
    _quantize(
      inputs, quantization["scales"][0], quantization["zero_points"][0]
    ),
    0,
  )
  interpreter.invoke()
  return interpreter.get_output(0)


def _quantize(values, scale, zero_point):
  """Returns float32 values as int8, with the given scale and zero point."""
  return np.clip(np.round(values / scale) + zero_point, -128, 127).astype(
    np.int8
  )
```

</details>

### gru-notebook.py

`python/tflite_micro/tflm/ops/gru-notebook.py`

The script that trains, converts, quantizes, runs and compares the example
models.

<details>
<summary>Show the code</summary>

```python
# ==============================================================================
# Section 1: Imports and global settings
#
# Imports the modules used by the script and defines the global settings
# shared by the sections below.
# ==============================================================================

import sys

import keras
import numpy as np
import tensorflow as tf
from ai_edge_litert.interpreter import InterpreterWithCustomOps
from litert_quantizer.calibrator import CalibrationInterpreter, CalibrationMode
from litert_quantizer.quantizer import Quantizer
from litert_quantizer.utils.qsv_utils import min_max_update
from tflite_micro.python.tflite_micro import runtime as tflm_runtime
from tflite_micro.python.tflite_micro.tflm.ops import (
  build_test_models,
  gru_litert_quantizer,
  gru_quant_test,
)
from tflite_micro.python.tflite_micro.tflm.ops.gru import (
  TFLM_OPS_REGISTERER as GRU_REGISTRATION,
  CustomGRU,
)

# Seed for the random number generator that creates the example data
# (Section 6), so the data is the same on every run. Also seeds the Keras
# random state before the models are built (below), so the initial weights
# (Sections 4 and 5) are the same on every run, and again before each training
# run (Sections 7 and 8), so both models see the training batches in the same
# order.
RNG_SEED = 42

# Make TensorFlow operations deterministic, so repeated runs give the same
# results and the two example models can be compared value for value.
tf.config.experimental.enable_op_determinism()

# Seed the Python, numpy, TensorFlow and Keras random states, so the weight
# initializers of the example models (Sections 4 and 5) draw the same initial
# weights on every run.
keras.utils.set_random_seed(RNG_SEED)

# Number of stacked GRU layers in the example models (Sections 4 and 5).
NUM_GRU_LAYERS = 2

# Batch size of the example models' input (Sections 4 and 5), fixed into the
# models when they are built. 1 matches how models run on microcontrollers.
MODEL_BATCH_SIZE = 1

# Shape of one example model input sample: (timesteps, features).
NUM_TIMESTEPS = 10
NUM_INPUT_FEATURES = 8

# Number of samples in each example data set (Section 6).
NUM_TRAIN_SAMPLES = 1024
NUM_VALIDATION_SAMPLES = 256
NUM_TEST_SAMPLES = 256

# Training settings shared by both example models (Sections 7 and 8).
NUM_EPOCHS = 3
TRAINING_BATCH_SIZE = 32
LEARNING_RATE = 0.001

# Fixed files in /tmp that the trained models are saved to with model.save()
# before they are converted to TFLite (Section 10).
CUSTOM_GRU_MODEL_FILE = "/tmp/custom_gru_model.keras"
KERAS_GRU_MODEL_FILE = "/tmp/keras_gru_model.keras"

# Fixed files in /tmp that the converted TFLite models are saved to (Section
# 10), one per model and conversion, named after the variable that holds the
# converted model (custom_gru_concrete_tflite is saved to
# custom_gru_concrete.tflite, and so on). The Analyzer runs (Sections 11 to 14)
# analyze these files.
CUSTOM_GRU_CONCRETE_TFLITE_FILE = "/tmp/custom_gru_concrete.tflite"
CUSTOM_GRU_KERAS_TFLITE_FILE = "/tmp/custom_gru_keras.tflite"
KERAS_GRU_CONCRETE_TFLITE_FILE = "/tmp/keras_gru_concrete.tflite"
KERAS_GRU_KERAS_TFLITE_FILE = "/tmp/keras_gru_keras.tflite"

# Fixed files in /tmp that the int8 versions of the four converted models are
# saved to (Sections 25 to 27), also named after the variables that hold them.
# There are two of each CustomGRU model: "litert" in the name means that it was
# quantized with the LiteRT quantizer.
CUSTOM_GRU_CONCRETE_INT8_TFLITE_FILE = "/tmp/custom_gru_concrete_int8.tflite"
CUSTOM_GRU_KERAS_INT8_TFLITE_FILE = "/tmp/custom_gru_keras_int8.tflite"
CUSTOM_GRU_CONCRETE_LITERT_INT8_TFLITE_FILE = (
  "/tmp/custom_gru_concrete_litert_int8.tflite"
)
CUSTOM_GRU_KERAS_LITERT_INT8_TFLITE_FILE = (
  "/tmp/custom_gru_keras_litert_int8.tflite"
)
KERAS_GRU_CONCRETE_INT8_TFLITE_FILE = "/tmp/keras_gru_concrete_int8.tflite"
KERAS_GRU_KERAS_INT8_TFLITE_FILE = "/tmp/keras_gru_keras_int8.tflite"

# Number of training samples used to find the range of values that the int8
# scales of the quantized models must cover (Sections 25 to 27).
NUM_CALIBRATION_SAMPLES = 256

# How the LiteRT quantizer turns a float32 operation into an int8 one, as an
# "op_config" of its recipe format: activations are int8 with a scale and zero
# point, weights are int8 with a scale only, and there is one of each for a
# whole tensor. Both are fixed in the model, so the operation computes with
# integers only.
INT8_OP_CONFIG = {
  "activation_tensor_config": {
    "num_bits": 8,
    "symmetric": False,
    "granularity": "TENSORWISE",
    "dtype": "INT",
  },
  "weight_tensor_config": {
    "num_bits": 8,
    "symmetric": True,
    "granularity": "TENSORWISE",
    "dtype": "INT",
  },
  "compute_precision": "INTEGER",
  "explicit_dequantize": False,
}

# The LiteRT quantizer's recipe for the keras.layers.GRU models (Section 25).
#
# Each converted keras.layers.GRU layer is a WHILE operation, whose loop body
# computes one time step. The quantizer does not know WHILE, so it leaves the
# operation's inputs and outputs float32: the hidden state, the input sequence
# and the output sequence. The body's own inputs and outputs are the same
# values, so they must stay float32 too, or the model would be invalid. The
# recipe therefore quantizes only the operations inside the body that compute
# the GRU, and the quantizer adds the conversions to and from float32 around
# them. A recipe that quantizes everything, like the quantizer's own
# static_wi8_ai8, does not work for these models.
#
# Each rule applies to the operations whose output tensor names match "regex".
# "INPUT" and "OUTPUT" stand for the inputs and outputs of a graph: the model or
# a loop body. If several rules match, the last one counts. Operations that no
# rule matches stay float32.
KERAS_GRU_INT8_RECIPE = [
  # The GRU computation in the loop bodies.
  {
    "regex": "/while/gru_cell/",
    "operation": "*",
    "algorithm_key": "min_max_uniform_quantize",
    "op_config": INT8_OP_CONFIG,
  },
  # The inputs and outputs of the loop bodies. The outputs match the rule above
  # as well, because one of them is the hidden state that the GRU computes.
  {
    "regex": "while_body_arg",
    "operation": "INPUT",
    "algorithm_key": "no_quantize",
  },
  {
    "regex": "while_body_arg",
    "operation": "OUTPUT",
    "algorithm_key": "no_quantize",
  },
  # The input and output of the model.
  {
    "regex": "^serving_default_",
    "operation": "INPUT",
    "algorithm_key": "min_max_uniform_quantize",
    "op_config": INT8_OP_CONFIG,
  },
  {
    "regex": "^StatefulPartitionedCall",
    "operation": "OUTPUT",
    "algorithm_key": "min_max_uniform_quantize",
    "op_config": INT8_OP_CONFIG,
  },
]

# The LiteRT quantizer's recipe for the CustomGRU models (Section 27), in the
# same format. These models have no loops, so everything is quantized: the
# "tflm.gru" operations, and the input and output of the model.
#
# "skip_checks" is needed because INT8_OP_CONFIG is not in the quantizer's list
# of what custom operations support, so it would refuse the rule. It is right
# for "tflm.gru" because gru_litert_quantizer.py tells the quantizer which scale
# each of the operation's tensors gets.
CUSTOM_GRU_INT8_RECIPE = [
  {
    "regex": ".*",
    "operation": "CUSTOM_OP",
    "algorithm_key": "min_max_uniform_quantize",
    "op_config": {**INT8_OP_CONFIG, "skip_checks": True},
  },
  {
    "regex": ".*",
    "operation": "INPUT",
    "algorithm_key": "min_max_uniform_quantize",
    "op_config": INT8_OP_CONFIG,
  },
  {
    "regex": ".*",
    "operation": "OUTPUT",
    "algorithm_key": "min_max_uniform_quantize",
    "op_config": INT8_OP_CONFIG,
  },
]

# Passed as fused= to the CustomGRU layers of the example model (Section 4),
# the only place it is read. When True, the part of each CustomGRU layer that
# loops over the time steps (gru.py, Section 3) is wrapped in a tf.function
# marked with experimental_implements as the fusable operation "tflm.gru", so
# the TFLite converter can replace it with a single "tflm.gru" custom
# operation.
# A model converted with fused layers needs a "tflm.gru" kernel to run: the
# LiteRT runs (Sections 15 and 17) get it from the kernel plugin library that
# importing gru.py loads, and the TFLM runs (Sections 19 and 21) from TFLM's
# own GRU kernel (tensorflow/lite/micro/kernels/gru.cc), which the TFLM Python
# interpreter registers.
# FUSED must be True for Sections 26 and 27, which quantize "tflm.gru"
# operations.
FUSED = True

# Parameters given to every GRU layer of the example models. These are the
# keras.layers.GRU defaults, spelled out so they are easy to change. Each
# layer's return_sequences is set by the model builder instead: every layer
# except the last returns the full sequence, so the next layer can use it.
# Fused CustomGRU layers (FUSED, above) support only the linear, relu, sigmoid
# and tanh activations.
GRU_LAYER_PARAMS = {
  "units": 16,
  "activation": "tanh",
  "recurrent_activation": "sigmoid",
  "use_bias": True,
  "kernel_initializer": "glorot_uniform",
  "recurrent_initializer": "orthogonal",
  "bias_initializer": "zeros",
  "dropout": 0.0,
  "recurrent_dropout": 0.0,
  "return_state": False,
  "stateful": False,
  "reset_after": True,
}

# Batch size used for training and prediction in Keras (Sections 7 to 9). A
# stateful GRU's carried state has MODEL_BATCH_SIZE rows, so stateful models
# must be trained and run with MODEL_BATCH_SIZE; otherwise TRAINING_BATCH_SIZE
# is used.
KERAS_BATCH_SIZE = (
  MODEL_BATCH_SIZE if GRU_LAYER_PARAMS["stateful"] else TRAINING_BATCH_SIZE
)


# ==============================================================================
# Section 2: Helper functions
#
# Defines every helper function used by the sections below:
#   - build_gru_model(): builds an example model of NUM_GRU_LAYERS stacked GRU
#     layers of a given class (Sections 4 and 5).
#   - reset_gru_states(): resets the carried hidden state of a model's
#     stateful GRU layers to zeros.
#   - make_data_set(): creates one synthetic data set (Section 6).
#   - train_model(): compiles and trains a model (Sections 7 and 8).
#   - convert_to_tflite() and convert_keras_model_to_tflite(): convert a model
#     to TFLite with from_concrete_functions() and from_keras_model().
#   - save_and_convert(): saves a model to a file, loads it back, converts it
#     both ways and saves both converted models to files (Section 10).
#   - run_in_batches(): runs the samples of a data set in batches of a
#     model's fixed batch size, for run_with_litert() and run_with_tflm().
#   - quantize_to_int8() and dequantize_from_int8(): convert the inputs and
#     outputs of int8 models, for run_with_litert() and run_with_tflm().
#   - run_with_litert(): runs a converted model with the LiteRT interpreter
#     (Sections 15 to 18 and 28).
#   - run_with_tflm(): runs a converted model with the TFLM interpreter
#     (Sections 19 to 22 and 29).
#   - quantize_with_litert_quantizer(): quantizes a converted model to int8 with
#     the LiteRT quantizer (Section 25).
#   - quantize_custom_gru_with_litert_quantizer(): does the same for a model of
#     "tflm.gru" operations (Section 27).
#   - save_tflite_model(): saves a converted model to a file.
#   - print_interpreter_comparison_header() and
#     print_interpreter_comparison(): print the column headings and one row
#     of a table of the differences between an interpreter's outputs and
#     Keras predictions (Sections 15 to 22, 28 and 29).
# The helpers read only the Section 1 globals; anything created by a later
# section (the random number generator, the data sets) is passed to them as
# an argument.
# ==============================================================================


def build_gru_model(gru_layer_class, model_name, **extra_layer_params):
  """Builds a model of NUM_GRU_LAYERS stacked GRU layers.

  Each layer is configured with GRU_LAYER_PARAMS plus extra_layer_params,
  which holds parameters only some layer classes accept (such as CustomGRU's
  fused). Every layer except the last
  returns its full output sequence, which becomes the input of the next
  layer. The model input has shape (MODEL_BATCH_SIZE, NUM_TIMESTEPS,
  NUM_INPUT_FEATURES).

  Args:
    gru_layer_class: the GRU layer class to use, e.g. CustomGRU or
      keras.layers.GRU.
    model_name: the name of the model; layers are named <model_name>_gru_<i>.
    **extra_layer_params: more parameters passed to every GRU layer.

  Returns:
    A keras.Model whose output is the output of the last GRU layer (plus its
    final state when GRU_LAYER_PARAMS sets return_state).
  """
  inputs = keras.Input(
    shape=(NUM_TIMESTEPS, NUM_INPUT_FEATURES),
    batch_size=MODEL_BATCH_SIZE,
    name=f"{model_name}_input",
  )
  x = inputs
  outputs = None
  for i in range(NUM_GRU_LAYERS):
    is_last_layer = i == NUM_GRU_LAYERS - 1
    layer = gru_layer_class(
      **GRU_LAYER_PARAMS,
      **extra_layer_params,
      return_sequences=not is_last_layer,
      name=f"{model_name}_gru_{i}",
    )
    outputs = layer(x)
    # With return_state=True a layer returns [output, state]; only the output
    # feeds the next layer.
    x = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
  return keras.Model(inputs=inputs, outputs=outputs, name=model_name)


def reset_gru_states(model):
  """Resets the carried state of model's stateful GRU layers to zeros.

  Both CustomGRU and keras.layers.GRU provide reset_state(); for layers that
  are not stateful it does nothing.
  """
  for layer in model.layers:
    if getattr(layer, "stateful", False):
      layer.reset_state()


def make_data_set(random_generator, projection, num_samples):
  """Returns (inputs, targets) for num_samples random samples.

  Each input is a random sequence of NUM_TIMESTEPS steps of
  NUM_INPUT_FEATURES values. Each target is
    tanh(mean over time of (input @ projection))

  Why the projection: the models output `units` values per sample, but each
  input step has NUM_INPUT_FEATURES values, so the targets need a fixed rule
  that maps NUM_INPUT_FEATURES input values to `units` target values. A
  random (NUM_INPUT_FEATURES, units) matrix is the simplest such rule: every
  target value is a different weighted mix of all the input features, so the
  task cannot be solved by copying one input through. Because it is a linear
  map, a GRU can learn it within a few epochs. The same projection must be
  used for the training, validation and test sets, or they would describe
  different tasks.

  Args:
    random_generator: the numpy random Generator the inputs are drawn from.
    projection: the fixed (NUM_INPUT_FEATURES, units) projection matrix.
    num_samples: the number of samples to create.

  Returns:
    (inputs, targets): inputs has shape (num_samples, NUM_TIMESTEPS,
    NUM_INPUT_FEATURES) and targets has shape (num_samples, units); both are
    float32.
  """
  inputs = random_generator.uniform(
    -1.0, 1.0, size=(num_samples, NUM_TIMESTEPS, NUM_INPUT_FEATURES)
  ).astype(np.float32)
  targets = np.tanh(np.mean(inputs @ projection, axis=1))
  return inputs, targets.astype(np.float32)


def train_model(
  model, train_inputs, train_targets, validation_inputs, validation_targets
):
  """Compiles and trains model on the given training and validation data.

  Compiles the model with the Adam optimizer (LEARNING_RATE), mean squared
  error loss and a mean absolute error metric, then fits it to the training
  data for NUM_EPOCHS epochs in batches of KERAS_BATCH_SIZE, reporting the
  validation loss after each epoch. The Keras random seed is reset to
  RNG_SEED, and any stateful GRU state to zeros, before training, so every
  model sees the training batches in the same shuffled order from the same
  starting state.

  Args:
    model: the model to train.
    train_inputs, train_targets: the training data.
    validation_inputs, validation_targets: the validation data.

  Returns:
    The keras.callbacks.History of the training run.
  """
  model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="mse",
    metrics=["mae"],
  )
  keras.utils.set_random_seed(RNG_SEED)
  reset_gru_states(model)
  history = model.fit(
    train_inputs,
    train_targets,
    batch_size=KERAS_BATCH_SIZE,
    epochs=NUM_EPOCHS,
    validation_data=(validation_inputs, validation_targets),
    shuffle=True,
    verbose=2,
  )
  print(
    f"{model.name}: final training loss "
    f"{history.history['loss'][-1]:.6f}, final validation loss "
    f"{history.history['val_loss'][-1]:.6f}"
  )
  return history


def convert_to_tflite(model):
  """Converts model to a TFLite flatbuffer and returns it as bytes.

  Uses tf.lite.TFLiteConverter.from_concrete_functions() (float32, builtin
  TFLite operations only). The model is traced as a tf.function with the
  model's own input shape, whose batch size is fixed (MODEL_BATCH_SIZE), so
  every tensor shape in the converted model is fixed.
  """
  model_fn = tf.function(
    lambda inputs: model(inputs, training=False),
    input_signature=[
      tf.TensorSpec(shape=model.inputs[0].shape, dtype=tf.float32)
    ],
  )
  # The converter needs a trackable object that tracks the TensorFlow
  # variables behind the model's weights. It saves the concrete function with
  # that object as a SavedModel, then freezes the saved weights into
  # constants; this path also keeps a fused "tflm.gru" function intact.
  #   - Without a trackable object, the converter falls back to a deprecated
  #     path that inlines every function, so "tflm.gru" is never fused.
  #   - The Keras model itself does not work as the trackable object: Keras 3
  #     variables are not TensorFlow trackables, so the weights are not saved
  #     and stay uninitialized TFLite variables (VAR_HANDLE/READ_VARIABLE).
  # A tf.Module holding the tf.Variables that the traced function uses
  # provides what the converter needs. They are taken from the traced graph
  # rather than from model.variables, because a stateful keras.layers.GRU
  # keeps its carried state in variables that model.variables does not list.
  concrete_fn = model_fn.get_concrete_function()
  variables_module = tf.Module()
  variables_module.model_variables = list(concrete_fn.graph.variables)
  converter = tf.lite.TFLiteConverter.from_concrete_functions(
    [concrete_fn], trackable_obj=variables_module
  )
  converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
  # Lower each GRU loop's per-step output write to a DYNAMIC_UPDATE_SLICE
  # operation.
  converter._experimental_enable_dynamic_update_slice = True
  return converter.convert()


def convert_keras_model_to_tflite(model):
  """Converts model with TFLiteConverter.from_keras_model().

  Float32, builtin TFLite operations only. The model's input batch size is
  fixed (MODEL_BATCH_SIZE), which the converter needs to lower the GRU loops
  to builtin TFLite operations.

  Returns:
    The TFLite flatbuffer, as bytes.
  """
  converter = tf.lite.TFLiteConverter.from_keras_model(model)
  converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
  # Lower each GRU loop's per-step output write to a DYNAMIC_UPDATE_SLICE
  # operation.
  converter._experimental_enable_dynamic_update_slice = True
  return converter.convert()


def save_and_convert(model, model_file, tflite_file, keras_tflite_file):
  """Saves model to model_file, loads it back and converts it two ways.

  Args:
    model: the trained Keras model.
    model_file: the .keras file to save the model to and load it from.
    tflite_file: the file to save the from_concrete_functions() conversion to.
    keras_tflite_file: the file to save the from_keras_model() conversion to.

  Returns:
    (from_concrete_functions flatbuffer, from_keras_model flatbuffer), both
    as bytes, converted from the model loaded from model_file.
  """
  # A stateful CustomGRU saves its carried state with its weights, and the
  # converted model starts from the saved state; start it from zeros, like
  # the Keras predictions of Section 9.
  reset_gru_states(model)
  model.save(model_file)
  print(f"{model.name}: saved to {model_file}")
  loaded_model = keras.models.load_model(model_file)
  tflite_model = convert_to_tflite(loaded_model)
  keras_tflite_model = convert_keras_model_to_tflite(loaded_model)
  print(
    f"{model.name}: converted from {model_file}: "
    f"from_concrete_functions() {len(tflite_model)} bytes, "
    f"from_keras_model() {len(keras_tflite_model)} bytes"
  )
  for converted_model, converted_file in (
    (tflite_model, tflite_file),
    (keras_tflite_model, keras_tflite_file),
  ):
    save_tflite_model(model.name, converted_model, converted_file)
  return tflite_model, keras_tflite_model


def save_tflite_model(name, tflite_model, tflite_file):
  """Saves a TFLite flatbuffer to a file and prints where.

  Args:
    name: the name to print for the model.
    tflite_model: the TFLite flatbuffer, as bytes.
    tflite_file: the file to save it to.
  """
  with open(tflite_file, "wb") as f:
    f.write(tflite_model)
  print(f"{name}: saved converted model to {tflite_file}")


def run_in_batches(run_batch, batch_size, inputs):
  """Runs inputs through a model in batches of its fixed batch size.

  Args:
    run_batch: a function that runs the model on one batch, an array of
      batch_size samples, and returns the model's output for it.
    batch_size: the model's fixed input batch size.
    inputs: a float32 array of shape (num_samples, NUM_TIMESTEPS,
      NUM_INPUT_FEATURES). A final partial batch is padded with zeros, and
      the outputs for the padding are discarded.

  Returns:
    The model's outputs for all samples, stacked into one numpy array.
  """
  outputs = []
  for start in range(0, len(inputs), batch_size):
    batch = inputs[start : start + batch_size]
    num_samples = len(batch)
    if num_samples < batch_size:
      padding = np.zeros(
        (batch_size - num_samples,) + batch.shape[1:], dtype=batch.dtype
      )
      batch = np.concatenate([batch, padding])
    outputs.append(run_batch(batch)[:num_samples])
  return np.concatenate(outputs)


def quantize_to_int8(values, scale, zero_point):
  """Returns float32 values as int8, with the given scale and zero point."""
  quantized = np.round(values / scale) + zero_point
  return np.clip(quantized, -128, 127).astype(np.int8)


def dequantize_from_int8(values, scale, zero_point):
  """Returns int8 values, with the given scale and zero point, as float32."""
  return ((values.astype(np.float32) - zero_point) * scale).astype(np.float32)


def run_with_litert(tflite_model, inputs):
  """Runs tflite_model on inputs with the LiteRT interpreter.

  The interpreter is LiteRT's (ai_edge_litert, pinned to 2.5.0 in
  gru_notebook_requirements.in), created as InterpreterWithCustomOps with the
  GRU_REGISTRATION function of the kernel plugin library that importing gru.py
  loads, so it can also run models with "tflm.gru" custom operations.

  The inputs and outputs of this function are always float32. If the model's
  input or output is int8, they are converted with the scale and zero point that
  the interpreter reports for it.

  Args:
    tflite_model: a TFLite flatbuffer, as bytes.
    inputs: the samples to run, as for run_in_batches().

  Returns:
    The model's outputs for all samples, stacked into one numpy array.
  """
  interpreter = InterpreterWithCustomOps(
    model_content=tflite_model, custom_op_registerers=[GRU_REGISTRATION]
  )
  interpreter.allocate_tensors()
  input_details = interpreter.get_input_details()[0]
  output_details = interpreter.get_output_details()[0]

  def run_batch(batch):
    if input_details["dtype"] == np.int8:
      batch = quantize_to_int8(batch, *input_details["quantization"])
    interpreter.set_tensor(input_details["index"], batch)
    interpreter.invoke()
    outputs = interpreter.get_tensor(output_details["index"])
    if output_details["dtype"] == np.int8:
      outputs = dequantize_from_int8(outputs, *output_details["quantization"])
    return outputs

  return run_in_batches(run_batch, input_details["shape"][0], inputs)


def run_with_tflm(tflite_model_name, tflite_model, inputs):
  """Runs tflite_model on inputs with the TFLM interpreter.

  The interpreter is TFLM's Python interpreter (python/tflite_micro/
  runtime.py), whose op resolver has TFLM's "tflm.gru" kernel, so it can also
  run models with "tflm.gru" custom operations. Its tensor arena has the
  runtime's default size, 10 times the model size.

  The inputs and outputs of this function are always float32. If the model's
  input or output is int8, they are converted with the scale and zero point that
  the interpreter reports for it.

  After the run, prints how much of the arena the interpreter used to stderr,
  after a line with the model's name. "Tail" is the memory that is in use for as
  long as the interpreter exists, such as the kernels' data, and "head" is the
  memory for tensors and scratch buffers that is reused from one operation to
  the next. The sizes are those of this 64-bit build, whose pointers are larger
  than a microcontroller's, and include the memory for recording them.

  Args:
    tflite_model_name: the name to print for the model.
    tflite_model: a TFLite flatbuffer, as bytes.
    inputs: the samples to run, as for run_in_batches().

  Returns:
    The model's outputs for all samples, stacked into one numpy array.
  """
  interpreter = tflm_runtime.Interpreter.from_bytes(tflite_model)
  input_details = interpreter.get_input_details(0)
  output_details = interpreter.get_output_details(0)

  def get_quantization(details):
    parameters = details["quantization_parameters"]
    return parameters["scales"][0], parameters["zero_points"][0]

  def run_batch(batch):
    if input_details["dtype"] == np.int8:
      batch = quantize_to_int8(batch, *get_quantization(input_details))
    interpreter.set_input(batch, 0)
    interpreter.invoke()
    outputs = interpreter.get_output(0)
    if output_details["dtype"] == np.int8:
      outputs = dequantize_from_int8(outputs, *get_quantization(output_details))
    return outputs

  outputs = run_in_batches(run_batch, input_details["shape"][0], inputs)
  print(
    f"TFLM arena use of {tflite_model_name}:",
    file=sys.stderr,
    flush=True,
  )
  interpreter.print_allocations()
  return outputs


def quantize_with_litert_quantizer(tflite_model, recipe, calibration_inputs):
  """Quantizes a converted float32 model to int8 with the LiteRT quantizer.

  The quantizer is the litert-quantizer package. It first runs the float32 model
  on calibration_inputs to find the smallest and largest value of every tensor,
  which give the int8 scales and zero points.
  Two of the settings for that are not the defaults:
    - CALIBRATION_PROFILER_BASED: the default mode does not record the tensors
      in the bodies of WHILE loops, which hold all of a GRU's computation. This
      mode records them, for every time step.
    - min_max_update: keeps the smallest and largest value over all samples. The
      default is a moving average, which depends on the order of the samples
      and mostly reflects the last few dozen.

  Args:
    tflite_model: a float32 TFLite flatbuffer, as bytes.
    recipe: the quantizer's recipe, which says what to quantize and how.
    calibration_inputs: the samples to run, as for run_in_batches().

  Returns:
    The quantized TFLite flatbuffer, as bytes.
  """
  calibrator = CalibrationInterpreter(
    tflite_model,
    mode=CalibrationMode.CALIBRATION_PROFILER_BASED,
    qsv_update_func=min_max_update,
    quantization_recipe=recipe,
  )
  run_model = calibrator.get_signature_runner()
  ((input_name, input_details),) = run_model.get_input_details().items()

  def run_batch(batch):
    (outputs,) = run_model(**{input_name: batch}).values()
    return outputs

  run_in_batches(run_batch, input_details["shape"][0], calibration_inputs)
  result = Quantizer(tflite_model, recipe).quantize(
    calibrator.get_calibration_results(), enable_progress_report=False
  )
  return bytes(result.quantized_model)


def quantize_custom_gru_with_litert_quantizer(tflite_model, calibration_inputs):
  """Quantizes a converted CustomGRU model to int8 with the LiteRT quantizer.

  Calls quantize_with_litert_quantizer() with CUSTOM_GRU_INT8_RECIPE, while the
  interpreters that the quantizer creates can run "tflm.gru" operations.

  Args:
    tflite_model: a float32 TFLite flatbuffer, as bytes, whose operations are
      all "tflm.gru".
    calibration_inputs: the samples to run, as for run_in_batches().

  Returns:
    The quantized TFLite flatbuffer, as bytes.
  """
  with gru_litert_quantizer.interpreter_with_tflm_gru():
    return quantize_with_litert_quantizer(
      tflite_model, CUSTOM_GRU_INT8_RECIPE, calibration_inputs
    )


def format_comparison_row(
  interpreter, model, input_data, predictions, outputs, max_diff, mean_diff
):
  """Formats one row of the interpreter comparison table as aligned columns.

  The text columns are left-aligned and the numeric columns right-aligned, in
  widths that fit the names used in Sections 15 to 22, 28 and 29.
  """
  return (
    f"{interpreter:<13}{model:<40}{input_data:<8}{predictions:<24}"
    f"{outputs:>8}{max_diff:>14}{mean_diff:>14}"
  )


def print_interpreter_comparison_header():
  """Prints the column headings of the interpreter comparison table.

  The columns are: the interpreter, the converted model it ran, the input
  data, the Keras predictions compared against, the number of outputs
  compared, and the maximum and mean absolute difference between the
  interpreter's outputs and the predictions.
  """
  print(
    format_comparison_row(
      "interpreter",
      "model",
      "input",
      "compared with",
      "outputs",
      "max |diff|",
      "mean |diff|",
    )
  )


def print_interpreter_comparison(
  interpreter_name,
  tflite_model_name,
  input_data_name,
  interpreter_outputs,
  predictions_name,
  predictions,
):
  """Prints the max and mean absolute difference between two sets of outputs.

  Prints one row of the table whose column headings
  print_interpreter_comparison_header() prints.

  Args:
    interpreter_name: name of the interpreter that ran the converted model,
      "LiteRT" or "TFLM".
    tflite_model_name: name of the converted model that the interpreter ran,
      e.g. "custom_gru_concrete_tflite".
    input_data_name: name of the input data it ran on, e.g. "x_test".
    interpreter_outputs: the interpreter's outputs.
    predictions_name: name of the Keras predictions compared against, e.g.
      "custom_gru_predictions".
    predictions: the Keras predictions, for the same input data.
  """
  differences = np.abs(interpreter_outputs - predictions)
  print(
    format_comparison_row(
      interpreter_name,
      tflite_model_name,
      input_data_name,
      predictions_name,
      f"{differences.size}",
      f"{differences.max():.6e}",
      f"{differences.mean():.6e}",
    )
  )


# ==============================================================================
# Section 3: CustomGRU layer
#
# CustomGRU, the GRU layer of the CustomGRU example model (Section 4), is
# defined in gru.py, next to this script, and imported in Section 1. It
# re-implements keras.layers.GRU with standard TensorFlow operations and the
# same weight layout. With fused=True (FUSED, Section 1), its loop over the
# time steps is wrapped as the fusable "tflm.gru" operation, whose six inputs
# are the input sequence, initial hidden state, kernel, recurrent kernel,
# input bias and recurrent bias. The gru.py module docstring describes the
# layer in detail.
# ==============================================================================


# ==============================================================================
# Section 4: Example model built from CustomGRU layers
#
# Builds the example model from CustomGRU layers with build_gru_model()
# (Section 2): NUM_GRU_LAYERS stacked layers configured with
# GRU_LAYER_PARAMS, plus fused=FUSED, with input shape (MODEL_BATCH_SIZE,
# NUM_TIMESTEPS, NUM_INPUT_FEATURES). The two example models (Sections 4 and
# 5) are the only models the script trains; the small models of Section 23 are
# only for testing the int8 kernels.
# ==============================================================================

custom_gru_model = build_gru_model(CustomGRU, "custom_gru_model", fused=FUSED)
custom_gru_model.summary()


# ==============================================================================
# Section 5: Example model built from keras.layers.GRU layers
#
# Builds the same example model as Section 4, with the same number of layers,
# layer parameters and input shape, but from the standard keras.layers.GRU
# layer instead of CustomGRU. The CustomGRU model's initial trainable weights
# are then copied into it (the two layers use the same weight layout), so both
# models start training from identical weights and can be compared value for
# value. Only the trainable weights are copied: a stateful CustomGRU also
# holds its carried hidden state as a non-trainable weight, which
# keras.layers.GRU keeps outside its weights.
# ==============================================================================

keras_gru_model = build_gru_model(keras.layers.GRU, "keras_gru_model")
for keras_weight, custom_weight in zip(
  keras_gru_model.trainable_weights,
  custom_gru_model.trainable_weights,
  strict=True,
):
  keras_weight.assign(custom_weight)
keras_gru_model.summary()


# ==============================================================================
# Section 6: Training, validation and test data
#
# Creates synthetic training, validation and test data sets for the example
# models with make_data_set() (Section 2), from one numpy random number
# generator, rng, seeded with RNG_SEED. The generator first draws the target
# projection, then the training, validation and test sets, in that order.
#
# The target projection is a fixed (NUM_INPUT_FEATURES, units) matrix, units
# from GRU_LAYER_PARAMS, drawn from a normal distribution with standard
# deviation 1 / sqrt(NUM_INPUT_FEATURES), so each projected value has about
# the variance of one input value. All three data sets share it, so they
# describe the same task (see make_data_set() for why it is used).
#
# Each input is a random sequence of shape (NUM_TIMESTEPS,
# NUM_INPUT_FEATURES), drawn uniformly from [-1, 1). Each target has shape
# (units,), the shape of the models' output when return_state is False, and
# is computed from its input as
#   target = tanh(mean over time of (input @ target_projection))
# so it depends on the whole input sequence. Targets lie inside (-1, 1), the
# output range of a tanh GRU, but averaging over NUM_TIMESTEPS steps shrinks
# them: with the default settings their standard deviation is about 0.14 and
# none exceeds about 0.6 in magnitude. All three sets come from the same
# distribution.
# ==============================================================================

rng = np.random.default_rng(RNG_SEED)

target_projection = rng.normal(
  scale=1.0 / np.sqrt(NUM_INPUT_FEATURES),
  size=(NUM_INPUT_FEATURES, GRU_LAYER_PARAMS["units"]),
).astype(np.float32)

x_train, y_train = make_data_set(rng, target_projection, NUM_TRAIN_SAMPLES)
x_validation, y_validation = make_data_set(
  rng, target_projection, NUM_VALIDATION_SAMPLES
)
x_test, y_test = make_data_set(rng, target_projection, NUM_TEST_SAMPLES)

print(f"training data:   inputs {x_train.shape}, targets {y_train.shape}")
print(
  f"validation data: inputs {x_validation.shape}, targets {y_validation.shape}"
)
print(f"test data:       inputs {x_test.shape}, targets {y_test.shape}")


# ==============================================================================
# Section 7: Train the CustomGRU model
#
# Trains the CustomGRU model from Section 4 on the Section 6 data with
# train_model() (Section 2): Adam optimizer (LEARNING_RATE), mean squared
# error loss and a mean absolute error metric, NUM_EPOCHS epochs in batches of
# KERAS_BATCH_SIZE, with the Keras random seed reset to RNG_SEED and any
# stateful GRU state reset to zeros first.
# ==============================================================================

custom_gru_history = train_model(
  custom_gru_model, x_train, y_train, x_validation, y_validation
)


# ==============================================================================
# Section 8: Train the keras.layers.GRU model
#
# Trains the keras.layers.GRU model from Section 5 with train_model()
# (Section 2), so it uses the same optimizer, loss, data and training settings
# as the CustomGRU model.
# ==============================================================================

keras_gru_history = train_model(
  keras_gru_model, x_train, y_train, x_validation, y_validation
)


# ==============================================================================
# Section 9: Compare the trained models on the test data
#
# Runs both trained models on the same test data (Section 6) and reports:
#   - each model's error against the test targets: the maximum and mean
#     absolute error over all test outputs;
#   - the difference between the two models' errors, which equals the
#     difference between their outputs, (custom - target) - (keras - target):
#     its maximum and mean absolute value over all test outputs.
#
# Any stateful GRU state is reset to zeros before each model's predictions,
# so both models (and the LiteRT and TFLM runs of Sections 15 to 22, which
# start from zero state) process the test samples in order from the same
# state.
# ==============================================================================

reset_gru_states(custom_gru_model)
custom_gru_predictions = custom_gru_model.predict(
  x_test, batch_size=KERAS_BATCH_SIZE, verbose=0
)
reset_gru_states(keras_gru_model)
keras_gru_predictions = keras_gru_model.predict(
  x_test, batch_size=KERAS_BATCH_SIZE, verbose=0
)

custom_gru_errors = np.abs(custom_gru_predictions - y_test)
keras_gru_errors = np.abs(keras_gru_predictions - y_test)
model_differences = np.abs(custom_gru_predictions - keras_gru_predictions)

print(f"Test data: {x_test.shape[0]} samples, {y_test.size} output values")
print(f"{'':28}{'max':>14}{'mean':>14}")
for label, values in (
  ("custom_gru_model error", custom_gru_errors),
  ("keras_gru_model error", keras_gru_errors),
  ("difference between models", model_differences),
):
  print(f"{label:28}{values.max():14.6e}{values.mean():14.6e}")


# ==============================================================================
# Section 10: Save both trained models and convert them to TFLite
#
# Saves each trained model with model.save() to its fixed file in /tmp
# (CUSTOM_GRU_MODEL_FILE, KERAS_GRU_MODEL_FILE), then loads the model back
# from that file and converts the loaded model to TFLite flatbuffers (float32,
# builtin TFLite operations only, the models' fixed MODEL_BATCH_SIZE input
# batch size) in two ways, with save_and_convert() (Section 2):
#   - convert_to_tflite() traces the model as a tf.function and converts it with
#     tf.lite.TFLiteConverter.from_concrete_functions(). Its results,
#     custom_gru_concrete_tflite and keras_gru_concrete_tflite, are analyzed in
#     Sections 11 and 12, run with LiteRT in Sections 15 and 16 and run with
#     TFLM in Sections 19 and 20.
#   - convert_keras_model_to_tflite() converts the model with the converter's
#     Keras entry point, tf.lite.TFLiteConverter.from_keras_model(). Its
#     results, custom_gru_keras_tflite and keras_gru_keras_tflite, are
#     analyzed in Sections 13 and 14, run with LiteRT in Sections 17 and 18
#     and run with TFLM in Sections 21 and 22.
# Each converted model is also saved to its own fixed file in /tmp
# (CUSTOM_GRU_CONCRETE_TFLITE_FILE, CUSTOM_GRU_KERAS_TFLITE_FILE,
# KERAS_GRU_CONCRETE_TFLITE_FILE, KERAS_GRU_KERAS_TFLITE_FILE), which the
# Analyzer runs read.
# ==============================================================================

custom_gru_concrete_tflite, custom_gru_keras_tflite = save_and_convert(
  custom_gru_model,
  CUSTOM_GRU_MODEL_FILE,
  CUSTOM_GRU_CONCRETE_TFLITE_FILE,
  CUSTOM_GRU_KERAS_TFLITE_FILE,
)
keras_gru_concrete_tflite, keras_gru_keras_tflite = save_and_convert(
  keras_gru_model,
  KERAS_GRU_MODEL_FILE,
  KERAS_GRU_CONCRETE_TFLITE_FILE,
  KERAS_GRU_KERAS_TFLITE_FILE,
)


# ==============================================================================
# Section 11: Analyze the converted CustomGRU model
#
# Prints the name of the file that the CustomGRU model converted with
# from_concrete_functions(), custom_gru_concrete_tflite, was saved to
# (CUSTOM_GRU_CONCRETE_TFLITE_FILE, Section 10), then the structure of the model
# in that file, with tf.lite.experimental.Analyzer: its subgraphs (the main
# graph plus a condition and a body subgraph for each GRU layer's WHILE loop, or
# a single subgraph when the layers are fused), the TFLite operations in each
# subgraph with their input and output tensors, and the model's tensor and
# buffer sizes.
# ==============================================================================

print(f"Analyzing {CUSTOM_GRU_CONCRETE_TFLITE_FILE}")
tf.lite.experimental.Analyzer.analyze(
  model_path=CUSTOM_GRU_CONCRETE_TFLITE_FILE
)


# ==============================================================================
# Section 12: Analyze the converted keras.layers.GRU model
#
# Prints the name of the file that the keras.layers.GRU model converted with
# from_concrete_functions(), keras_gru_concrete_tflite, was saved to
# (KERAS_GRU_CONCRETE_TFLITE_FILE, Section 10), then the structure of the model
# in that file, with tf.lite.experimental.Analyzer, in the same form as Section
# 11.
# ==============================================================================

print(f"Analyzing {KERAS_GRU_CONCRETE_TFLITE_FILE}")
tf.lite.experimental.Analyzer.analyze(model_path=KERAS_GRU_CONCRETE_TFLITE_FILE)


# ==============================================================================
# Section 13: Analyze the from_keras_model() CustomGRU model
#
# Prints the name of the file that the CustomGRU model converted with
# tf.lite.TFLiteConverter.from_keras_model(), custom_gru_keras_tflite, was
# saved to (CUSTOM_GRU_KERAS_TFLITE_FILE, Section 10), then the structure of
# the model in that file, with tf.lite.experimental.Analyzer, in the same form
# as Section 11.
# ==============================================================================

print(f"Analyzing {CUSTOM_GRU_KERAS_TFLITE_FILE}")
tf.lite.experimental.Analyzer.analyze(model_path=CUSTOM_GRU_KERAS_TFLITE_FILE)


# ==============================================================================
# Section 14: Analyze the from_keras_model() keras.layers.GRU model
#
# Prints the name of the file that the keras.layers.GRU model converted with
# tf.lite.TFLiteConverter.from_keras_model(), keras_gru_keras_tflite, was
# saved to (KERAS_GRU_KERAS_TFLITE_FILE, Section 10), then the structure of
# the model in that file, with tf.lite.experimental.Analyzer, in the same form
# as Section 11.
# ==============================================================================

print(f"Analyzing {KERAS_GRU_KERAS_TFLITE_FILE}")
tf.lite.experimental.Analyzer.analyze(model_path=KERAS_GRU_KERAS_TFLITE_FILE)


# ==============================================================================
# Section 15: Run the CustomGRU model with the LiteRT interpreter
#
# Runs the CustomGRU model converted with from_concrete_functions(),
# custom_gru_concrete_tflite (Section 10), on the test data x_test (Section 6)
# with run_with_litert() (Section 2), and reports with
# print_interpreter_comparison() (Section 2) the maximum and mean absolute
# difference between the LiteRT outputs and the CustomGRU model's own Keras
# predictions for x_test, custom_gru_predictions (Section 9). The column
# headings printed first, with print_interpreter_comparison_header() (Section
# 2), head the table of the LiteRT runs that Sections 16 to 18 add rows to.
#
# When the CustomGRU model has fused layers (FUSED, Section 1), the converted
# model contains "tflm.gru" custom operations, which run with the kernel from
# the plugin library loaded by gru.py (Section 1).
# ==============================================================================

custom_gru_concrete_litert_outputs = run_with_litert(
  custom_gru_concrete_tflite, x_test
)
print_interpreter_comparison_header()
print_interpreter_comparison(
  interpreter_name="LiteRT",
  tflite_model_name="custom_gru_concrete_tflite",
  input_data_name="x_test",
  interpreter_outputs=custom_gru_concrete_litert_outputs,
  predictions_name="custom_gru_predictions",
  predictions=custom_gru_predictions,
)


# ==============================================================================
# Section 16: Run the keras.layers.GRU model with the LiteRT interpreter
#
# Runs the keras.layers.GRU model converted with from_concrete_functions(),
# keras_gru_concrete_tflite (Section 10), on the test data x_test with the
# LiteRT interpreter, using the helpers from Section 2, and reports the maximum
# and mean absolute difference between the LiteRT outputs and the
# keras.layers.GRU model's own Keras predictions for x_test,
# keras_gru_predictions (Section 9).
# ==============================================================================

keras_gru_concrete_litert_outputs = run_with_litert(
  keras_gru_concrete_tflite, x_test
)
print_interpreter_comparison(
  interpreter_name="LiteRT",
  tflite_model_name="keras_gru_concrete_tflite",
  input_data_name="x_test",
  interpreter_outputs=keras_gru_concrete_litert_outputs,
  predictions_name="keras_gru_predictions",
  predictions=keras_gru_predictions,
)


# ==============================================================================
# Section 17: Run the from_keras_model() CustomGRU model with LiteRT
#
# Runs the CustomGRU model converted with tf.lite.TFLiteConverter.
# from_keras_model(), custom_gru_keras_tflite (Section 10), on the test data
# x_test with the LiteRT interpreter, using the helpers from Section 2, and
# reports the maximum and mean absolute difference between the LiteRT outputs
# and the CustomGRU model's own Keras predictions for x_test,
# custom_gru_predictions (Section 9).
#
# Fused layers run with the plugin library's kernel, as in Section 15.
# ==============================================================================

custom_gru_keras_litert_outputs = run_with_litert(
  custom_gru_keras_tflite, x_test
)
print_interpreter_comparison(
  interpreter_name="LiteRT",
  tflite_model_name="custom_gru_keras_tflite",
  input_data_name="x_test",
  interpreter_outputs=custom_gru_keras_litert_outputs,
  predictions_name="custom_gru_predictions",
  predictions=custom_gru_predictions,
)


# ==============================================================================
# Section 18: Run the from_keras_model() keras.layers.GRU model with LiteRT
#
# Runs the keras.layers.GRU model converted with tf.lite.TFLiteConverter.
# from_keras_model(), keras_gru_keras_tflite (Section 10), on the test data
# x_test with the LiteRT interpreter, using the helpers from Section 2, and
# reports the maximum and mean absolute difference between the LiteRT outputs
# and the keras.layers.GRU model's own Keras predictions for x_test,
# keras_gru_predictions (Section 9).
# ==============================================================================

keras_gru_keras_litert_outputs = run_with_litert(keras_gru_keras_tflite, x_test)
print_interpreter_comparison(
  interpreter_name="LiteRT",
  tflite_model_name="keras_gru_keras_tflite",
  input_data_name="x_test",
  interpreter_outputs=keras_gru_keras_litert_outputs,
  predictions_name="keras_gru_predictions",
  predictions=keras_gru_predictions,
)


# ==============================================================================
# Section 19: Run the CustomGRU model with the TFLM interpreter
#
# Runs the CustomGRU model converted with from_concrete_functions(),
# custom_gru_concrete_tflite (Section 10), on the test data x_test (Section 6)
# with run_with_tflm() (Section 2), and reports with
# print_interpreter_comparison() (Section 2) the maximum and mean absolute
# difference between the TFLM outputs and the CustomGRU model's own Keras
# predictions for x_test, custom_gru_predictions (Section 9). The column
# headings printed first, with print_interpreter_comparison_header() (Section
# 2), head the table of the TFLM runs that Sections 20 to 22 add rows to.
#
# When the CustomGRU model has fused layers (FUSED, Section 1), the converted
# model contains "tflm.gru" custom operations, which run with TFLM's own GRU
# kernel (tensorflow/lite/micro/kernels/gru.cc).
# ==============================================================================

custom_gru_concrete_tflm_outputs = run_with_tflm(
  "custom_gru_concrete_tflite", custom_gru_concrete_tflite, x_test
)
print_interpreter_comparison_header()
print_interpreter_comparison(
  interpreter_name="TFLM",
  tflite_model_name="custom_gru_concrete_tflite",
  input_data_name="x_test",
  interpreter_outputs=custom_gru_concrete_tflm_outputs,
  predictions_name="custom_gru_predictions",
  predictions=custom_gru_predictions,
)


# ==============================================================================
# Section 20: Run the keras.layers.GRU model with the TFLM interpreter
#
# Runs the keras.layers.GRU model converted with from_concrete_functions(),
# keras_gru_concrete_tflite (Section 10), on the test data x_test with the TFLM
# interpreter, using the helpers from Section 2, and reports the maximum and
# mean absolute difference between the TFLM outputs and the keras.layers.GRU
# model's own Keras predictions for x_test, keras_gru_predictions (Section 9).
# ==============================================================================

keras_gru_concrete_tflm_outputs = run_with_tflm(
  "keras_gru_concrete_tflite", keras_gru_concrete_tflite, x_test
)
print_interpreter_comparison(
  interpreter_name="TFLM",
  tflite_model_name="keras_gru_concrete_tflite",
  input_data_name="x_test",
  interpreter_outputs=keras_gru_concrete_tflm_outputs,
  predictions_name="keras_gru_predictions",
  predictions=keras_gru_predictions,
)


# ==============================================================================
# Section 21: Run the from_keras_model() CustomGRU model with TFLM
#
# Runs the CustomGRU model converted with tf.lite.TFLiteConverter.
# from_keras_model(), custom_gru_keras_tflite (Section 10), on the test data
# x_test with the TFLM interpreter, using the helpers from Section 2, and
# reports the maximum and mean absolute difference between the TFLM outputs
# and the CustomGRU model's own Keras predictions for x_test,
# custom_gru_predictions (Section 9).
#
# Fused layers run with TFLM's own GRU kernel, as in Section 19.
# ==============================================================================

custom_gru_keras_tflm_outputs = run_with_tflm(
  "custom_gru_keras_tflite", custom_gru_keras_tflite, x_test
)
print_interpreter_comparison(
  interpreter_name="TFLM",
  tflite_model_name="custom_gru_keras_tflite",
  input_data_name="x_test",
  interpreter_outputs=custom_gru_keras_tflm_outputs,
  predictions_name="custom_gru_predictions",
  predictions=custom_gru_predictions,
)


# ==============================================================================
# Section 22: Run the from_keras_model() keras.layers.GRU model with TFLM
#
# Runs the keras.layers.GRU model converted with tf.lite.TFLiteConverter.
# from_keras_model(), keras_gru_keras_tflite (Section 10), on the test data
# x_test with the TFLM interpreter, using the helpers from Section 2, and
# reports the maximum and mean absolute difference between the TFLM outputs
# and the keras.layers.GRU model's own Keras predictions for x_test,
# keras_gru_predictions (Section 9).
# ==============================================================================

keras_gru_keras_tflm_outputs = run_with_tflm(
  "keras_gru_keras_tflite", keras_gru_keras_tflite, x_test
)
print_interpreter_comparison(
  interpreter_name="TFLM",
  tflite_model_name="keras_gru_keras_tflite",
  input_data_name="x_test",
  interpreter_outputs=keras_gru_keras_tflm_outputs,
  predictions_name="keras_gru_predictions",
  predictions=keras_gru_predictions,
)


# ==============================================================================
# Section 23: Build the int8 test models
#
# Builds the models that Section 24 tests the int8 "tflm.gru" kernels with,
# using build_test_models.py, next to this script. They are separate from the
# example models of the sections above: small models with one fused CustomGRU
# layer each and random, untrained weights, converted to float32 TFLite models
# and then quantized to int8 by editing them with TFLM's model editor.
#   - quantized_test_models: a valid model for every combination of
#     activation, recurrent activation, reset_after and return_sequences, with
#     sample inputs and the keras.layers.GRU outputs for them.
#   - unsupported_test_models: models with a type, scale or zero point that
#     the kernels do not support.
# The build_test_models.py module docstring describes how and why the models
# are built this way.
# ==============================================================================

quantized_test_models = build_test_models.build_quantized_models()
unsupported_test_models = build_test_models.build_unsupported_models()
print(
  f"Built {len(quantized_test_models)} int8 test models and "
  f"{len(unsupported_test_models)} unsupported int8 test models"
)


# ==============================================================================
# Section 24: Test the int8 kernels with the LiteRT and TFLM interpreters
#
# Runs the Section 23 models with both interpreters, using gru_quant_test.py,
# next to this script, and prints a table for each test:
#   - test_quantized_models(): the LiteRT and TFLM outputs of every valid model
#     must be exactly equal, and close to the keras.layers.GRU outputs.
#   - test_unsupported_models(): both interpreters must refuse every
#     unsupported model. The error messages printed here are expected.
# A test that fails raises AssertionError, which stops the script.
# ==============================================================================

gru_quant_test.test_quantized_models(quantized_test_models)
gru_quant_test.test_unsupported_models(unsupported_test_models)


# ==============================================================================
# Section 25: Quantize the keras.layers.GRU models with the LiteRT quantizer
#
# Makes an int8 version of both converted keras.layers.GRU models,
# keras_gru_concrete_tflite and keras_gru_keras_tflite (Section 10), with
# quantize_with_litert_quantizer() (Section 2), and saves each to its own file
# in /tmp (KERAS_GRU_CONCRETE_INT8_TFLITE_FILE,
# KERAS_GRU_KERAS_INT8_TFLITE_FILE).
#
# The TFLite converter could quantize a model while converting it, but not one
# with WHILE loops, which these models have: it crashes when it runs the model
# to find the ranges of its values. The LiteRT quantizer works on the converted
# float32 model instead, with a recipe for models with such loops,
# KERAS_GRU_INT8_RECIPE (Section 1).
#
# The GRU computation, and the input and output of the model, are int8. The
# hidden state and the sequences that pass between the layers are float32, and
# are converted at every time step. The models of Sections 26 and 27 are int8
# throughout, so the sizes and speeds of the two are not directly comparable.
#
# The scales are chosen from the first NUM_CALIBRATION_SAMPLES training samples,
# here and in Sections 26 and 27. The test data is not used for it, so that the
# comparisons of Sections 28 and 29 include any values outside those ranges.
# ==============================================================================

x_calibration = x_train[:NUM_CALIBRATION_SAMPLES]

keras_gru_concrete_int8_tflite = quantize_with_litert_quantizer(
  keras_gru_concrete_tflite, KERAS_GRU_INT8_RECIPE, x_calibration
)
save_tflite_model(
  "keras_gru_concrete_int8_tflite",
  keras_gru_concrete_int8_tflite,
  KERAS_GRU_CONCRETE_INT8_TFLITE_FILE,
)
keras_gru_keras_int8_tflite = quantize_with_litert_quantizer(
  keras_gru_keras_tflite, KERAS_GRU_INT8_RECIPE, x_calibration
)
save_tflite_model(
  "keras_gru_keras_int8_tflite",
  keras_gru_keras_int8_tflite,
  KERAS_GRU_KERAS_INT8_TFLITE_FILE,
)


# ==============================================================================
# Section 26: Quantize the CustomGRU models with quantize_gru_model()
#
# Makes an int8 version of both converted CustomGRU models,
# custom_gru_concrete_tflite and custom_gru_keras_tflite (Section 10), with
# quantize_gru_model() from build_test_models.py, next to this script, and saves
# each to its own file in /tmp (CUSTOM_GRU_CONCRETE_INT8_TFLITE_FILE,
# CUSTOM_GRU_KERAS_INT8_TFLITE_FILE). It rewrites the "tflm.gru" operations in
# the int8 format of the "tflm.gru" kernels, so the layers must be fused (FUSED,
# Section 1). The converter does not know that format. Section 27 quantizes the
# same models with the LiteRT quantizer.
#
# gru_layer_states(), also from build_test_models.py, computes the hidden states
# of each layer for the calibration samples of Section 25. Their smallest and
# largest value give the scale of that layer's hidden states.
# ==============================================================================

custom_gru_state_ranges = [
  (states.min(), states.max())
  for states in build_test_models.gru_layer_states(
    custom_gru_model, x_calibration
  )
]
calibration_input_range = (x_calibration.min(), x_calibration.max())

custom_gru_concrete_int8_tflite = build_test_models.quantize_gru_model(
  custom_gru_concrete_tflite, calibration_input_range, custom_gru_state_ranges
)
save_tflite_model(
  "custom_gru_concrete_int8_tflite",
  custom_gru_concrete_int8_tflite,
  CUSTOM_GRU_CONCRETE_INT8_TFLITE_FILE,
)
custom_gru_keras_int8_tflite = build_test_models.quantize_gru_model(
  custom_gru_keras_tflite, calibration_input_range, custom_gru_state_ranges
)
save_tflite_model(
  "custom_gru_keras_int8_tflite",
  custom_gru_keras_int8_tflite,
  CUSTOM_GRU_KERAS_INT8_TFLITE_FILE,
)


# ==============================================================================
# Section 27: Quantize the CustomGRU models with the LiteRT quantizer
#
# Makes a second int8 version of both converted CustomGRU models,
# custom_gru_concrete_tflite and custom_gru_keras_tflite (Section 10), with
# quantize_custom_gru_with_litert_quantizer() (Section 2), and saves each to its
# own file in /tmp (CUSTOM_GRU_CONCRETE_LITERT_INT8_TFLITE_FILE,
# CUSTOM_GRU_KERAS_LITERT_INT8_TFLITE_FILE). As in Section 26, the layers must
# be fused (FUSED, Section 1).
#
# The LiteRT quantizer does not support custom operations that it does not know.
# gru_litert_quantizer.py, next to this script, adds what it needs for
# "tflm.gru": the kernel, to run the model on the calibration samples of Section
# 25, and the int8 format of the operation's tensors.
#
# The models have the same format as those of Section 26. What differs is where
# the scale of the hidden states comes from. Here it is the range that the
# quantizer sees, which is that of the operation's output. For the last layer,
# that is only the hidden state after the last time step. Hidden states of the
# earlier time steps that are outside that range are limited to its ends, which
# can make the results less accurate. Section 26 uses the range of the hidden
# states of all time steps.
# ==============================================================================

custom_gru_concrete_litert_int8_tflite = (
  quantize_custom_gru_with_litert_quantizer(
    custom_gru_concrete_tflite, x_calibration
  )
)
save_tflite_model(
  "custom_gru_concrete_litert_int8_tflite",
  custom_gru_concrete_litert_int8_tflite,
  CUSTOM_GRU_CONCRETE_LITERT_INT8_TFLITE_FILE,
)
custom_gru_keras_litert_int8_tflite = quantize_custom_gru_with_litert_quantizer(
  custom_gru_keras_tflite, x_calibration
)
save_tflite_model(
  "custom_gru_keras_litert_int8_tflite",
  custom_gru_keras_litert_int8_tflite,
  CUSTOM_GRU_KERAS_LITERT_INT8_TFLITE_FILE,
)


# ==============================================================================
# Section 28: Run the int8 models with the LiteRT interpreter
#
# Runs the six int8 models of Sections 25 to 27 on the test data x_test
# (Section 6) with run_with_litert() (Section 2), and prints a table like that
# of Sections 15 to 18. Each model is compared with the predictions of the Keras
# model it was made from (Section 9), which are float32, so the differences are
# the total effect of quantization.
# ==============================================================================

# (model name, int8 model, name of the Keras predictions, Keras predictions)
int8_models = (
  (
    "custom_gru_concrete_int8_tflite",
    custom_gru_concrete_int8_tflite,
    "custom_gru_predictions",
    custom_gru_predictions,
  ),
  (
    "custom_gru_concrete_litert_int8_tflite",
    custom_gru_concrete_litert_int8_tflite,
    "custom_gru_predictions",
    custom_gru_predictions,
  ),
  (
    "keras_gru_concrete_int8_tflite",
    keras_gru_concrete_int8_tflite,
    "keras_gru_predictions",
    keras_gru_predictions,
  ),
  (
    "custom_gru_keras_int8_tflite",
    custom_gru_keras_int8_tflite,
    "custom_gru_predictions",
    custom_gru_predictions,
  ),
  (
    "custom_gru_keras_litert_int8_tflite",
    custom_gru_keras_litert_int8_tflite,
    "custom_gru_predictions",
    custom_gru_predictions,
  ),
  (
    "keras_gru_keras_int8_tflite",
    keras_gru_keras_int8_tflite,
    "keras_gru_predictions",
    keras_gru_predictions,
  ),
)

print_interpreter_comparison_header()
for model_name, int8_model, predictions_name, predictions in int8_models:
  print_interpreter_comparison(
    interpreter_name="LiteRT",
    tflite_model_name=model_name,
    input_data_name="x_test",
    interpreter_outputs=run_with_litert(int8_model, x_test),
    predictions_name=predictions_name,
    predictions=predictions,
  )


# ==============================================================================
# Section 29: Run the int8 models with the TFLM interpreter
#
# Runs the same six int8 models as Section 28 on x_test, but with
# run_with_tflm() (Section 2), and prints the same table for TFLM.
# ==============================================================================

print_interpreter_comparison_header()
for model_name, int8_model, predictions_name, predictions in int8_models:
  print_interpreter_comparison(
    interpreter_name="TFLM",
    tflite_model_name=model_name,
    input_data_name="x_test",
    interpreter_outputs=run_with_tflm(model_name, int8_model, x_test),
    predictions_name=predictions_name,
    predictions=predictions,
  )
```

</details>

### gru_notebook_requirements.in

`python/tflite_micro/tflm/ops/gru_notebook_requirements.in`

The Python packages that the notebook needs.

<details>
<summary>Show the code</summary>

```text
# Python packages for gru-notebook only. They are kept apart from
# python/python_requirements.in so that the rest of the repository does not
# depend on TensorFlow. Python 3.11 only, the version gru-notebook runs on.
#
# After changing this list, update gru_notebook_requirements.txt with:
#
#   bazel run //python/tflite_micro/tflm/ops:gru_notebook_requirements.update
#
# ai-edge-litert must be the version of third_party/litert_c_headers, and the one
# that litert-quantizer requires. Each litert-quantizer version works with only
# one ai-edge-litert version, so change the two together.

ai-edge-litert==2.5.0
keras
litert-quantizer==0.13.0
numpy
tensorflow==2.20.0
```

</details>

### model_editor.py

`tensorflow/lite/micro/tools/model_editor.py` (only a part of the file)

The parts of the model editor that `quantize_gru_model()` uses directly: the
buffer and quantization classes, and the functions that remove unused buffers
and read a model.

<details>
<summary>Show the code</summary>

```python
@dataclass
class Buffer:
  """Buffer holding tensor data.

  The index field indicates the buffer's position in the model's buffer array.
  It is automatically populated during:
  - read(): Set from flatbuffer
  - build(): Set during compilation
  - model.buffers.append(): Auto-set to len(model.buffers) - 1

  The index may become stale after:
  - Deleting buffers from model.buffers
  - Reordering buffers in model.buffers

  For append-only workflows (the common case), buffer.index can be trusted.
  """

  data: bytes
  index: Optional[int] = None

  def __len__(self):
    return len(self.data)

  def __bytes__(self):
    return self.data


@dataclass
class Quantization:
  """Quantization parameters helper."""

  scales: Union[float, List[float]]
  zero_points: Union[int, List[int]] = 0
  axis: Optional[int] = None

  def to_tflite(self) -> tflite.QuantizationParametersT:
    """Convert to TFLite schema object."""
    q = tflite.QuantizationParametersT()

    # Normalize to lists
    scales = (
      [self.scales] if isinstance(self.scales, (int, float)) else self.scales
    )
    zeros = (
      [self.zero_points]
      if isinstance(self.zero_points, int)
      else self.zero_points
    )

    q.scale = scales
    q.zeroPoint = zeros
    if self.axis is not None:
      q.quantizedDimension = self.axis

    return q


def prune_buffers(model: Model) -> None:
  """Drop buffers that no tensor references from model.buffers.

  Rebuild the buffer list with only the conventional empty buffer 0
  and the buffers some tensor references, renumbering indices. A model
  built from scratch keeps an empty buffer list and the compiler emits
  only referenced buffers, so pruning matters for models from read(),
  whose buffer list the compiler preserves wholesale.

  Args:
      model: The model to modify in place.
  """
  if not model.buffers:
    return
  referenced = {
    id(tensor.buffer)
    for tensor in iter_tensors(model)
    if tensor.buffer is not None
  }
  survivors = _BufferList()
  survivors.append(model.buffers[0])
  for buffer in model.buffers[1:]:
    if id(buffer) in referenced:
      survivors.append(buffer)
  model.buffers = survivors


def read(buffer: bytes) -> Model:
  """Read a TFLite flatbuffer and return a Model object."""
  fb_model = tflite.ModelT.InitFromPackedBuf(buffer, 0)

  # Create Model wrapping the ModelT; all fields preserved in _fb
  model = Model(_fb=fb_model)

  # An absent vector reads as None. Treat it as empty, as other readers
  # do: the C++ object API leaves out empty vectors when it packs.

  # Create all buffers first (so tensors can reference them)
  for i, fb_buf in enumerate(fb_model.buffers or []):
    buf_data = bytes(fb_buf.data) if fb_buf.data is not None else b''
    buf = Buffer(data=buf_data, index=i)
    model.buffers.append(buf)

  # Read operator codes
  for fb_opcode in fb_model.operatorCodes or []:
    # Create OperatorCode wrapping the OperatorCodeT; all fields preserved in _fb
    opcode = OperatorCode(_fb=fb_opcode)
    model.operator_codes.append(opcode)

  # Read subgraphs
  for sg_idx, fb_sg in enumerate(fb_model.subgraphs or []):
    # Create Subgraph wrapping the SubGraphT; all fields preserved in _fb
    sg = Subgraph(_fb=fb_sg)
    sg._index = sg_idx

    # Read tensors
    for tensor_idx, fb_tensor in enumerate(fb_sg.tensors or []):
      # Resolve buffer reference
      # Buffer 0 is the empty buffer (TFLite convention), so treat it as None
      buf = None if fb_tensor.buffer == 0 else model.buffers[fb_tensor.buffer]

      # Read quantization parameters if present
      quant = None
      if fb_tensor.quantization:
        fb_quant = fb_tensor.quantization
        if fb_quant.scale is not None and len(fb_quant.scale) > 0:
          scales = list(fb_quant.scale)
          # Copy zero_points as-is, don't expand (per review feedback)
          zeros = (
            list(fb_quant.zeroPoint) if fb_quant.zeroPoint is not None else [0]
          )
          # Copy axis if: (1) it's non-zero, or (2) there are multiple scales.
          # This preserves per-channel quant with 1 channel (axis non-zero, 1 scale)
          # while treating default axis=0 with 1 scale as per-tensor (axis=None).
          axis = fb_quant.quantizedDimension
          if axis == 0 and len(scales) == 1:
            axis = None
          quant = Quantization(scales=scales, zero_points=zeros, axis=axis)

      # Create Tensor wrapping the TensorT; all fields preserved in _fb
      tensor = Tensor(_fb=fb_tensor, buffer=buf, quantization=quant)
      tensor._index = tensor_idx

      sg.tensors.append(tensor)

    # Read operators
    for op_idx, fb_op in enumerate(fb_sg.operators or []):
      # Get operator code info
      opcode_obj = model.operator_codes[fb_op.opcodeIndex]

      # Resolve tensor indices to Tensor objects
      inputs = []
      for i in fb_op.inputs if fb_op.inputs is not None else []:
        if i == -1:
          # The schema marks an absent optional input with an index of -1.
          inputs.append(None)
        elif i < 0:
          raise ValueError(f"invalid operator input index {i}.")
        else:
          inputs.append(sg.tensors[i])
      outputs = _resolve_tensors(sg.tensors, fb_op.outputs)

      # Create Operator wrapping the OperatorT; all fields preserved in _fb
      op = Operator(
        _fb=fb_op,
        opcode=opcode_obj.builtin_code,
        inputs=inputs,
        outputs=outputs,
        custom_code=opcode_obj.custom_code,
        opcode_index=fb_op.opcodeIndex,
      )
      op._index = op_idx
      sg.operators.append(op)

    # Read subgraph inputs/outputs
    sg.inputs = _resolve_tensors(sg.tensors, fb_sg.inputs)
    sg.outputs = _resolve_tensors(sg.tensors, fb_sg.outputs)

    model.subgraphs.append(sg)

  # Read metadata
  if fb_model.metadata:
    for entry in fb_model.metadata:
      # Decode metadata name
      name = entry.name
      if isinstance(name, bytes):
        name = name.decode('utf-8')

      # Get metadata value from buffer
      buffer = fb_model.buffers[entry.buffer]
      value = bytes(buffer.data) if buffer.data is not None else b''

      model.metadata[name] = value
      model._metadata_buffers[name] = model.buffers[entry.buffer]

  return model
```

</details>
