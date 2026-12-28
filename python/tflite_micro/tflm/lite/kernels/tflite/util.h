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

// Stands in for LiteRT's tflite/util.h, which tflite/mutable_op_resolver.h
// includes for this one function but which needs Abseil. Defined in
// misc_utils.cc.

#ifndef PYTHON_TFLITE_MICRO_TFLM_LITE_KERNELS_TFLITE_UTIL_H_
#define PYTHON_TFLITE_MICRO_TFLM_LITE_KERNELS_TFLITE_UTIL_H_

#include <stddef.h>

#include <initializer_list>

namespace tflite {

size_t CombineHashes(std::initializer_list<size_t> hashes);

}  // namespace tflite

#endif  // PYTHON_TFLITE_MICRO_TFLM_LITE_KERNELS_TFLITE_UTIL_H_
