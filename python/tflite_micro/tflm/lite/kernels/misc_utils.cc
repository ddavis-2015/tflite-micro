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
