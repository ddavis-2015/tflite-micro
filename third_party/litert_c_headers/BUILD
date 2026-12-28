load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

cc_library(
    name = "litert_c_headers",
    hdrs = glob(["tflite/**/*.h"]),
    includes = ["."],
)

# The entry points for LiteRT opaque custom kernels.
cc_library(
    name = "c_api_opaque",
    hdrs = ["tflite/c/c_api_opaque.h"],
    deps = [":litert_c_headers"],
)

cc_library(
    name = "common",
    hdrs = ["tflite/c/common.h"],
    deps = [":litert_c_headers"],
)

# C++. The user must provide tflite/util.h and tflite/schema/schema_generated.h
# (see README.md).
cc_library(
    name = "mutable_op_resolver",
    hdrs = ["tflite/mutable_op_resolver.h"],
    deps = [":litert_c_headers"],
)
