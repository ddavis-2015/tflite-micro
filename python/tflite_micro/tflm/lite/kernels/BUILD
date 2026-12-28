load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

# LiteRT kernels for the TFLM custom operations made by
# python/tflite_micro/tflm/ops, using the LiteRT opaque kernel interface
# (TfLiteOperator). Built against the LiteRT C headers in
# third_party/litert_c_headers and the two headers in tflite/ that those
# include: a stand-in for util.h, and schema_generated.h, a symbolic link to
# TFLM's own copy, which has the same definitions as LiteRT's. LiteRT's
# libLiteRt.so provides the TfLiteOpaque* and TfLiteOperator* functions when
# the kernels are loaded, and misc_utils.cc defines the functions that LiteRT
# does not export.
cc_library(
    name = "tflm_ops",
    srcs = [
        "gru.cc",
        "misc_utils.cc",
    ],
    hdrs = [
        "tflite/schema/schema_generated.h",
        "tflite/util.h",
    ],
    copts = [
        # As for the TFLM kernels: flexbuffers.h then needs nothing from the
        # compiled FlatBuffers library, only its headers.
        "-DFLATBUFFERS_LOCALE_INDEPENDENT=0",
        # Keeps the functions of misc_utils.cc private to the plugin, so that
        # they are not mixed up with those of another TFLite runtime in the
        # process.
        "-fvisibility=hidden",
    ],
    includes = ["."],
    # Keeps the RegisterTflmGru() plugin entry point, which nothing in the
    # build calls, in libtflm_ops_plugin.so.
    alwayslink = True,
    deps = [
        "//tensorflow/lite/micro/kernels:gru_helper",
        "//third_party/flatbuffers:runtime_cc",
        "//third_party/litert_c_headers:c_api_opaque",
        "//third_party/litert_c_headers:common",
        "//third_party/litert_c_headers:mutable_op_resolver",
    ],
)

# The kernels as a plugin library for LiteRT's Python interpreter. Load it
# with ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL) after importing
# ai_edge_litert, which loads libLiteRt.so, then pass
# custom_op_registerers=["RegisterTflmGru"] to
# ai_edge_litert.interpreter.InterpreterWithCustomOps. The LiteRT version must
# be that of third_party/litert_c_headers, and the plugin cannot check it, so
# check it before loading the plugin.
cc_binary(
    name = "libtflm_ops_plugin.so",
    linkshared = True,
    deps = [":tflm_ops"],
)
