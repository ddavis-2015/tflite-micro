load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

# TFLite kernels for the TFLM custom operations made by
# python/tflite_micro/tflm/ops, using the classic TfLiteRegistration
# interface. Built against the TFLite C API headers only; the TFLite runtime
# provides TfLiteIntArrayCreate() and MutableOpResolver::AddCustom() when the
# kernels are loaded.
cc_library(
    name = "tflm_ops",
    srcs = ["gru.cc"],
    # Keeps the RegisterTflmGru() plugin entry point, which nothing in the
    # build calls, in libtflm_ops_plugin.so.
    alwayslink = True,
    deps = [
        "//tensorflow/lite/micro/kernels:gru_helper",
        "//third_party/tensorflow/lite/c:common",
    ],
)

# The kernels as a plugin library for TensorFlow's TFLite interpreter. Load it
# with ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL) after importing TensorFlow,
# then pass custom_op_registerers=["RegisterTflmGru"] to
# InterpreterWithCustomOps.
cc_binary(
    name = "libtflm_ops_plugin.so",
    linkshared = True,
    deps = [":tflm_ops"],
)
