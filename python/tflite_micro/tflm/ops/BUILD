load("//python:py_rules.bzl", "tflm_py_binary", "tflm_py_library")

package(
    default_applicable_licenses = ["//:license"],
    licenses = ["notice"],
)

# CustomGRU, the Keras GRU layer that can be fused as the "tflm.gru" op.
tflm_py_library(
    name = "gru",
    srcs = ["gru.py"],
    deps = [
        "@tflm_pip_deps//keras",
        "@tflm_pip_deps//tensorflow",
    ],
)

tflm_py_binary(
    name = "gru-notebook",
    srcs = ["gru-notebook.py"],
    # The "tflm.gru" TFLite kernel plugin, loaded by the script.
    data = ["//python/tflite_micro/tflm/lite/kernels:libtflm_ops_plugin.so"],
    python_version = "3.11",
    deps = [
        ":gru",
        "//python/tflite_micro:runtime",
        "@tflm_pip_deps//keras",
        "@tflm_pip_deps//numpy",
        "@tflm_pip_deps//tensorflow",
    ],
)
