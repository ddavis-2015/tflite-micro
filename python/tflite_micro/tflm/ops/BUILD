load("//python:py_rules.bzl", "tflm_py_binary")

package(
    default_applicable_licenses = ["//:license"],
    licenses = ["notice"],
)

tflm_py_binary(
    name = "gru-notebook",
    srcs = ["gru-notebook.py"],
    # The "tflm.gru" TFLite kernel plugin, loaded by the script.
    data = ["//python/tflite_micro/tflm/lite/kernels:libtflm_ops_plugin.so"],
    python_version = "3.11",
    deps = [
        "//python/tflite_micro:runtime",
        "@tflm_pip_deps//keras",
        "@tflm_pip_deps//numpy",
        "@tflm_pip_deps//tensorflow",
    ],
)
