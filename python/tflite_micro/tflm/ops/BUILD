load("//python:py_rules.bzl", "tflm_py_binary")

package(
    default_applicable_licenses = ["//:license"],
    licenses = ["notice"],
)

tflm_py_binary(
    name = "gru-notebook",
    srcs = ["gru-notebook.py"],
    python_version = "3.11",
    deps = [
        "@tflm_pip_deps//ai_edge_litert",
        "@tflm_pip_deps//keras",
        "@tflm_pip_deps//numpy",
        "@tflm_pip_deps//tensorflow",
    ],
)
