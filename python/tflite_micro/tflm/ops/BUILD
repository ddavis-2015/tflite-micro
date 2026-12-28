load("//python:py_rules.bzl", "compile_pip_requirements", "tflm_oss_manual_tags", "tflm_py_binary")

package(
    default_applicable_licenses = ["//:license"],
    licenses = ["notice"],
)

# The only target that needs TensorFlow, which it gets from its own set of
# Python packages, @gru_notebook_pip_deps (gru_notebook_requirements.in).
tflm_py_binary(
    name = "gru-notebook",
    srcs = [
        "gru.py",
        "gru-notebook.py",
    ],
    # The "tflm.gru" LiteRT kernel plugin, loaded by gru.py when it is imported.
    data = ["//python/tflite_micro/tflm/lite/kernels:libtflm_ops_plugin.so"],
    main = "gru-notebook.py",
    python_version = "3.11",
    tags = tflm_oss_manual_tags(),
    deps = [
        "//python/tflite_micro:runtime",
        "@gru_notebook_pip_deps//ai_edge_litert",
        "@gru_notebook_pip_deps//keras",
        "@gru_notebook_pip_deps//numpy",
        "@gru_notebook_pip_deps//tensorflow",
    ],
)

compile_pip_requirements(
    name = "gru_notebook_requirements",
    extra_args = ["--allow-unsafe"],
    python_version = "3.11",
    requirements_in = "gru_notebook_requirements.in",
    requirements_txt = "gru_notebook_requirements.txt",
    tags = [
        "manual",
        "notap",
    ],
)
