# LiteRT Opaque C API Headers (`litert_c_headers`)

This directory contains the minimal set of headers from LiteRT needed to
compile LiteRT custom-op kernels that use the opaque kernel interface
(`TfLiteOperator`, `TfLiteOpaqueContext`, `TfLiteOpaqueNode` and
`TfLiteOpaqueTensor`) without depending on LiteRT or TensorFlow at build time.
They are pure C headers, except for the C++ op resolver headers, which are
needed to register a kernel with LiteRT's Python interpreter.

Currently synced to LiteRT **v2.5.0**
(`e12b78b3e474e4e6f35cb9d15258d3f4b6d9c765`).

## Updating Headers

Use `sync.sh` to update the headers from upstream
`https://github.com/google-ai-edge/LiteRT`. All files keep their upstream
paths and are copied verbatim without patching `#include` lines.

```bash
# Sync to the default pinned commit/tag in sync.sh (downloads from GitHub):
./third_party/litert_c_headers/sync.sh

# Sync to a newer LiteRT release tag or commit SHA from GitHub:
./third_party/litert_c_headers/sync.sh --commit v2.6.0

# Sync from a local LiteRT git checkout (at a specific tag or working tree):
./third_party/litert_c_headers/sync.sh --litert-dir /path/to/LiteRT --commit v2.5.0
```

When bumping the default version permanently, update `DEFAULT_LITERT_COMMIT`
in `sync.sh` and the version note above. `HEADERS` in `sync.sh` is the include
closure of `tflite/c/c_api_opaque.h`, `tflite/c/common.h` and
`tflite/mutable_op_resolver.h`, less the two headers that are left out (see
below); update it if a new release changes that closure.

## Contents

- `tflite/c/c_api_opaque.h` and `tflite/core/c/c_api_opaque.h`: Opaque C API
  for accessing tensors, nodes, and contexts in custom ops
  (`TfLiteOpaqueNodeGetInput`, `TfLiteOpaqueTensorDim`,
  `TfLiteOpaqueContextResizeTensor`, ...) and the `TF_LITE_OPAQUE_ENSURE*`
  macros.
- `tflite/core/c/operator.h`: `TfLiteOperator` API (`TfLiteOperatorCreate`,
  `TfLiteOperatorSetInit`, `SetFree`, `SetPrepare`, `SetInvoke` and their
  `WithData` variants).
- `tflite/c/common.h` and `tflite/core/c/common.h`: `TfLiteRegistration`,
  `TfLiteIntArray` and common C types.
- `tflite/builtin_ops.h`, `tflite/converter/core/c/tflite_types.h`,
  `tflite/core/async/c/types.h`, `tflite/core/c/c_api.h` and
  `tflite/core/c/c_api_types.h`: Transitive pure-C headers included by
  `c_api_opaque.h` and `common.h`.
- `tflite/mutable_op_resolver.h` and `tflite/core/api/op_resolver.h` (C++):
  `tflite::MutableOpResolver`, the class that LiteRT's Python
  `InterpreterWithCustomOps` passes to `custom_op_registerers` functions.
- `tflite/core/api/error_reporter.h` and
  `tflite/converter/core/api/error_reporter.h` (C++): Transitive headers
  included by `op_resolver.h`.

Two headers that `mutable_op_resolver.h` includes are left out:
`tflite/util.h`, which needs Abseil, and `tflite/schema/schema_generated.h`,
which is over 1 MB. Code that includes `mutable_op_resolver.h` provides them;
see `python/tflite_micro/tflm/lite/kernels/tflite`, which has a stand-in for
`util.h` with the one function that is used, and a symbolic link to
`tensorflow/lite/micro/schema/schema_generated.h`, which has the same
definitions as LiteRT v2.5.0's.

LiteRT's headers live under `tflite/` rather than `tensorflow/lite/`, so their
paths do not collide with `third_party/tflite_c_headers`. They keep upstream
TensorFlow Lite's `TENSORFLOW_LITE_*` and `TENSORFLOW_COMPILER_MLIR_LITE_*`
include guards, though, so a source file should include headers from only one
of the two directories.

## Build & Runtime Model

- **Compile time**: Custom ops include `tflite/c/c_api_opaque.h`,
  `tflite/c/common.h` and `tflite/mutable_op_resolver.h` (Bazel targets
  `:c_api_opaque`, `:common` and `:mutable_op_resolver`).
- **Load time**: The `TfLiteOpaque*` and `TfLiteOperator*` functions and
  `TfLiteIntArrayCreate()` are left undefined in the custom op library and
  are resolved from the LiteRT or TFLite runtime already loaded into the host
  process. In the LiteRT v2.5.0 Python package, `ai_edge_litert/libLiteRt.so`
  exports them.
- **Version match**: No LiteRT library exports
  `tflite::MutableOpResolver::AddCustom()`, so custom ops define it themselves,
  and it changes an object made by the runtime. These headers must therefore be
  from the same LiteRT version as the runtime that loads the custom ops. With
  another version, registering a custom op can corrupt memory, so check the
  runtime's version first, as `python/tflite_micro/tflm/ops/gru-notebook.py`
  does, and update that check when updating these headers.
