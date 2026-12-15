# X-Ray Patched `llama.cpp` Server

This folder contains the C++ telemetry collector (`xray.h`, `xray.cpp`), the SSE event schema (`EVENTS.md`), and the patch (`xray.patch`) for `llama.cpp` that powers **X-Ray mode** in the LLM Inference Visualizer.

## Pinned upstream commit

- Repository: `https://github.com/ggml-org/llama.cpp`
- Pinned commit: `3b4d6ab3f79651935fba1dd93732f29022a7f5f5`

## Rebuild instructions (Windows + CUDA)

1. Clone `llama.cpp` at the pinned commit as a sibling folder next to this repository:
   ```powershell
   git clone https://github.com/ggml-org/llama.cpp.git ..\llama.cpp
   git -C ..\llama.cpp checkout 3b4d6ab3f79651935fba1dd93732f29022a7f5f5
   git -C ..\llama.cpp apply ..\visualizer\xray\xray.patch
   ```
2. Place `xray.h` and `xray.cpp` in a sibling `..\xray\` folder (matching `${CMAKE_SOURCE_DIR}/../xray` in the patch).
3. Open a Visual Studio 2022 Developer PowerShell (`amd64`) and build with CUDA:
   ```powershell
   cmake -S ..\llama.cpp -B ..\llama.cpp\build-xray -G "Visual Studio 17 2022" -A x64 -DGGML_CUDA=ON
   cmake --build ..\llama.cpp\build-xray --config Release --target llama-server --parallel
   ```
4. The patched binary is written to `..\llama.cpp\build-xray\bin\Release\llama-server.exe` and is auto-detected by the visualizer.
