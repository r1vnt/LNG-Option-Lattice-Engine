# Hardware & Toolchain Specification

Recorded on `2026-12-27` for reproducible CPU, multithreaded C++, and CUDA benchmark reporting.

## Compute Hardware

| Component | Specification |
|---|---|
| **GPU** | NVIDIA GeForce RTX 3060 (Ampere, `sm_86`, Compute Capability `8.6`, 28 SMs) |
| **VRAM** | 12 GB GDDR6 (`12,288 MiB`) |
| **CPU** | Intel(R) Core(TM) i5-10400F @ 2.90 GHz |
| **CPU Cores / Threads** | 6 physical cores / 12 logical threads |
| **System RAM** | 32 GB (`31.94 GiB` usable) |
| **Operating System** | Windows 11 (`10.0.26300`) |

## Drivers & Software Toolchain

| Component | Version / Status |
|---|---|
| **NVIDIA Driver** | `581.29` (driver max CUDA `13.0`) |
| **PyTorch** | `2.11.0+cu128` (CUDA runtime `12.8`, `torch.cuda.is_available() == True`) |
| **CUDA Toolkit (`nvcc`)** | Not yet installed on `PATH` *(install CUDA Toolkit 12.x + MSVC Build Tools before compiling native `.cu` kernels)* |
| **CMake** | `4.4.4` |
| **C++ Compiler (`PATH`)** | `g++ 16.2.0` (MSYS2 UCRT64) |
| **Python** | `3.14.3` (local system); `environment.yml` also defines a reproducible Conda `Python 3.11` environment |
