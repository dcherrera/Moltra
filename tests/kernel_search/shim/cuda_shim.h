/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/* Host-compiler stand-ins for the CUDA builtins the foundry kernels use, so the kernel
 * search can syntax-check a candidate on a machine with no nvcc:
 *   c++ -std=c++14 -fsyntax-only -include tests/kernel_search/shim/cuda_shim.h -x c++ <file.cu>
 * Types and signatures only; nothing here is meant to run. */
#pragma once
#include <math.h>
#include <stddef.h>
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__
#define __launch_bounds__(...)
#define __align__(n)
#define __restrict__
struct uint2 { unsigned x, y; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct int2 { int x, y; };
struct int4 { int x, y, z, w; };
struct uint4 { unsigned x, y, z, w; };
struct dim3s { unsigned x, y, z; };
static dim3s threadIdx, blockIdx, blockDim, gridDim;
template <class T> T __ldg(const T *p) { return *p; }
inline float __fmaf_rn(float a, float b, float c) { return a * b + c; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __int_as_float(int v) { float f; __builtin_memcpy(&f, &v, 4); return f; }
inline float __int_as_float(unsigned v) { float f; __builtin_memcpy(&f, &v, 4); return f; }
inline float __uint_as_float(unsigned v) { float f; __builtin_memcpy(&f, &v, 4); return f; }
inline int __float_as_int(float f) { int v; __builtin_memcpy(&v, &f, 4); return v; }
inline unsigned __float_as_uint(float f) { unsigned v; __builtin_memcpy(&v, &f, 4); return v; }
template <class T> T __shfl_down(T v, int) { return v; }
template <class T> T __shfl_xor(T v, int) { return v; }
template <class T> T __shfl(T v, int) { return v; }
inline void __syncthreads() {}
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
inline float __expf(float x) { return expf(x); }
inline float __frcp_rn(float x) { return 1.0f / x; }
inline unsigned __byte_perm(unsigned a, unsigned b, unsigned s) { return a ^ b ^ s; }
inline int2 make_int2(int a, int b) { return int2{a, b}; }
inline float4 make_float4(float a, float b, float c, float d) { return float4{a, b, c, d}; }
inline float2 make_float2(float a, float b) { return float2{a, b}; }
template <class T> T atomicAdd(T *p, T v) { T o = *p; *p += v; return o; }
