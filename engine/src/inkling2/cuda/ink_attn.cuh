// engine/src/inkling2/cuda/ink_attn.cuh - Fused RelPos + Per-Query Sink Flash-GQA (24:8, head_dim=128) + Paged SWA/Global KV (FP16 & FP8)
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Exact Inkling-2-Mini Attention Invariants:
//   - 24 Q heads, 8 KV heads (3:1 GQA), head_dim = 128, zero RoPE
//   - 40 SWA-1024 visits (sliding window = 1024 -> valid keys have 0 <= q_pos - k_pos < 1024)
//   -  8 Global visits (phys layers 5, 11, 17, 23 -> valid keys have 0 <= k_pos <= q_pos)
//   - Relative position bias: rel_proj_pad [16, 1025] (col 1024 = 0.0f), dist = clamp(q_pos - k_pos, 0, 1024),
//     bias = dot16(r[q, h], rel_proj_pad[:, dist])!
//   - Per-query attention sink folded algebraically EXACTLY into online softmax:
//     Initialize m = sink[q, h], l = 1.0f, acc = 0.0f -> exp(s - m) / (exp(sink - m) + sum exp(s_k - m))!
//   - Supports:
//       * Single-slot & multi-slot continuous batching (B = 1..64) with FP16 or FP8 E4M3 KV!
//       * Tree-16 speculative verify (each tree node attends committed prefix [0..p0-1] + its exact tree ancestors!)
//       * Fast Split-K FlashDecoding for high SM occupancy on RTX 5090 (170 SMs)!
#pragma once

#include "ink_cuda.cuh"
#include <cuda_fp8.h>

namespace strata::ink {

// ---- KV Cache Representation (Native GPU FP16, FP8 E4M3, K8V8 INT8, and K8V4 INT8/INT4!) ----
enum class InkKvDtype : int {
    FP16 = 0,
    FP8  = 1,
    K8V8 = 2,
    K8V4 = 3,
};

inline size_t ink_kv_bytes_per_visit_pos(InkKvDtype dt) noexcept {
    if (dt == InkKvDtype::FP16) return (size_t)kInkKVDim * 4u;
    if (dt == InkKvDtype::K8V4) return (size_t)kInkKVDim + ((size_t)kInkKVDim / 2u) + (size_t)(2 * kInkKVHeads * 4);
    return (size_t)kInkKVDim * 2u + (size_t)(2 * kInkKVHeads * 4);  // FP8 or K8V8
}

// Per-visit KV cache descriptor passed by value to attention kernels (CUDA-Graph friendly!)
// Supports zero-copy Host KV Offloading: global tokens [0..dev_cap-1] live in VRAM and [dev_cap..cap_pos-1]
// live in mapped pinned host RAM (cudaHostAllocMapped + cudaHostGetDevicePointer) so lossless FP16 KV never OOMs!
struct InkKvVisitDesc {
    __half*  k_f16;      // [max_slots, dev_cap, 8, 128] (kv_fmt == 0)
    __half*  v_f16;
    uint8_t* k_f8;       // [max_slots, dev_cap, 8, 128] (FP8 E4M3 / K8V8 int8 / K8V4 int8)
    uint8_t* v_f8;       // [max_slots, dev_cap, 8, 128] (FP8 / K8V8) or [max_slots, dev_cap, 8, 64] (K8V4 packed 4-bit)
    float*   k_sc;       // [max_slots, dev_cap, 8] per-head FP32 scale
    float*   v_sc;
    __half*  h_k_f16;    // Mapped pinned host K [max_slots, host_cap, 8, 128] (global visits only)
    __half*  h_v_f16;
    uint8_t* h_k_f8;
    uint8_t* h_v_f8;
    float*   h_k_sc;
    float*   h_v_sc;
    int      cap_pos;    // SWA: swa_ring; Global: dev_cap + host_cap (total allocated elastic capacity <= max_ctx)
    int      dev_cap;    // Global: VRAM-resident prefix [0..dev_cap-1]; 0 when 100% host-offloaded
    int      host_cap;   // Global: mapped pinned host tail [dev_cap..dev_cap+host_cap-1]; 0 when VRAM-only
    bool     is_swa;
    uint8_t  kv_fmt;     // 0=FP16, 1=FP8, 2=K8V8, 3=K8V4
};

// Unified inline 4-dim KV loader for all 4 formats (FP16 / FP8 / K8V8 / K8V4) + transparent Host KV Offload!
__device__ __forceinline__ void ink_kv_load4(
    const InkKvVisitDesc& kv, int sl, int p_idx, int kh, int lane, float4& kv4, float4& vv4) {
    const bool use_host = (!kv.is_swa && kv.host_cap > 0 && p_idx >= kv.dev_cap);
    const int stride = use_host ? kv.host_cap : (kv.host_cap > 0 ? kv.dev_cap : kv.cap_pos);
    const int pos_l  = use_host ? (p_idx - kv.dev_cap) : p_idx;
    const size_t hbase = ((size_t)sl * stride + pos_l) * kInkKVHeads + kh;
    const size_t base  = hbase * kInkHeadDim + (size_t)lane * 4;
    if (kv.kv_fmt == 0) {
        const __half* pk = use_host ? kv.h_k_f16 : kv.k_f16;
        const __half* pv = use_host ? kv.h_v_f16 : kv.v_f16;
        const uint2 k2 = *(const uint2*)(pk + base);
        const uint2 v2 = *(const uint2*)(pv + base);
        const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k2.x));
        const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k2.y));
        const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v2.x));
        const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v2.y));
        kv4 = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
        vv4 = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
    } else if (kv.kv_fmt == 1) {
        const uint8_t* pk = use_host ? kv.h_k_f8 : kv.k_f8;
        const uint8_t* pv = use_host ? kv.h_v_f8 : kv.v_f8;
        const float sk = (use_host ? kv.h_k_sc : kv.k_sc)[hbase];
        const float sv = (use_host ? kv.h_v_sc : kv.v_sc)[hbase];
        const uint32_t k4 = *(const uint32_t*)(pk + base);
        const uint32_t v4 = *(const uint32_t*)(pv + base);
        const float4 kf = e4m3x4_to_f32x4(k4);
        const float4 vf = e4m3x4_to_f32x4(v4);
        kv4 = make_float4(kf.x * sk, kf.y * sk, kf.z * sk, kf.w * sk);
        vv4 = make_float4(vf.x * sv, vf.y * sv, vf.z * sv, vf.w * sv);
    } else if (kv.kv_fmt == 2) {
        const uint8_t* pk = use_host ? kv.h_k_f8 : kv.k_f8;
        const uint8_t* pv = use_host ? kv.h_v_f8 : kv.v_f8;
        const float sk = (use_host ? kv.h_k_sc : kv.k_sc)[hbase];
        const float sv = (use_host ? kv.h_v_sc : kv.v_sc)[hbase];
        const uint32_t k4 = *(const uint32_t*)(pk + base);
        const uint32_t v4 = *(const uint32_t*)(pv + base);
        kv4 = make_float4((float)(int8_t)(k4 & 0xFFu) * sk, (float)(int8_t)((k4 >> 8) & 0xFFu) * sk,
                          (float)(int8_t)((k4 >> 16) & 0xFFu) * sk, (float)(int8_t)(k4 >> 24) * sk);
        vv4 = make_float4((float)(int8_t)(v4 & 0xFFu) * sv, (float)(int8_t)((v4 >> 8) & 0xFFu) * sv,
                          (float)(int8_t)((v4 >> 16) & 0xFFu) * sv, (float)(int8_t)(v4 >> 24) * sv);
    } else {
        const uint8_t* pk = use_host ? kv.h_k_f8 : kv.k_f8;
        const uint8_t* pv = use_host ? kv.h_v_f8 : kv.v_f8;
        const float sk = (use_host ? kv.h_k_sc : kv.k_sc)[hbase];
        const float sv = (use_host ? kv.h_v_sc : kv.v_sc)[hbase];
        const uint32_t k4 = *(const uint32_t*)(pk + base);
        kv4 = make_float4((float)(int8_t)(k4 & 0xFFu) * sk, (float)(int8_t)((k4 >> 8) & 0xFFu) * sk,
                          (float)(int8_t)((k4 >> 16) & 0xFFu) * sk, (float)(int8_t)(k4 >> 24) * sk);
        const uint16_t vp = *(const uint16_t*)(pv + hbase * (kInkHeadDim / 2) + (size_t)lane * 2);
        const int v0 = (int)(vp & 0xFu) - 8;
        const int v1 = (int)((vp >> 4) & 0xFu) - 8;
        const int v2 = (int)((vp >> 8) & 0xFu) - 8;
        const int v3 = (int)((vp >> 12) & 0xFu) - 8;
        vv4 = make_float4((float)v0 * sv, (float)v1 * sv, (float)v2 * sv, (float)v3 * sv);
    }
}

// Compile-time format + host-segment loader for the split-K decode loop: the format branch and
// use_host test are hoisted out of the per-key loop, and HOST selects the mapped host tail directly.
template <int FMT, bool HOST>
__device__ __forceinline__ void ink_kv_load4_seg(
    const InkKvVisitDesc& kv, int sl, int p_idx, int kh, int lane, float4& kv4, float4& vv4) {
    const int stride = HOST ? kv.host_cap : (kv.host_cap > 0 ? kv.dev_cap : kv.cap_pos);
    const int pos_l  = HOST ? (p_idx - kv.dev_cap) : p_idx;
    const size_t hbase = ((size_t)sl * stride + pos_l) * kInkKVHeads + kh;
    const size_t base  = hbase * kInkHeadDim + (size_t)lane * 4;
    if constexpr (FMT == 0) {
        const __half* pk = HOST ? kv.h_k_f16 : kv.k_f16;
        const __half* pv = HOST ? kv.h_v_f16 : kv.v_f16;
        const uint2 k2 = *(const uint2*)(pk + base);
        const uint2 v2 = *(const uint2*)(pv + base);
        const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k2.x));
        const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k2.y));
        const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v2.x));
        const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v2.y));
        kv4 = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
        vv4 = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
    } else if constexpr (FMT == 1) {
        const uint8_t* pk = HOST ? kv.h_k_f8 : kv.k_f8;
        const uint8_t* pv = HOST ? kv.h_v_f8 : kv.v_f8;
        const float sk = (HOST ? kv.h_k_sc : kv.k_sc)[hbase];
        const float sv = (HOST ? kv.h_v_sc : kv.v_sc)[hbase];
        const uint32_t k4 = *(const uint32_t*)(pk + base);
        const uint32_t v4 = *(const uint32_t*)(pv + base);
        const float4 kf = e4m3x4_to_f32x4(k4);
        const float4 vf = e4m3x4_to_f32x4(v4);
        kv4 = make_float4(kf.x * sk, kf.y * sk, kf.z * sk, kf.w * sk);
        vv4 = make_float4(vf.x * sv, vf.y * sv, vf.z * sv, vf.w * sv);
    } else if constexpr (FMT == 2) {
        const uint8_t* pk = HOST ? kv.h_k_f8 : kv.k_f8;
        const uint8_t* pv = HOST ? kv.h_v_f8 : kv.v_f8;
        const float sk = (HOST ? kv.h_k_sc : kv.k_sc)[hbase];
        const float sv = (HOST ? kv.h_v_sc : kv.v_sc)[hbase];
        const uint32_t k4 = *(const uint32_t*)(pk + base);
        const uint32_t v4 = *(const uint32_t*)(pv + base);
        kv4 = make_float4((float)(int8_t)(k4 & 0xFFu) * sk, (float)(int8_t)((k4 >> 8) & 0xFFu) * sk,
                          (float)(int8_t)((k4 >> 16) & 0xFFu) * sk, (float)(int8_t)(k4 >> 24) * sk);
        vv4 = make_float4((float)(int8_t)(v4 & 0xFFu) * sv, (float)(int8_t)((v4 >> 8) & 0xFFu) * sv,
                          (float)(int8_t)((v4 >> 16) & 0xFFu) * sv, (float)(int8_t)(v4 >> 24) * sv);
    } else {
        const uint8_t* pk = HOST ? kv.h_k_f8 : kv.k_f8;
        const uint8_t* pv = HOST ? kv.h_v_f8 : kv.v_f8;
        const float sk = (HOST ? kv.h_k_sc : kv.k_sc)[hbase];
        const float sv = (HOST ? kv.h_v_sc : kv.v_sc)[hbase];
        const uint32_t k4 = *(const uint32_t*)(pk + base);
        kv4 = make_float4((float)(int8_t)(k4 & 0xFFu) * sk, (float)(int8_t)((k4 >> 8) & 0xFFu) * sk,
                          (float)(int8_t)((k4 >> 16) & 0xFFu) * sk, (float)(int8_t)(k4 >> 24) * sk);
        const uint16_t vp = *(const uint16_t*)(pv + hbase * (kInkHeadDim / 2) + (size_t)lane * 2);
        const int v0 = (int)(vp & 0xFu) - 8;
        const int v1 = (int)((vp >> 4) & 0xFu) - 8;
        const int v2 = (int)((vp >> 8) & 0xFu) - 8;
        const int v3 = (int)((vp >> 12) & 0xFu) - 8;
        vv4 = make_float4((float)v0 * sv, (float)v1 * sv, (float)v2 * sv, (float)v3 * sv);
    }
}

template <int FMT, bool HOST>
__device__ __forceinline__ bool ink_splitk_load_one(
    const InkKvVisitDesc& kv, int sl, int kh, int lane, int m,
    const float* tree_k, const float* tree_v, const uint8_t* tree_anc, int tp0, int kp,
    float4& kv4, float4& vv4) {
    if (tree_k && kp >= tp0) {
        const int anc_node = (int)tree_anc[m * kInkMaxTreeDepth + (kp - tp0)];
        const size_t tbase = ((size_t)anc_node * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
        kv4 = *(const float4*)(tree_k + tbase);
        vv4 = *(const float4*)(tree_v + tbase);
        return true;
    }
    if (!kv.is_swa && (kp < 0 || kp >= kv.cap_pos)) return false;
    const int p_idx = kv.is_swa ? (kp % kv.cap_pos) : kp;
    ink_kv_load4_seg<FMT, HOST>(kv, sl, p_idx, kh, lane, kv4, vv4);
    return true;
}

template <int FMT, bool HOST, class Attend>
__device__ __forceinline__ void ink_splitk_walk_range(
    const InkKvVisitDesc& kv, int sl, int kh, int lane, int m,
    const float* tree_k, const float* tree_v, const uint8_t* tree_anc, int tp0,
    int kp_beg, int kp_end, Attend& attend) {
    for (int kp = kp_beg; kp < kp_end; kp += 4) {
        float4 k0, v0;
        if (ink_splitk_load_one<FMT, HOST>(kv, sl, kh, lane, m, tree_k, tree_v, tree_anc, tp0, kp, k0, v0))
            attend(k0, v0, kp, false);
    }
}

// Tight FP16 committed-KV walk: precomputed pointers, ring index instead of kp % cap_pos, and
// segments split at dev_cap (host tail) and at dist = kInkRelExtent (rel bias hoisted to a constant).
template <bool HOST, bool OLD, bool SWA, class Attend>
__device__ __forceinline__ void ink_attn_walk_f16_seg(
    const InkKvVisitDesc& kv, int sl, int kh, int lane, int kp_beg, int kp_end, Attend& attend) {
    if (kp_beg >= kp_end) return;
    const int cap = kv.cap_pos;
    const int stride = HOST ? kv.host_cap : (kv.host_cap > 0 ? kv.dev_cap : cap);
    const int pos0 = HOST ? (kp_beg - kv.dev_cap) : (SWA ? (kp_beg % cap) : kp_beg);
    const size_t off = (((size_t)sl * stride + (size_t)pos0) * kInkKVHeads + (size_t)kh) * kInkHeadDim + (size_t)lane * 4;
    const __half* pk = (HOST ? kv.h_k_f16 : kv.k_f16) + off;
    const __half* pv = (HOST ? kv.h_v_f16 : kv.v_f16) + off;
    const ptrdiff_t step = (ptrdiff_t)(4 * kInkKVHeads * kInkHeadDim);
    const ptrdiff_t wrap = (ptrdiff_t)((size_t)cap * kInkKVHeads * kInkHeadDim);
    int pr = SWA ? pos0 : 0;
    for (int kp = kp_beg; kp < kp_end; kp += 4) {
        const uint2 k2 = *(const uint2*)(pk);
        const uint2 v2 = *(const uint2*)(pv);
        const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k2.x));
        const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k2.y));
        const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v2.x));
        const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v2.y));
        const float4 kv4 = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
        const float4 vv4 = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
        attend(kv4, vv4, kp, OLD);
        pk += step;
        pv += step;
        if constexpr (SWA) {
            pr += 4;
            if (pr >= cap) { pr -= cap; pk -= wrap; pv -= wrap; }
        }
    }
}

template <class Attend>
__device__ __forceinline__ void ink_attn_walk_f16_committed(
    const InkKvVisitDesc& kv, int sl, int kh, int lane, int kp0, int kp_end, int qp, Attend& attend) {
    if (kp0 >= kp_end) return;
    if (kv.is_swa) {
        ink_attn_walk_f16_seg<false, false, true>(kv, sl, kh, lane, kp0, kp_end, attend);
        return;
    }
    const int T = max(0, qp - kInkRelExtent + 1);
    const int D = (kv.host_cap > 0) ? kv.dev_cap : 0x7fffffff;
    int a = kp0, d = kp0;
    if (T > kp0) {
        const long long st = ((long long)T - kp0 + 3) / 4;
        const long long k = (long long)kp0 + 4 * st;
        a = (int)(k < (long long)kp_end ? k : (long long)kp_end);
    }
    if (D > kp0) {
        const long long st = ((long long)D - kp0 + 3) / 4;
        const long long k = (long long)kp0 + 4 * st;
        d = (int)(k < (long long)kp_end ? k : (long long)kp_end);
    }
    const int b1 = a < d ? a : d;
    const int b2 = a < d ? d : a;
    auto seg = [&](int kb, int ke) {
        if (kb >= ke) return;
        const bool host = (kb >= D);
        const bool old = (kb < T);
        if (host) {
            if (old) ink_attn_walk_f16_seg<true, true, false>(kv, sl, kh, lane, kb, ke, attend);
            else     ink_attn_walk_f16_seg<true, false, false>(kv, sl, kh, lane, kb, ke, attend);
        } else {
            if (old) ink_attn_walk_f16_seg<false, true, false>(kv, sl, kh, lane, kb, ke, attend);
            else     ink_attn_walk_f16_seg<false, false, false>(kv, sl, kh, lane, kb, ke, attend);
        }
    };
    seg(kp0, b1);
    seg(b1, b2);
    seg(b2, kp_end);
}

// Tight FP8 committed-KV walk: same precomputed pointer / ring-index / segment hoisting as F16,
// with the fast E4M3x4 conversion and per-position scale pointers advanced in step.
template <bool HOST, bool OLD, bool SWA, class Attend>
__device__ __forceinline__ void ink_attn_walk_f8_seg(
    const InkKvVisitDesc& kv, int sl, int kh, int lane, int kp_beg, int kp_end, Attend& attend) {
    if (kp_beg >= kp_end) return;
    const int cap = kv.cap_pos;
    const int stride = HOST ? kv.host_cap : (kv.host_cap > 0 ? kv.dev_cap : cap);
    const int pos0 = HOST ? (kp_beg - kv.dev_cap) : (SWA ? (kp_beg % cap) : kp_beg);
    const size_t hbase = (((size_t)sl * stride + (size_t)pos0) * kInkKVHeads + (size_t)kh);
    const size_t off = hbase * kInkHeadDim + (size_t)lane * 4;
    const uint8_t* pk = (HOST ? kv.h_k_f8 : kv.k_f8) + off;
    const uint8_t* pv = (HOST ? kv.h_v_f8 : kv.v_f8) + off;
    const float* skp = (HOST ? kv.h_k_sc : kv.k_sc) + hbase;
    const float* svp = (HOST ? kv.h_v_sc : kv.v_sc) + hbase;
    const ptrdiff_t step = (ptrdiff_t)(4 * kInkKVHeads * kInkHeadDim);
    const ptrdiff_t wrap = (ptrdiff_t)((size_t)cap * kInkKVHeads * kInkHeadDim);
    const ptrdiff_t step_sc = (ptrdiff_t)(4 * kInkKVHeads);
    const ptrdiff_t wrap_sc = (ptrdiff_t)((size_t)cap * kInkKVHeads);
    int pr = SWA ? pos0 : 0;
    for (int kp = kp_beg; kp < kp_end; kp += 4) {
        const uint32_t k4 = *(const uint32_t*)(pk);
        const uint32_t v4 = *(const uint32_t*)(pv);
        const float sk = *skp;
        const float sv = *svp;
        const float4 kf = e4m3x4_to_f32x4(k4);
        const float4 vf = e4m3x4_to_f32x4(v4);
        const float4 kv4 = make_float4(kf.x * sk, kf.y * sk, kf.z * sk, kf.w * sk);
        const float4 vv4 = make_float4(vf.x * sv, vf.y * sv, vf.z * sv, vf.w * sv);
        attend(kv4, vv4, kp, OLD);
        pk += step;
        pv += step;
        skp += step_sc;
        svp += step_sc;
        if constexpr (SWA) {
            pr += 4;
            if (pr >= cap) { pr -= cap; pk -= wrap; pv -= wrap; skp -= wrap_sc; svp -= wrap_sc; }
        }
    }
}

template <class Attend>
__device__ __forceinline__ void ink_attn_walk_f8_committed(
    const InkKvVisitDesc& kv, int sl, int kh, int lane, int kp0, int kp_end, int qp, Attend& attend) {
    if (kp0 >= kp_end) return;
    if (kv.is_swa) {
        ink_attn_walk_f8_seg<false, false, true>(kv, sl, kh, lane, kp0, kp_end, attend);
        return;
    }
    const int T = max(0, qp - kInkRelExtent + 1);
    const int D = (kv.host_cap > 0) ? kv.dev_cap : 0x7fffffff;
    int a = kp0, d = kp0;
    if (T > kp0) {
        const long long st = ((long long)T - kp0 + 3) / 4;
        const long long k = (long long)kp0 + 4 * st;
        a = (int)(k < (long long)kp_end ? k : (long long)kp_end);
    }
    if (D > kp0) {
        const long long st = ((long long)D - kp0 + 3) / 4;
        const long long k = (long long)kp0 + 4 * st;
        d = (int)(k < (long long)kp_end ? k : (long long)kp_end);
    }
    const int b1 = a < d ? a : d;
    const int b2 = a < d ? d : a;
    auto seg = [&](int kb, int ke) {
        if (kb >= ke) return;
        const bool host = (kb >= D);
        const bool old = (kb < T);
        if (host) {
            if (old) ink_attn_walk_f8_seg<true, true, false>(kv, sl, kh, lane, kb, ke, attend);
            else     ink_attn_walk_f8_seg<true, false, false>(kv, sl, kh, lane, kb, ke, attend);
        } else {
            if (old) ink_attn_walk_f8_seg<false, true, false>(kv, sl, kh, lane, kb, ke, attend);
            else     ink_attn_walk_f8_seg<false, false, false>(kv, sl, kh, lane, kb, ke, attend);
        }
    };
    seg(kp0, b1);
    seg(b1, b2);
    seg(b2, kp_end);
}

template <int FMT, class Attend>
__device__ __forceinline__ void ink_attn_walk_gen_committed(
    const InkKvVisitDesc& kv, int sl, int kh, int lane, int kp0, int kp_end, Attend& attend) {
    if (kp0 >= kp_end) return;
    if constexpr (FMT == 1) {
        if (kv.is_swa) {
            ink_attn_walk_f8_seg<false, false, true>(kv, sl, kh, lane, kp0, kp_end, attend);
            return;
        }
        int host_start = kp_end;
        if (kv.host_cap > 0) {
            if (kp0 >= kv.dev_cap) {
                host_start = kp0;
            } else {
                const long long steps = ((long long)kv.dev_cap - kp0 + 3) / 4;
                const long long hs = (long long)kp0 + 4 * steps;
                host_start = (int)(hs < (long long)kp_end ? hs : (long long)kp_end);
            }
        }
        ink_attn_walk_f8_seg<false, false, false>(kv, sl, kh, lane, kp0, host_start, attend);
        if (host_start < kp_end)
            ink_attn_walk_f8_seg<true, false, false>(kv, sl, kh, lane, host_start, kp_end, attend);
        return;
    }
    int host_start = kp_end;
    if (!kv.is_swa && kv.host_cap > 0) {
        if (kp0 >= kv.dev_cap) {
            host_start = kp0;
        } else {
            const long long steps = ((long long)kv.dev_cap - kp0 + 3) / 4;
            const long long hs = (long long)kp0 + 4 * steps;
            host_start = (int)(hs < (long long)kp_end ? hs : (long long)kp_end);
        }
    }
    ink_splitk_walk_range<FMT, false>(kv, sl, kh, lane, 0, nullptr, nullptr, nullptr, 0, kp0, host_start, attend);
    if (host_start < kp_end)
        ink_splitk_walk_range<FMT, true>(kv, sl, kh, lane, 0, nullptr, nullptr, nullptr, 0, host_start, kp_end, attend);
}

template <int FMT, class Attend>
__device__ __forceinline__ void ink_splitk_walk(
    const InkKvVisitDesc& kv, int sl, int kh, int lane, int m,
    int s_beg, int s_end, int warp,
    const float* tree_k, const float* tree_v, const uint8_t* tree_anc, int tp0, int qp,
    Attend& attend) {
    const int kp0 = s_beg + warp;
    if (kp0 >= s_end) return;
    int committed_end = s_end;
    if (tree_k && tp0 > kp0) {
        const long long st = ((long long)tp0 - kp0 + 3) / 4;
        const long long k = (long long)kp0 + 4 * st;
        committed_end = (int)(k < (long long)s_end ? k : (long long)s_end);
    } else if (tree_k) {
        committed_end = kp0;
    }
    if (!kv.is_swa) committed_end = min(committed_end, kv.cap_pos);
    if (committed_end > kp0) {
        if constexpr (FMT == 0) ink_attn_walk_f16_committed(kv, sl, kh, lane, kp0, committed_end, qp, attend);
        else ink_attn_walk_gen_committed<FMT>(kv, sl, kh, lane, kp0, committed_end, attend);
    }
    if (tree_k && committed_end < s_end) {
        for (int kp = committed_end; kp < s_end; kp += 4) {
            if (kv.is_swa && (qp - kp) >= kInkSwaWin) continue;
            const int anc_node = (int)tree_anc[m * kInkMaxTreeDepth + (kp - tp0)];
            const size_t tbase = ((size_t)anc_node * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
            const float4 kv4 = *(const float4*)(tree_k + tbase);
            const float4 vv4 = *(const float4*)(tree_v + tbase);
            attend(kv4, vv4, kp, false);
        }
    }
}

// Unified 128-thread per-head KV store (all 4 formats + transparent Host KV Offload + FP16 overflow clamp!)
__device__ __forceinline__ void ink_kv_store_128(
    const InkKvVisitDesc& kv, int sl, int p_idx, int kh, int tid, float val, bool is_k, float sh[4]) {
    const bool use_host = (!kv.is_swa && kv.host_cap > 0 && p_idx >= kv.dev_cap);
    const int stride = use_host ? kv.host_cap : (kv.host_cap > 0 ? kv.dev_cap : kv.cap_pos);
    const int pos_l  = use_host ? (p_idx - kv.dev_cap) : p_idx;
    const size_t hbase = ((size_t)sl * stride + pos_l) * kInkKVHeads + kh;
    const size_t base  = hbase * kInkHeadDim;
    if (kv.kv_fmt == 0) {
        __half* dst = is_k ? (use_host ? kv.h_k_f16 : kv.k_f16) : (use_host ? kv.h_v_f16 : kv.v_f16);
        dst[base + tid] = __float2half_rn(fminf(fmaxf(val, -65504.0f), 65504.0f));
        return;
    }
    float mv = warp_max(fabsf(val));
    if ((tid & 31) == 0) sh[tid >> 5] = mv;
    __syncthreads();
    const float am = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
    uint8_t* dst8 = is_k ? (use_host ? kv.h_k_f8 : kv.k_f8) : (use_host ? kv.h_v_f8 : kv.v_f8);
    float* dst_sc = is_k ? (use_host ? kv.h_k_sc : kv.k_sc) : (use_host ? kv.h_v_sc : kv.v_sc);
    if (kv.kv_fmt == 1) {
        const float sc = am > 0.0f ? (am * (1.0f / 448.0f)) : 1.0f;
        const __nv_fp8_e4m3 qv(fminf(fmaxf(val / sc, -448.0f), 448.0f));
        dst8[base + tid] = qv.__x;
        if (tid == 0) dst_sc[hbase] = sc;
    } else if (kv.kv_fmt == 2 || is_k) {
        const float sc = am > 0.0f ? (am * (1.0f / 127.0f)) : 1.0f;
        const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
        const int8_t qv = (int8_t)max(-127, min(127, __float2int_rn(val * inv)));
        dst8[base + tid] = (uint8_t)qv;
        if (tid == 0) dst_sc[hbase] = sc;
    } else {
        // K8V4: V quantized to signed 4-bit [-7..+7] biased by +8 -> [1..15], two dims packed per byte!
        const float sc = am > 0.0f ? (am * (1.0f / 7.0f)) : 1.0f;
        const float inv = am > 0.0f ? (7.0f / am) : 0.0f;
        const uint32_t q = (uint32_t)(max(-7, min(7, __float2int_rn(val * inv))) + 8);
        const uint32_t q_hi = __shfl_xor_sync(0xFFFFFFFFu, q, 1);
        if ((tid & 1) == 0) {
            dst8[hbase * (kInkHeadDim / 2) + (tid >> 1)] = (uint8_t)((q & 0xFu) | ((q_hi & 0xFu) << 4));
        }
        if (tid == 0) dst_sc[hbase] = sc;
    }
}

// Write K, V [M, 8, 128] FP32 into KV cache at positions pos_arr[m] for slot_arr[m]
// (For SWA, writes to ring index pos % cap_pos; for Global, guards 0 <= pos < cap_pos to prevent CUDA error 700!).
__global__ void __launch_bounds__(128) k_ink_kv_write(
    const float* __restrict__ k_in,     // [M, 8, 128]
    const float* __restrict__ v_in,     // [M, 8, 128]
    const int32_t* __restrict__ slots,  // [M] (null -> slot0)
    int slot0,
    const int32_t* __restrict__ pos,    // [M]
    InkKvVisitDesc kv,
    int M) {
    const int m = blockIdx.y;
    const int h = blockIdx.x;  // 0..7
    const int d = threadIdx.x; // 0..127
    if (m >= M || h >= kInkKVHeads) return;

    const int sl = slots ? slots[m] : slot0;
    const int p = pos[m];
    if (p < 0 || (!kv.is_swa && p >= kv.cap_pos)) return;
    const int p_idx = kv.is_swa ? (p % kv.cap_pos) : p;
    const float kv_val = k_in[((size_t)m * kInkKVHeads + h) * kInkHeadDim + d];
    const float vv_val = v_in[((size_t)m * kInkKVHeads + h) * kInkHeadDim + d];
    __shared__ float sk[4], sv[4];
    ink_kv_store_128(kv, sl, p_idx, h, d, kv_val, true, sk);
    ink_kv_store_128(kv, sl, p_idx, h, d, vv_val, false, sv);
}

// ---- FUSED 1-Launch Post-QKV Kernel (K/V ShortConv4 + Q/K/V/R Clip + V RMSNorm + Global Tau + KV Write/Stage!) ----
// Collapses 4 launches + 2 D2D memcpys into ONE launch for M=1 decode, B=1..64 batched, and Tree-16 verify!
// Grid: (64 blocks = 24 Q + 8 K + 8 V + 24 R, M tokens), Block: 128 threads (1 dim/thread!)
__global__ void __launch_bounds__(128) k_ink_post_qkv_fused(
    float* __restrict__ q,                 // [M, 24, 128] in/out
    const float* __restrict__ q_scale, int q_scale_elems,
    const float* __restrict__ k_raw,       // [M, 8, 128]
    const float* __restrict__ v_raw,       // [M, 8, 128]
    const float* __restrict__ sw_k,        // [1024, 4]
    const float* __restrict__ sw_v,        // [1024, 4]
    const float* __restrict__ k_dyn,       // [M, 8, 4] or nullptr
    const float* __restrict__ v_dyn,       // [M, 8, 4] or nullptr
    float* __restrict__ hist_k_pool,       // [max_slots, 3, 1024]
    float* __restrict__ hist_v_pool,       // [max_slots, 3, 1024]
    float* __restrict__ k_out,             // [M, 8, 128] (written in tree mode for tree_k!)
    float* __restrict__ v_out,             // [M, 8, 128] (written in tree mode for tree_v!)
    float* __restrict__ r,                 // [M, 24, 16] in/out
    const float* __restrict__ r_scale, int r_scale_elems,
    const int32_t* __restrict__ slots,     // [M] (null -> slot0)
    int slot0,
    const int32_t* __restrict__ pos_arr,   // [M]
    const int8_t* __restrict__ lag_idx,    // [M, 3] (tree mode only!)
    float* __restrict__ stage_k,           // [16, 1024] (tree mode only!)
    float* __restrict__ stage_v,           // [16, 1024] (tree mode only!)
    float* __restrict__ stage_sconv,       // [16, kInkSconvCh] (tree mode only!)
    InkKvVisitDesc kv,
    bool is_global,
    int mode,                              // 0 = single-tok M=1, 1 = batched B=1..64, 2 = Tree-16 verify
    int M) {
    INK_PDL_WAIT();   // PERF-STEP: first statement on every path (programmatic dependent launch)
    const int m = blockIdx.y;
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;  // 0..127
    if (m >= M) return;

    float tau = 1.0f;
    if (is_global) {
        const float ratio = (float)(pos_arr[m] + 1) * (1.0f / (float)kInkLogFloor);
        tau = 1.0f + kInkLogAlpha * logf(fmaxf(1.0f, ratio));
    }

    __shared__ float sh[8];
    if (blk < 24) {
        const int h = blk;
        float* qp = q + ((size_t)m * kInkHeads + h) * kInkHeadDim;
        float val = qp[tid];
        if (q_scale) {
            const int si = (q_scale_elems == kInkHeadDim) ? tid : (h * kInkHeadDim + tid);
            val *= q_scale[si];
        }
        float ss = block_sum(val * val, sh);
        const float factor = fminf(1.0f, kInkQkClip / (sqrtf(ss) + 1e-6f)) * tau;
        qp[tid] = val * factor;
    } else if (blk < 40) {
        const bool is_k = (blk < 32);
        const int kh = is_k ? (blk - 24) : (blk - 32);
        const int c  = kh * kInkHeadDim + tid;
        const int sl = (mode == 1 && slots) ? slots[m] : slot0;
        const float* raw = is_k ? k_raw : v_raw;
        const float* swp = is_k ? sw_k : sw_v;
        const float* dyn = is_k ? k_dyn : v_dyn;
        float* hist = (is_k ? hist_k_pool : hist_v_pool) + (size_t)sl * 3 * kInkKVDim;

        const float cur = raw[(size_t)m * kInkKVDim + c];
        float h0, h1, h2;
        if (mode == 2) {
            auto fetch = [&](int idx) -> float {
                return idx >= 0 ? raw[(size_t)idx * kInkKVDim + c] : hist[(size_t)(3 + idx) * kInkKVDim + c];
            };
            h2 = fetch((int)lag_idx[m * 3 + 0]);
            h1 = fetch((int)lag_idx[m * 3 + 1]);
            h0 = fetch((int)lag_idx[m * 3 + 2]);
            if (stage_sconv) stage_sconv[(size_t)m * kInkSconvCh + (is_k ? 0 : kInkKVDim) + c] = cur;
        } else {
            h0 = hist[0 * kInkKVDim + c];
            h1 = hist[1 * kInkKVDim + c];
            h2 = hist[2 * kInkKVDim + c];
            hist[0 * kInkKVDim + c] = h1;
            hist[1 * kInkKVDim + c] = h2;
            hist[2 * kInkKVDim + c] = cur;
        }
        const float4 sw = reinterpret_cast<const float4*>(swp)[c];
        float acc = h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w;
        const float sc_conv = dyn ? (1.0f / 3.0f) : 0.44721359549995793f;
        if (dyn) {
            const float4 dt = reinterpret_cast<const float4*>(dyn + ((size_t)m * kInkKVHeads + kh) * 4)[0];
            acc += cur * dt.x + h2 * dt.y + h1 * dt.z + h0 * dt.w;
        }
        float val = (cur + acc) * sc_conv;

        // K: L2 clip; V: parameterless RMSNorm
        float ss = block_sum(val * val, sh);
        if (is_k) {
            val *= fminf(1.0f, kInkQkClip / (sqrtf(ss) + 1e-6f));
        } else {
            val *= rsqrtf(ss * (1.0f / (float)kInkHeadDim) + kInkRmsEps);
        }

        if (mode == 2) {
            // Round to the committed KV format so tree_k/tree_v match committed KV reads bit for bit.
            float kv_val = val;
            if (kv.kv_fmt == 0) {
                kv_val = __half2float(__float2half_rn(fminf(fmaxf(val, -65504.0f), 65504.0f)));
            } else if (kv.kv_fmt == 1) {
                const float mv = warp_max(fabsf(val));
                if ((tid & 31) == 0) sh[tid >> 5] = mv;
                __syncthreads();
                const float am = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
                const float sc = am > 0.0f ? (am * (1.0f / 448.0f)) : 1.0f;
                const __nv_fp8_e4m3 qv(fminf(fmaxf(val / sc, -448.0f), 448.0f));
                kv_val = e4m3_to_f32(qv.__x) * sc;
            }
            (is_k ? k_out : v_out)[(size_t)m * kInkKVDim + c] = kv_val;
            (is_k ? stage_k : stage_v)[(size_t)m * kInkKVDim + c] = val;
        } else {
            // Direct write into KV cache (FP16 / FP8 / K8V8 / K8V4) with defensive OOB guard!
            const int p = pos_arr[m];
            if (p >= 0 && (kv.is_swa || p < kv.cap_pos)) {
                const int p_idx = kv.is_swa ? (p % kv.cap_pos) : p;
                ink_kv_store_128(kv, sl, p_idx, kh, tid, val, is_k, sh);
            }
        }
    } else if (blk < 64) {
        if (tid < kInkDRel) {
            const int h = blk - 40;
            float* rp = r + ((size_t)m * kInkHeads + h) * kInkDRel;
            float val = rp[tid];
            if (r_scale) {
                const int si = (r_scale_elems == kInkDRel) ? tid : (h * kInkDRel + tid);
                val *= r_scale[si];
            }
            float ss = val * val;
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) ss += __shfl_xor_sync(0x0000FFFFu, ss, o);
            const float factor = fminf(1.0f, kInkRelClip / (sqrtf(ss) + 1e-6f)) * tau;
            rp[tid] = val * factor;
        }
    }
}

// ---- Precompute relative-position bias table for a batch of M queries:
//      rel_table[m, h, dist] = sum_{c=0..15} r[m, h, c] * rel_proj_pad[c, dist] for dist in 0..1024!
//      Grid: (16 distance tiles of 64, M tokens), Block: 128 threads (2 heads x 64 distances per pass, 12 passes).
//      Each block loads one 4 KiB rel_proj tile once and reuses it for all 24 heads (the old 24 blocks each
//      streamed all 64 KiB of rel_proj).
__global__ void __launch_bounds__(128) k_ink_rel_table(
    const float* __restrict__ r,          // [M, 24, 16]
    const float* __restrict__ rel_proj,   // [16, 1024] F32 (note: col 1024 is implicitly 0.0f!)
    float* __restrict__ table,            // [M, 24, 1025] F32
    int M) {
    INK_PDL_WAIT();   // PERF-STEP: first statement on every path (programmatic dependent launch)
    const int tile = blockIdx.x;
    const int m = blockIdx.y;
    if (m >= M || tile * 64 >= kInkRelExtent) return;
    const int tid = threadIdx.x;
    __shared__ float srel[kInkDRel][64];
    __shared__ float sr[kInkHeads][kInkDRel];
    for (int i = tid; i < kInkDRel * 64; i += 128) {
        const int c = i >> 6, d = i & 63;
        srel[c][d] = rel_proj[(size_t)c * kInkRelExtent + tile * 64 + d];
    }
    for (int i = tid; i < kInkHeads * kInkDRel; i += 128) {
        const int h = i / kInkDRel, c = i % kInkDRel;
        sr[h][c] = r[((size_t)m * kInkHeads + h) * kInkDRel + c];
    }
    __syncthreads();
    const int dl = tid & 63;
    const int hstart = tid >> 6;
    float rv[kInkDRel];
#pragma unroll
    for (int c = 0; c < kInkDRel; ++c) rv[c] = srel[c][dl];
#pragma unroll
    for (int k = 0; k < kInkHeads / 2; ++k) {
        const int h = hstart + 2 * k;
        float acc = 0.0f;
#pragma unroll
        for (int c = 0; c < kInkDRel; ++c) acc = fmaf(sr[h][c], rv[c], acc);
        table[((size_t)m * kInkHeads + h) * (kInkRelExtent + 1) + tile * 64 + dl] = acc;
    }
    if (tid == 0)
        for (int h = 0; h < kInkHeads; ++h)
            table[((size_t)m * kInkHeads + h) * (kInkRelExtent + 1) + kInkRelExtent] = 0.0f;
}

// The same table for the first `max_dist` distances only (RTX 50 fast mode, the multi-chain verify: positions are < cur_max_pos + 1, the rest is never read).
// A separate kernel on purpose: the shipped k_ink_rel_table above stays instruction-for-instruction what it was.
__global__ void __launch_bounds__(256) k_ink_rel_table_md(
    const float* __restrict__ r,
    const float* __restrict__ rel_proj,
    float* __restrict__ table,
    int M,
    int max_dist) {
    INK_PDL_WAIT();   // PERF-STEP: first statement on every path (programmatic dependent launch)
    const int m = blockIdx.y;
    const int h = blockIdx.x;
    if (m >= M || h >= kInkHeads) return;
    __shared__ float sr[kInkDRel];
    if (threadIdx.x < kInkDRel) sr[threadIdx.x] = r[((size_t)m * kInkHeads + h) * kInkDRel + threadIdx.x];
    __syncthreads();

    float* dst = table + ((size_t)m * kInkHeads + h) * (kInkRelExtent + 1);
    const int d_lim = min(max_dist, kInkRelExtent);
    for (int d = threadIdx.x; d < d_lim; d += 256) {
        float acc = 0.0f;
#pragma unroll
        for (int c = 0; c < kInkDRel; ++c) {
            acc = fmaf(sr[c], rel_proj[(size_t)c * kInkRelExtent + d], acc);
        }
        dst[d] = acc;
    }
    if (threadIdx.x == 0) dst[kInkRelExtent] = 0.0f;
}

// ---- High-Speed Flash-GQA Kernel (Unified for Decode, Batched Decode B=1..64, Prefill, AND Tree-16 Verify!) ----
// One block of 128 threads (4 warps) per (query_idx m, q_head h) — OR Split-K when kv_len is large!
// Each thread owns 1 dimension d in 0..127 (or 4 warps cooperate over K tiles, 4 dims/lane)!
// WAIT: Using 1 warp (32 lanes, 4 dims/lane = float4!) per K-split -> 4 warps = 4-way K-parallelism inside ONE block!
// Let's verify that!
//   - 4 warps = 128 threads per block:
//   - Each warp holds its OWN independent online-softmax state (m_w, l_w, acc_w[4]) over stride-4 keys (k = k0 + warp, k0 + warp + 4, ...)!
//   - Each lane (0..31) holds 4 contiguous dims (d = 4*lane .. 4*lane+3) -> 128-bit float4 / half4 loads!!
//   - Inside the inner loop over keys, dot(q, k) is a single 5-step warp reduction (NO __syncthreads() in the hot loop!!)!
//   - At the end of the K-loop, ONE tiny 4-warp online-softmax merge in shared memory + fold per-query sink + multiply by sigmoid(gate_attn)!
// THAT IS INSANELY FAST!! Zero shared-memory syncs inside the inner loop, 100% coalesced 128-bit loads, and exact online softmax!

__global__ void __launch_bounds__(128) k_ink_flash_gqa(
    const float* __restrict__ q,          // [M, 24, 128]
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    const float* __restrict__ sinks,      // [M, 24]
    const float* __restrict__ gate_attn,  // [M, 24, 128] (optional: fused * sigmoid(gate_attn)!)
    InkKvVisitDesc kv,
    const int32_t* __restrict__ slots,    // [M] (null -> slot 0)
    const int32_t* __restrict__ q_pos,    // [M] query position of each token m
    // Optional tree verify fields (nullptr for normal decode/prefill/batched):
    const float* __restrict__ tree_k,     // [M, 8, 128] current batch's K (uncommitted tree nodes)
    const float* __restrict__ tree_v,     // [M, 8, 128] current batch's V
    const uint8_t* __restrict__ tree_anc, // [M, 16] ancestor node indices for node m (depth+1 entries)
    const uint8_t* __restrict__ tree_dep, // [M] depth of node m in tree (0..15)
    int tree_p0,                          // committed prefix length before tree root (prefix keys = [0..tree_p0-1])
    float* __restrict__ out,              // [M, 24, 128]
    int M) {
    const int m = blockIdx.y;
    const int h = blockIdx.x;  // 0..23
    if (m >= M || h >= kInkHeads) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31 -> dims 4*lane .. 4*lane+3
    const int kh   = h / 3;      // 24:8 GQA (3 Q heads per KV head!)
    const int sl   = slots ? slots[m] : 0;
    const int qp   = q_pos[m];
    const float scale = 0.08838834764831845f;  // 1 / sqrt(128)

    const float4 qv = *(const float4*)(q + ((size_t)m * kInkHeads + h) * kInkHeadDim + lane * 4);
    const float* rt = rel_table + ((size_t)m * kInkHeads + h) * (kInkRelExtent + 1);

    const int tp0 = tree_k ? q_pos[0] : tree_p0;
    // Determine valid committed KV range [k_start, k_end)
    const int k_start = kv.is_swa ? max(0, qp - kInkSwaWin + 1) : 0;
    const int k_end   = tree_k ? tp0 : (qp + 1);

    // Each of 4 warps maintains its own online-softmax accumulator!
    // Warp 0 initializes with the per-query sink (m = sink, l = 1.0f); warps 1..3 start empty (m = -inf, l = 0.0f)!
    float mw = (warp == 0) ? sinks[(size_t)m * kInkHeads + h] : -1e30f;
    float lw = (warp == 0) ? 1.0f : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    auto attend_kv = [&](float4 kv4, float4 vv4, int k_pos) {
        float dot = qv.x * kv4.x + qv.y * kv4.y + qv.z * kv4.z + qv.w * kv4.w;
        dot = warp_sum(dot) * scale;
        const int dist = min(max(qp - k_pos, 0), kInkRelExtent);
        const float sc = dot + rt[dist];
        const float m_new = fmaxf(mw, sc);
        const float alpha = __expf(mw - m_new);
        const float p = __expf(sc - m_new);
        lw = lw * alpha + p;
        a0 = a0 * alpha + p * vv4.x;
        a1 = a1 * alpha + p * vv4.y;
        a2 = a2 * alpha + p * vv4.z;
        a3 = a3 * alpha + p * vv4.w;
        mw = m_new;
    };

    // 1. Committed KV cache loop (stride 4 across the 4 warps)
    const int k_end_safe = kv.is_swa ? k_end : min(k_end, kv.cap_pos);
    for (int kp = k_start + warp; kp < k_end_safe; kp += 4) {
        const int p_idx = kv.is_swa ? (kp % kv.cap_pos) : kp;
        float4 kv4, vv4;
        ink_kv_load4(kv, sl, p_idx, kh, lane, kv4, vv4);
        attend_kv(kv4, vv4, kp);
    }

    // 2. Tree-32 ancestor keys (only when tree_k != nullptr)
    if (tree_k) {
        const int dep = (int)tree_dep[m];
        for (int d_i = warp; d_i <= dep; d_i += 4) {
            const int anc_node = (int)tree_anc[m * kInkMaxTreeDepth + d_i];
            const int kp = tp0 + d_i;
            if (kv.is_swa && (qp - kp) >= kInkSwaWin) continue;
            const size_t tbase = ((size_t)anc_node * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
            const float4 kv4 = *(const float4*)(tree_k + tbase);
            const float4 vv4 = *(const float4*)(tree_v + tbase);
            attend_kv(kv4, vv4, kp);
        }
    }

    // 3. Merge the 4 warps' online-softmax accumulators in shared memory!
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_a[4][kInkHeadDim];
    if (lane == 0) {
        sm_m[warp] = mw;
        sm_l[warp] = lw;
    }
    sm_a[warp][lane * 4 + 0] = a0;
    sm_a[warp][lane * 4 + 1] = a1;
    sm_a[warp][lane * 4 + 2] = a2;
    sm_a[warp][lane * 4 + 3] = a3;
    __syncthreads();

    if (warp == 0) {
        float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = sm_l[0] > 0.0f ? __expf(sm_m[0] - mg) : 0.0f;
        float w1 = sm_l[1] > 0.0f ? __expf(sm_m[1] - mg) : 0.0f;
        float w2 = sm_l[2] > 0.0f ? __expf(sm_m[2] - mg) : 0.0f;
        float w3 = sm_l[3] > 0.0f ? __expf(sm_m[3] - mg) : 0.0f;
        const float l_tot = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        const float inv_l = 1.0f / l_tot;

        const size_t obase = ((size_t)m * kInkHeads + h) * kInkHeadDim + lane * 4;
        float o0 = (sm_a[0][lane * 4 + 0] * w0 + sm_a[1][lane * 4 + 0] * w1 + sm_a[2][lane * 4 + 0] * w2 + sm_a[3][lane * 4 + 0] * w3) * inv_l;
        float o1 = (sm_a[0][lane * 4 + 1] * w0 + sm_a[1][lane * 4 + 1] * w1 + sm_a[2][lane * 4 + 1] * w2 + sm_a[3][lane * 4 + 1] * w3) * inv_l;
        float o2 = (sm_a[0][lane * 4 + 2] * w0 + sm_a[1][lane * 4 + 2] * w1 + sm_a[2][lane * 4 + 2] * w2 + sm_a[3][lane * 4 + 2] * w3) * inv_l;
        float o3 = (sm_a[0][lane * 4 + 3] * w0 + sm_a[1][lane * 4 + 3] * w1 + sm_a[2][lane * 4 + 3] * w2 + sm_a[3][lane * 4 + 3] * w3) * inv_l;

        if (gate_attn) {
            const float4 gv = *(const float4*)(gate_attn + obase);
            o0 *= 1.0f / (1.0f + __expf(-gv.x));
            o1 *= 1.0f / (1.0f + __expf(-gv.y));
            o2 *= 1.0f / (1.0f + __expf(-gv.z));
            o3 *= 1.0f / (1.0f + __expf(-gv.w));
        }
        *(float4*)(out + obase) = make_float4(o0, o1, o2, o3);
    }
}

// ============================================================================
// Adaptive Split-K FlashDecoding with 3-Head GQA KV Sharing (up to 32 splits -> 256 CTAs on M=1 -> saturates sm_75..sm_120!)
// ============================================================================
constexpr int kInkAttnSplits = 8;
constexpr int kInkAttnMaxSplits = 32;

__global__ void __launch_bounds__(128) k_ink_flash_gqa_splitk(
    const float* __restrict__ q,          // [M, 24, 128]
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    const float* __restrict__ sinks,      // [M, 24]
    InkKvVisitDesc kv,
    const int32_t* __restrict__ slots,    // [M] (null -> slot0)
    int slot0,
    const int32_t* __restrict__ q_pos,    // [M]
    const float* __restrict__ tree_k,     // [M, 8, 128] optional
    const float* __restrict__ tree_v,     // [M, 8, 128] optional
    const uint8_t* __restrict__ tree_anc, // [M, 16]
    const uint8_t* __restrict__ tree_dep, // [M]
    int tree_p0,
    float* __restrict__ part_m,           // [M, 24, n_splits]
    float* __restrict__ part_l,           // [M, 24, n_splits]
    float* __restrict__ part_o,           // [M, 24, n_splits, 128]
    int M,
    int n_splits = kInkAttnSplits) {
    INK_PDL_WAIT();   // PERF-STEP: first statement on every path (programmatic dependent launch)
    const int kh = blockIdx.x;  // 0..7
    const int sp = blockIdx.y;  // 0..n_splits-1
    const int m  = blockIdx.z;  // 0..M-1
    if (kh >= kInkKVHeads || sp >= n_splits || m >= M) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;  // 0..3
    const int lane = tid & 31;  // 0..31 -> dims 4*lane .. 4*lane+3
    const int sl   = slots ? slots[m] : slot0;
    const int qp   = q_pos[m];
    const float scale = 0.08838834764831845f;

    const int h0 = 3 * kh;
    const float4 qv0 = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 0) * kInkHeadDim + lane * 4);
    const float4 qv1 = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 1) * kInkHeadDim + lane * 4);
    const float4 qv2 = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 2) * kInkHeadDim + lane * 4);
    const float* rt0 = rel_table + ((size_t)m * kInkHeads + h0 + 0) * (kInkRelExtent + 1);
    const float* rt1 = rel_table + ((size_t)m * kInkHeads + h0 + 1) * (kInkRelExtent + 1);
    const float* rt2 = rel_table + ((size_t)m * kInkHeads + h0 + 2) * (kInkRelExtent + 1);
    const float z0 = rt0[kInkRelExtent], z1 = rt1[kInkRelExtent], z2 = rt2[kInkRelExtent];

    const int tp0 = tree_k ? q_pos[0] : tree_p0;
    const int k_start = kv.is_swa ? max(0, qp - kInkSwaWin + 1) : 0;
    const int k_end   = qp + 1;
    const int k_len   = max(0, k_end - k_start);
    const int per_sp  = (k_len + n_splits - 1) / n_splits;
    const int s_beg   = k_start + sp * per_sp;
    const int s_end   = min(k_end, s_beg + per_sp);

    // Split 0 / warp 0 folds the per-query sink!
    float mw[3] = {
        (sp == 0 && warp == 0) ? sinks[(size_t)m * kInkHeads + h0 + 0] : -1e30f,
        (sp == 0 && warp == 0) ? sinks[(size_t)m * kInkHeads + h0 + 1] : -1e30f,
        (sp == 0 && warp == 0) ? sinks[(size_t)m * kInkHeads + h0 + 2] : -1e30f
    };
    float lw[3] = {
        (sp == 0 && warp == 0) ? 1.0f : 0.0f,
        (sp == 0 && warp == 0) ? 1.0f : 0.0f,
        (sp == 0 && warp == 0) ? 1.0f : 0.0f
    };
    float a[3][4] = {};

    auto attend3 = [&](float4 kv4, float4 vv4, int k_pos, bool old) {
        const int dist = min(max(qp - k_pos, 0), kInkRelExtent);
        const float b0 = old ? z0 : rt0[dist];
        const float b1 = old ? z1 : rt1[dist];
        const float b2 = old ? z2 : rt2[dist];
        const float sc[3] = {
            __fmaf_rn(warp_sum(__fmaf_rn(qv0.w, kv4.w, __fmaf_rn(qv0.z, kv4.z, __fmaf_rn(qv0.y, kv4.y, __fmul_rn(qv0.x, kv4.x))))), scale, b0),
            __fmaf_rn(warp_sum(__fmaf_rn(qv1.w, kv4.w, __fmaf_rn(qv1.z, kv4.z, __fmaf_rn(qv1.y, kv4.y, __fmul_rn(qv1.x, kv4.x))))), scale, b1),
            __fmaf_rn(warp_sum(__fmaf_rn(qv2.w, kv4.w, __fmaf_rn(qv2.z, kv4.z, __fmaf_rn(qv2.y, kv4.y, __fmul_rn(qv2.x, kv4.x))))), scale, b2)
        };
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float mn = fmaxf(mw[r], sc[r]);
            const float al = __expf(mw[r] - mn);
            const float p  = __expf(sc[r] - mn);
            lw[r] = __fmaf_rn(lw[r], al, p);
            a[r][0] = __fmaf_rn(p, vv4.x, __fmul_rn(a[r][0], al));
            a[r][1] = __fmaf_rn(p, vv4.y, __fmul_rn(a[r][1], al));
            a[r][2] = __fmaf_rn(p, vv4.z, __fmul_rn(a[r][2], al));
            a[r][3] = __fmaf_rn(p, vv4.w, __fmul_rn(a[r][3], al));
            mw[r] = mn;
        }
    };

    // Unified bit-exact loop: every key kp (committed OR tree ancestor!) lands in the EXACT same (split, warp) as M=1!
    switch (kv.kv_fmt) {
        case 0: ink_splitk_walk<0>(kv, sl, kh, lane, m, s_beg, s_end, warp, tree_k, tree_v, tree_anc, tp0, qp, attend3); break;
        case 1: ink_splitk_walk<1>(kv, sl, kh, lane, m, s_beg, s_end, warp, tree_k, tree_v, tree_anc, tp0, qp, attend3); break;
        case 2: ink_splitk_walk<2>(kv, sl, kh, lane, m, s_beg, s_end, warp, tree_k, tree_v, tree_anc, tp0, qp, attend3); break;
        default: ink_splitk_walk<3>(kv, sl, kh, lane, m, s_beg, s_end, warp, tree_k, tree_v, tree_anc, tp0, qp, attend3); break;
    }

    // Merge 4 warps inside this split for each of the 3 Q heads -> write to part_m / part_l / part_o!
    __shared__ float sm_m[4], sm_l[4], sm_a[4][kInkHeadDim];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (lane == 0) { sm_m[warp] = mw[r]; sm_l[warp] = lw[r]; }
        sm_a[warp][lane * 4 + 0] = a[r][0];
        sm_a[warp][lane * 4 + 1] = a[r][1];
        sm_a[warp][lane * 4 + 2] = a[r][2];
        sm_a[warp][lane * 4 + 3] = a[r][3];
        __syncthreads();
        if (warp == 0) {
            float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
            float w0 = sm_l[0] > 0.0f ? __expf(sm_m[0] - mg) : 0.0f;
            float w1 = sm_l[1] > 0.0f ? __expf(sm_m[1] - mg) : 0.0f;
            float w2 = sm_l[2] > 0.0f ? __expf(sm_m[2] - mg) : 0.0f;
            float w3 = sm_l[3] > 0.0f ? __expf(sm_m[3] - mg) : 0.0f;
            const float lt = __fmaf_rn(sm_l[3], w3, __fmaf_rn(sm_l[2], w2, __fmaf_rn(sm_l[0], w0, __fmul_rn(sm_l[1], w1))));
            const size_t idx_sp = ((size_t)m * kInkHeads + h0 + r) * n_splits + sp;
            if (lane == 0) { part_m[idx_sp] = mg; part_l[idx_sp] = lt; }
            float o4[4];
#pragma unroll
            for (int c = 0; c < 4; ++c)
                o4[c] = __fmaf_rn(sm_a[3][lane * 4 + c], w3, __fmaf_rn(sm_a[2][lane * 4 + c], w2, __fmaf_rn(sm_a[0][lane * 4 + c], w0, __fmul_rn(sm_a[1][lane * 4 + c], w1))));
            *(float4*)(part_o + idx_sp * kInkHeadDim + lane * 4) = make_float4(o4[0], o4[1], o4[2], o4[3]);
        }
        __syncthreads();
    }
}

// 16-lane-per-key split-K: each half-warp owns 8 dims of a key (16-byte loads), so a warp
// processes two keys per step and halves the softmax/control instruction count per key.
__device__ __forceinline__ float ink_warp_sum16(float v) {
#pragma unroll
    for (int o = 8; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o, 16);
    return v;
}

__device__ __forceinline__ float ink_dot8_rn(float4 qa, float4 qb, float4 ka, float4 kb) {
    float t = __fmul_rn(qa.x, ka.x);
    t = __fmaf_rn(qa.y, ka.y, t);
    t = __fmaf_rn(qa.z, ka.z, t);
    t = __fmaf_rn(qa.w, ka.w, t);
    t = __fmaf_rn(qb.x, kb.x, t);
    t = __fmaf_rn(qb.y, kb.y, t);
    t = __fmaf_rn(qb.z, kb.z, t);
    t = __fmaf_rn(qb.w, kb.w, t);
    return t;
}

template <bool SWA, bool TREE, int FMT = 0>
__global__ void __launch_bounds__(128) k_ink_flash_gqa_splitk_v2(
    const float* __restrict__ q,
    const float* __restrict__ rel_table,
    const float* __restrict__ sinks,
    InkKvVisitDesc kv,
    const int32_t* __restrict__ slots,
    int slot0,
    const int32_t* __restrict__ q_pos,
    const float* __restrict__ tree_k,
    const float* __restrict__ tree_v,
    const uint8_t* __restrict__ tree_anc,
    const uint8_t* __restrict__ tree_dep,
    int tree_p0,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int M,
    int n_splits = kInkAttnSplits) {
    INK_PDL_WAIT();
    const int kh = blockIdx.x;
    const int sp = blockIdx.y;
    const int m  = blockIdx.z;
    if (kh >= kInkKVHeads || sp >= n_splits || m >= M) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = lane >> 4;
    const int sub  = lane & 15;
    const int hw   = warp * 2 + half;
    const int sl   = slots ? slots[m] : slot0;
    const int qp   = q_pos[m];
    const float scale = 0.08838834764831845f;
    const int h0 = 3 * kh;

    float4 qa[3], qb[3];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        const float* qr = q + (((size_t)m * kInkHeads + h0 + r) * kInkHeadDim) + sub * 8;
        qa[r] = *(const float4*)(qr);
        qb[r] = *(const float4*)(qr + 4);
    }
    const float* rt0 = rel_table + ((size_t)m * kInkHeads + h0 + 0) * (kInkRelExtent + 1);
    const float* rt1 = rel_table + ((size_t)m * kInkHeads + h0 + 1) * (kInkRelExtent + 1);
    const float* rt2 = rel_table + ((size_t)m * kInkHeads + h0 + 2) * (kInkRelExtent + 1);
    const float z0 = rt0[kInkRelExtent], z1 = rt1[kInkRelExtent], z2 = rt2[kInkRelExtent];

    const int tp0 = tree_k ? q_pos[0] : tree_p0;
    const int k_start = SWA ? max(0, qp - kInkSwaWin + 1) : 0;
    const int k_end   = qp + 1;
    const int k_len   = max(0, k_end - k_start);
    const int per_sp  = (k_len + n_splits - 1) / n_splits;
    const int s_beg   = k_start + sp * per_sp;
    const int s_end   = min(k_end, s_beg + per_sp);

    const bool first = (sp == 0 && hw == 0);
    float mw[3], lw[3], a[3][8];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        mw[r] = first ? sinks[(size_t)m * kInkHeads + h0 + r] : -1e30f;
        lw[r] = first ? 1.0f : 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) a[r][c] = 0.0f;
    }

    const int cap = kv.cap_pos;
    const int stride = kv.host_cap > 0 ? kv.dev_cap : cap;
    const int base0 = s_beg + 2 * warp;
    const int kp0 = base0 + half;
    const int ring0 = SWA ? (kp0 % cap) : 0;
    const int pos0 = SWA ? ring0 : (kp0 < s_end ? kp0 : 0);
    const size_t hbase = ((size_t)sl * stride + (size_t)pos0) * kInkKVHeads + (size_t)kh;
    const size_t off = hbase * kInkHeadDim + (size_t)sub * 8;
    const __half* pk16 = nullptr;
    const __half* pv16 = nullptr;
    const uint8_t* pk8 = nullptr;
    const uint8_t* pv8 = nullptr;
    const float* skp = nullptr;
    const float* svp = nullptr;
    if constexpr (FMT == 0) {
        pk16 = kv.k_f16 + off;
        pv16 = kv.v_f16 + off;
    } else {
        pk8 = kv.k_f8 + off;
        pv8 = kv.v_f8 + off;
        skp = kv.k_sc + hbase;
        svp = kv.v_sc + hbase;
    }
    const ptrdiff_t step = (ptrdiff_t)(8 * kInkKVHeads * kInkHeadDim);
    const ptrdiff_t wrap = (ptrdiff_t)((size_t)cap * kInkKVHeads * kInkHeadDim);
    const ptrdiff_t step_sc = (ptrdiff_t)(8 * kInkKVHeads);
    const ptrdiff_t wrap_sc = (ptrdiff_t)((size_t)cap * kInkKVHeads);
    int ring = ring0;

    for (int base = base0, kp = kp0; base < s_end; base += 8, kp += 8) {
        const bool in_range = kp < s_end;
        bool use = in_range;
        if (TREE && SWA && use && kp >= tp0 && (qp - kp) >= kInkSwaWin) use = false;
        float4 ka, kb, va, vb;
        if (TREE && in_range && kp >= tp0) {
            const int anc_node = (int)tree_anc[m * kInkMaxTreeDepth + (kp - tp0)];
            const size_t tbase = ((size_t)anc_node * kInkKVHeads + kh) * kInkHeadDim + sub * 8;
            ka = *(const float4*)(tree_k + tbase);
            kb = *(const float4*)(tree_k + tbase + 4);
            va = *(const float4*)(tree_v + tbase);
            vb = *(const float4*)(tree_v + tbase + 4);
        } else if (in_range) {
            if constexpr (FMT == 0) {
                const uint4 kr = *(const uint4*)pk16;
                const uint4 vr = *(const uint4*)pv16;
                const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
                const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
                const float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&kr.z));
                const float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&kr.w));
                const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
                const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
                const float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&vr.z));
                const float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&vr.w));
                ka = make_float4(k0.x, k0.y, k1.x, k1.y);
                kb = make_float4(k2.x, k2.y, k3.x, k3.y);
                va = make_float4(v0.x, v0.y, v1.x, v1.y);
                vb = make_float4(v2.x, v2.y, v3.x, v3.y);
            } else {
                const uint2 kr = *(const uint2*)pk8;
                const uint2 vr = *(const uint2*)pv8;
                const float sk = *skp;
                const float sv = *svp;
                const float4 k0 = e4m3x4_to_f32x4(kr.x);
                const float4 k1 = e4m3x4_to_f32x4(kr.y);
                const float4 v0 = e4m3x4_to_f32x4(vr.x);
                const float4 v1 = e4m3x4_to_f32x4(vr.y);
                ka = make_float4(k0.x * sk, k0.y * sk, k0.z * sk, k0.w * sk);
                kb = make_float4(k1.x * sk, k1.y * sk, k1.z * sk, k1.w * sk);
                va = make_float4(v0.x * sv, v0.y * sv, v0.z * sv, v0.w * sv);
                vb = make_float4(v1.x * sv, v1.y * sv, v1.z * sv, v1.w * sv);
            }
        } else {
            ka = kb = va = vb = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        const int dist = min(max(qp - kp, 0), kInkRelExtent);
        float b0, b1, b2;
        if (dist < kInkRelExtent) {
            b0 = rt0[dist]; b1 = rt1[dist]; b2 = rt2[dist];
        } else {
            b0 = z0; b1 = z1; b2 = z2;
        }
        const float s0 = __fmaf_rn(ink_warp_sum16(ink_dot8_rn(qa[0], qb[0], ka, kb)), scale, b0);
        const float s1 = __fmaf_rn(ink_warp_sum16(ink_dot8_rn(qa[1], qb[1], ka, kb)), scale, b1);
        const float s2 = __fmaf_rn(ink_warp_sum16(ink_dot8_rn(qa[2], qb[2], ka, kb)), scale, b2);
        if (use) {
            const float sc[3] = {s0, s1, s2};
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const float mn = fmaxf(mw[r], sc[r]);
                const float al = __expf(mw[r] - mn);
                const float p  = __expf(sc[r] - mn);
                lw[r] = __fmaf_rn(lw[r], al, p);
                a[r][0] = __fmaf_rn(p, va.x, __fmul_rn(a[r][0], al));
                a[r][1] = __fmaf_rn(p, va.y, __fmul_rn(a[r][1], al));
                a[r][2] = __fmaf_rn(p, va.z, __fmul_rn(a[r][2], al));
                a[r][3] = __fmaf_rn(p, va.w, __fmul_rn(a[r][3], al));
                a[r][4] = __fmaf_rn(p, vb.x, __fmul_rn(a[r][4], al));
                a[r][5] = __fmaf_rn(p, vb.y, __fmul_rn(a[r][5], al));
                a[r][6] = __fmaf_rn(p, vb.z, __fmul_rn(a[r][6], al));
                a[r][7] = __fmaf_rn(p, vb.w, __fmul_rn(a[r][7], al));
                mw[r] = mn;
            }
        }
        if constexpr (FMT == 0) {
            pk16 += step;
            pv16 += step;
        } else {
            pk8 += step;
            pv8 += step;
            skp += step_sc;
            svp += step_sc;
        }
        if (SWA) {
            ring += 8;
            if (ring >= cap) {
                ring -= cap;
                if constexpr (FMT == 0) {
                    pk16 -= wrap;
                    pv16 -= wrap;
                } else {
                    pk8 -= wrap;
                    pv8 -= wrap;
                    skp -= wrap_sc;
                    svp -= wrap_sc;
                }
            }
        }
    }

    __shared__ float sm_m[8], sm_l[8], sm_a[8][kInkHeadDim];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (sub == 0) { sm_m[hw] = mw[r]; sm_l[hw] = lw[r]; }
#pragma unroll
        for (int c = 0; c < 8; ++c) sm_a[hw][sub * 8 + c] = a[r][c];
        __syncthreads();
        if (warp == 0) {
            float mg = sm_m[0];
#pragma unroll
            for (int h = 1; h < 8; ++h) mg = fmaxf(mg, sm_m[h]);
            float w[8];
#pragma unroll
            for (int h = 0; h < 8; ++h) w[h] = sm_l[h] > 0.0f ? __expf(sm_m[h] - mg) : 0.0f;
            float lt = 0.0f;
#pragma unroll
            for (int h = 0; h < 8; ++h) lt = __fmaf_rn(sm_l[h], w[h], lt);
            const size_t idx_sp = ((size_t)m * kInkHeads + h0 + r) * n_splits + sp;
            if (lane == 0) { part_m[idx_sp] = mg; part_l[idx_sp] = lt; }
            float o[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float acc = 0.0f;
#pragma unroll
                for (int h = 0; h < 8; ++h) acc = __fmaf_rn(sm_a[h][lane * 4 + c], w[h], acc);
                o[c] = acc;
            }
            *(float4*)(part_o + idx_sp * kInkHeadDim + lane * 4) = make_float4(o[0], o[1], o[2], o[3]);
        }
        __syncthreads();
    }
}

// Merge n_splits (8..32) + fused * sigmoid(gate_attn)! Grid: (24 heads, M), Block: 128 (1 dim/thread!)
__global__ void __launch_bounds__(128) k_ink_flash_gqa_merge(
    const float* __restrict__ part_m,     // [M, 24, n_splits]
    const float* __restrict__ part_l,     // [M, 24, n_splits]
    const float* __restrict__ part_o,     // [M, 24, n_splits, 128]
    const float* __restrict__ gate_attn,  // [M, 24, 128]
    float* __restrict__ out,              // [M, 24, 128]
    int M,
    int n_splits = kInkAttnSplits) {
    INK_PDL_WAIT();   // PERF-STEP: first statement on every path (programmatic dependent launch)
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;  // 0..127
    if (h >= kInkHeads || m >= M) return;

    const size_t base_sp = ((size_t)m * kInkHeads + h) * n_splits;
    float mg = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        if (part_l[base_sp + s] > 0.0f) mg = fmaxf(mg, part_m[base_sp + s]);
    }
    float lt = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = part_l[base_sp + s];
        if (ls > 0.0f) {
            const float w = __expf(part_m[base_sp + s] - mg);
            lt += ls * w;
            acc = fmaf(part_o[(base_sp + s) * kInkHeadDim + d], w, acc);
        }
    }
    float val = acc / lt;
    const size_t obase = ((size_t)m * kInkHeads + h) * kInkHeadDim + d;
    if (gate_attn) {
        val *= 1.0f / (1.0f + __expf(-gate_attn[obase]));
    }
    out[obase] = val;
}

template <int NSP>
__global__ void __launch_bounds__(128) k_ink_flash_gqa_merge_n(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const float* __restrict__ gate_attn,
    float* __restrict__ out,
    int M) {
    INK_PDL_WAIT();
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= kInkHeads || m >= M) return;
    const size_t base_sp = ((size_t)m * kInkHeads + h) * NSP;
    float mg = -1e30f;
#pragma unroll
    for (int s = 0; s < NSP; ++s) {
        const float ls = part_l[base_sp + s];
        if (ls > 0.0f) mg = fmaxf(mg, part_m[base_sp + s]);
    }
    float lt = 0.0f;
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < NSP; ++s) {
        const float ls = part_l[base_sp + s];
        if (ls > 0.0f) {
            const float w = __expf(part_m[base_sp + s] - mg);
            lt += ls * w;
            acc = fmaf(part_o[(base_sp + s) * kInkHeadDim + d], w, acc);
        }
    }
    float val = acc / lt;
    const size_t obase = ((size_t)m * kInkHeads + h) * kInkHeadDim + d;
    if (gate_attn) val *= 1.0f / (1.0f + __expf(-gate_attn[obase]));
    out[obase] = val;
}

inline void ink_launch_flash_gqa_merge(
    cudaStream_t st, const float* part_m, const float* part_l, const float* part_o,
    const float* gate_attn, float* out, int M, int n_splits) {
    const dim3 gr(kInkHeads, M);
    switch (n_splits) {
        case 8:  k_ink_flash_gqa_merge_n<8><<<gr, 128, 0, st>>>(part_m, part_l, part_o, gate_attn, out, M); return;
        case 16: k_ink_flash_gqa_merge_n<16><<<gr, 128, 0, st>>>(part_m, part_l, part_o, gate_attn, out, M); return;
        case 32: k_ink_flash_gqa_merge_n<32><<<gr, 128, 0, st>>>(part_m, part_l, part_o, gate_attn, out, M); return;
        default: k_ink_flash_gqa_merge<<<gr, 128, 0, st>>>(part_m, part_l, part_o, gate_attn, out, M, n_splits); return;
    }
}

// Prefill / Large-M Flash-GQA with 3-Head GQA KV Sharing (reads K and V ONCE for all 3 Q heads -> 3x faster prefill!)
// Grid: (8 KV heads, M tokens), Block: 128 threads (4 warps)
__global__ void __launch_bounds__(128) k_ink_flash_gqa_gqa3(
    const float* __restrict__ q,          // [M, 24, 128]
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    const float* __restrict__ sinks,      // [M, 24]
    const float* __restrict__ gate_attn,  // [M, 24, 128]
    InkKvVisitDesc kv,
    const int32_t* __restrict__ slots,    // [M]
    int slot0,
    const int32_t* __restrict__ q_pos,    // [M]
    float* __restrict__ out,              // [M, 24, 128]
    int M) {
    const int kh = blockIdx.x;  // 0..7
    const int m  = blockIdx.y;  // 0..M-1
    if (kh >= kInkKVHeads || m >= M) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sl   = slots ? slots[m] : slot0;
    const int qp   = q_pos[m];
    const float scale = 0.08838834764831845f;

    const int h0 = 3 * kh;
    const float4 qv0 = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 0) * kInkHeadDim + lane * 4);
    const float4 qv1 = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 1) * kInkHeadDim + lane * 4);
    const float4 qv2 = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 2) * kInkHeadDim + lane * 4);
    const float* rt0 = rel_table + ((size_t)m * kInkHeads + h0 + 0) * (kInkRelExtent + 1);
    const float* rt1 = rel_table + ((size_t)m * kInkHeads + h0 + 1) * (kInkRelExtent + 1);
    const float* rt2 = rel_table + ((size_t)m * kInkHeads + h0 + 2) * (kInkRelExtent + 1);
    const float z0 = rt0[kInkRelExtent], z1 = rt1[kInkRelExtent], z2 = rt2[kInkRelExtent];

    const int k_start = kv.is_swa ? max(0, qp - kInkSwaWin + 1) : 0;
    const int k_end   = qp + 1;

    float mw[3] = {
        (warp == 0) ? sinks[(size_t)m * kInkHeads + h0 + 0] : -1e30f,
        (warp == 0) ? sinks[(size_t)m * kInkHeads + h0 + 1] : -1e30f,
        (warp == 0) ? sinks[(size_t)m * kInkHeads + h0 + 2] : -1e30f
    };
    float lw[3] = { (warp == 0) ? 1.0f : 0.0f, (warp == 0) ? 1.0f : 0.0f, (warp == 0) ? 1.0f : 0.0f };
    float a[3][4] = {};

    auto attend3 = [&](float4 kv4, float4 vv4, int kp, bool old) {
        const int dist = min(max(qp - kp, 0), kInkRelExtent);
        const float b0 = old ? z0 : rt0[dist];
        const float b1 = old ? z1 : rt1[dist];
        const float b2 = old ? z2 : rt2[dist];
        const float sc[3] = {
            warp_sum(qv0.x * kv4.x + qv0.y * kv4.y + qv0.z * kv4.z + qv0.w * kv4.w) * scale + b0,
            warp_sum(qv1.x * kv4.x + qv1.y * kv4.y + qv1.z * kv4.z + qv1.w * kv4.w) * scale + b1,
            warp_sum(qv2.x * kv4.x + qv2.y * kv4.y + qv2.z * kv4.z + qv2.w * kv4.w) * scale + b2
        };
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float mn = fmaxf(mw[r], sc[r]);
            const float al = __expf(mw[r] - mn);
            const float p  = __expf(sc[r] - mn);
            lw[r] = lw[r] * al + p;
            a[r][0] = a[r][0] * al + p * vv4.x;
            a[r][1] = a[r][1] * al + p * vv4.y;
            a[r][2] = a[r][2] * al + p * vv4.z;
            a[r][3] = a[r][3] * al + p * vv4.w;
            mw[r] = mn;
        }
    };
    const int k_end_safe = kv.is_swa ? k_end : min(k_end, kv.cap_pos);
    const int kp0 = k_start + warp;
    if (kp0 < k_end_safe) {
        switch (kv.kv_fmt) {
            case 0: ink_attn_walk_f16_committed(kv, sl, kh, lane, kp0, k_end_safe, qp, attend3); break;
            case 1: ink_attn_walk_f8_committed(kv, sl, kh, lane, kp0, k_end_safe, qp, attend3); break;
            case 2: ink_attn_walk_gen_committed<2>(kv, sl, kh, lane, kp0, k_end_safe, attend3); break;
            default: ink_attn_walk_gen_committed<3>(kv, sl, kh, lane, kp0, k_end_safe, attend3); break;
        }
    }

    __shared__ float sm_m[4], sm_l[4], sm_a[4][kInkHeadDim];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (lane == 0) { sm_m[warp] = mw[r]; sm_l[warp] = lw[r]; }
        sm_a[warp][lane * 4 + 0] = a[r][0]; sm_a[warp][lane * 4 + 1] = a[r][1];
        sm_a[warp][lane * 4 + 2] = a[r][2]; sm_a[warp][lane * 4 + 3] = a[r][3];
        __syncthreads();
        if (warp == 0) {
            float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
            float w0 = sm_l[0] > 0.0f ? __expf(sm_m[0] - mg) : 0.0f;
            float w1 = sm_l[1] > 0.0f ? __expf(sm_m[1] - mg) : 0.0f;
            float w2 = sm_l[2] > 0.0f ? __expf(sm_m[2] - mg) : 0.0f;
            float w3 = sm_l[3] > 0.0f ? __expf(sm_m[3] - mg) : 0.0f;
            const float inv = 1.0f / (sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3);
            const size_t ob = ((size_t)m * kInkHeads + h0 + r) * kInkHeadDim + lane * 4;
            float o0 = (sm_a[0][lane * 4 + 0] * w0 + sm_a[1][lane * 4 + 0] * w1 + sm_a[2][lane * 4 + 0] * w2 + sm_a[3][lane * 4 + 0] * w3) * inv;
            float o1 = (sm_a[0][lane * 4 + 1] * w0 + sm_a[1][lane * 4 + 1] * w1 + sm_a[2][lane * 4 + 1] * w2 + sm_a[3][lane * 4 + 1] * w3) * inv;
            float o2 = (sm_a[0][lane * 4 + 2] * w0 + sm_a[1][lane * 4 + 2] * w1 + sm_a[2][lane * 4 + 2] * w2 + sm_a[3][lane * 4 + 2] * w3) * inv;
            float o3 = (sm_a[0][lane * 4 + 3] * w0 + sm_a[1][lane * 4 + 3] * w1 + sm_a[2][lane * 4 + 3] * w2 + sm_a[3][lane * 4 + 3] * w3) * inv;
            if (gate_attn) {
                const float4 gv = *(const float4*)(gate_attn + ob);
                o0 *= 1.0f / (1.0f + __expf(-gv.x)); o1 *= 1.0f / (1.0f + __expf(-gv.y));
                o2 *= 1.0f / (1.0f + __expf(-gv.z)); o3 *= 1.0f / (1.0f + __expf(-gv.w));
            }
            *(float4*)(out + ob) = make_float4(o0, o1, o2, o3);
        }
        __syncthreads();
    }
}

// Quarter-warp tiled prefill attention: one warp owns four query rows (one per
// 8-lane group, 16 dims/lane). A CTA owns 16 consecutive query rows for one KV
// head; K/V tiles are loaded once into shared memory. The dot reduction collapses
// the 32-lane warp_sum tree locally (steps 16 and 8), then reduces the 8 lanes.
__device__ __forceinline__ float ink_pf_warp_sum_qtr(float v) {
#pragma unroll
    for (int o = 4; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o, 8);
    return v;
}

__device__ __forceinline__ float ink_pf_dot4(float4 q, float4 k) {
    return __fmaf_rn(q.w, k.w, __fmaf_rn(q.z, k.z, __fmaf_rn(q.y, k.y, __fmul_rn(q.x, k.x))));
}

__device__ __forceinline__ uint2 ink_pf_pack_h4(float4 f) {
    const __half2 h0 = __floats2half2_rn(fminf(fmaxf(f.x, -65504.0f), 65504.0f), fminf(fmaxf(f.y, -65504.0f), 65504.0f));
    const __half2 h1 = __floats2half2_rn(fminf(fmaxf(f.z, -65504.0f), 65504.0f), fminf(fmaxf(f.w, -65504.0f), 65504.0f));
    return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

template <int FMT, bool SWA, int ROWS>
__global__ void __launch_bounds__(ROWS * 8) k_ink_flash_gqa_pf_tile(
    const float* __restrict__ q,
    const float* __restrict__ rel_table,
    const float* __restrict__ sinks,
    const float* __restrict__ gate_attn,
    InkKvVisitDesc kv,
    int slot0,
    const int32_t* __restrict__ q_pos,
    float* __restrict__ out,
    int M) {
    constexpr int BK = 32;
    constexpr int WARPS = ROWS / 4;
    const int kh = blockIdx.y;
    const int tile = gridDim.x - 1 - blockIdx.x;
    const int m_first = tile * ROWS;
    if (kh >= kInkKVHeads || m_first >= M) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 3;
    const int sub = lane & 7;
    const int row = m_first + warp * 4 + grp;
    const int m = min(row, M - 1);
    const int h0 = 3 * kh;
    const float scale = 0.08838834764831845f;
    const int cap = kv.cap_pos;

    const int m_last = min(m_first + ROWS, M) - 1;
    const int qp_first = q_pos[m_first];
    const int qp_last = q_pos[m_last];
    const int k_lo = SWA ? max(0, qp_first - kInkSwaWin + 1) : 0;
    int k_hi = qp_last + 1;
    if constexpr (!SWA) k_hi = min(k_hi, cap);

    __shared__ __align__(16) uint2 sm_k[BK][2][8][2];
    __shared__ __align__(16) uint2 sm_v[BK][2][8][2];
    __shared__ __align__(16) float4 sm_s[WARPS][4][BK];
    // More than 32 rows: the bias and the scores are warp-private and never live at the same
    // time (the bias is read in the QK loop, the scores are written after it), so the bias
    // shares the score space and the extra warps cost no shared memory.
    __shared__ __align__(16) float4 sm_b[(ROWS > 32) ? 1 : WARPS][4][BK];
    auto bias_at = [&](int kl) -> float4& {
        if constexpr (ROWS > 32) return sm_s[warp][grp][kl];
        else return sm_b[warp][grp][kl];
    };

    const int units[4] = {sub, sub + 8, sub + 16, sub + 24};
    float4 qv[3][4];
    float4 av[3][4];
    float mw[3], lw[3], rz[3];
    const float* rtp = rel_table + ((size_t)m * kInkHeads + h0) * (kInkRelExtent + 1);
#pragma unroll
    for (int r = 0; r < 3; ++r) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            qv[r][g] = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + r) * kInkHeadDim + units[g] * 4);
            av[r][g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        rz[r] = rtp[r * (kInkRelExtent + 1) + kInkRelExtent];
        mw[r] = sinks[(size_t)m * kInkHeads + h0 + r];
        lw[r] = 1.0f;
    }

    int ring0 = SWA ? ((k_lo + warp) % cap) : 0;
    for (int kt = k_lo; kt < k_hi; kt += BK) {
        __syncthreads();
        const int kc = min(BK, k_hi - kt);
        const int nunits = kc * 32;
        int rpos = ring0;
        for (int u = tid; u < nunits; u += WARPS * 32) {
            const int kl = u >> 5;
            const int us = u & 31;
            const int sub_w = us & 7;
            const int g_w = us >> 3;
            const int kp = kt + kl;
            bool use_host = false;
            int stride, pos_l;
            if constexpr (SWA) {
                stride = cap;
                pos_l = rpos;
                rpos += WARPS;
                if (rpos >= cap) rpos -= cap;
            } else {
                use_host = (kv.host_cap > 0 && kp >= kv.dev_cap);
                stride = use_host ? kv.host_cap : (kv.host_cap > 0 ? kv.dev_cap : cap);
                pos_l = use_host ? (kp - kv.dev_cap) : kp;
            }
            const size_t hbase = (((size_t)slot0 * stride + (size_t)pos_l) * kInkKVHeads + (size_t)kh);
            const size_t base = hbase * kInkHeadDim + (size_t)us * 4;
            if constexpr (FMT == 0) {
                const __half* pk = use_host ? kv.h_k_f16 : kv.k_f16;
                const __half* pv = use_host ? kv.h_v_f16 : kv.v_f16;
                sm_k[kl][g_w >> 1][sub_w][g_w & 1] = *(const uint2*)(pk + base);
                sm_v[kl][g_w >> 1][sub_w][g_w & 1] = *(const uint2*)(pv + base);
            } else if constexpr (FMT == 1) {
                const uint8_t* pk = use_host ? kv.h_k_f8 : kv.k_f8;
                const uint8_t* pv = use_host ? kv.h_v_f8 : kv.v_f8;
                const float sk = (use_host ? kv.h_k_sc : kv.k_sc)[hbase];
                const float sv = (use_host ? kv.h_v_sc : kv.v_sc)[hbase];
                const float4 kf = e4m3x4_to_f32x4(*(const uint32_t*)(pk + base));
                const float4 vf = e4m3x4_to_f32x4(*(const uint32_t*)(pv + base));
                sm_k[kl][g_w >> 1][sub_w][g_w & 1] = ink_pf_pack_h4(make_float4(kf.x * sk, kf.y * sk, kf.z * sk, kf.w * sk));
                sm_v[kl][g_w >> 1][sub_w][g_w & 1] = ink_pf_pack_h4(make_float4(vf.x * sv, vf.y * sv, vf.z * sv, vf.w * sv));
            } else if constexpr (FMT == 2) {
                const uint8_t* pk = use_host ? kv.h_k_f8 : kv.k_f8;
                const uint8_t* pv = use_host ? kv.h_v_f8 : kv.v_f8;
                const float sk = (use_host ? kv.h_k_sc : kv.k_sc)[hbase];
                const float sv = (use_host ? kv.h_v_sc : kv.v_sc)[hbase];
                const uint32_t k4 = *(const uint32_t*)(pk + base), v4 = *(const uint32_t*)(pv + base);
                sm_k[kl][g_w >> 1][sub_w][g_w & 1] = ink_pf_pack_h4(make_float4((float)(int8_t)(k4 & 0xFFu) * sk, (float)(int8_t)((k4 >> 8) & 0xFFu) * sk,
                                                         (float)(int8_t)((k4 >> 16) & 0xFFu) * sk, (float)(int8_t)(k4 >> 24) * sk));
                sm_v[kl][g_w >> 1][sub_w][g_w & 1] = ink_pf_pack_h4(make_float4((float)(int8_t)(v4 & 0xFFu) * sv, (float)(int8_t)((v4 >> 8) & 0xFFu) * sv,
                                                         (float)(int8_t)((v4 >> 16) & 0xFFu) * sv, (float)(int8_t)(v4 >> 24) * sv));
            } else {
                const uint8_t* pk = use_host ? kv.h_k_f8 : kv.k_f8;
                const uint8_t* pv = use_host ? kv.h_v_f8 : kv.v_f8;
                const float sk = (use_host ? kv.h_k_sc : kv.k_sc)[hbase];
                const float sv = (use_host ? kv.h_v_sc : kv.v_sc)[hbase];
                const uint32_t k4 = *(const uint32_t*)(pk + base);
                const uint16_t vp = *(const uint16_t*)(pv + hbase * (kInkHeadDim / 2) + (size_t)us * 2);
                sm_k[kl][g_w >> 1][sub_w][g_w & 1] = ink_pf_pack_h4(make_float4((float)(int8_t)(k4 & 0xFFu) * sk, (float)(int8_t)((k4 >> 8) & 0xFFu) * sk,
                                                         (float)(int8_t)((k4 >> 16) & 0xFFu) * sk, (float)(int8_t)(k4 >> 24) * sk));
                sm_v[kl][g_w >> 1][sub_w][g_w & 1] = ink_pf_pack_h4(make_float4((float)((int)(vp & 0xFu) - 8) * sv, (float)((int)((vp >> 4) & 0xFu) - 8) * sv,
                                                         (float)((int)((vp >> 8) & 0xFu) - 8) * sv, (float)((int)((vp >> 12) & 0xFu) - 8) * sv));
            }
        }
        const bool old_tile = !SWA && (kt + kc - 1 <= qp_first - kInkRelExtent);
        if (!old_tile) {
            const int rr = warp * 4 + grp;
            const int mrow = m_first + rr;
            const int mrow_c = min(mrow, M - 1);
            const int rq_r = q_pos[mrow_c];
            const float* rtr = rel_table + ((size_t)mrow_c * kInkHeads + h0) * (kInkRelExtent + 1);
            const bool rowok = mrow < M;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int kl = sub + 8 * t;
                if (kl < kc) {
                    const int kp = kt + kl;
                    const int dist = rq_r - kp;
                    float b0 = -1e30f, b1 = -1e30f, b2 = -1e30f, validf = 0.0f;
                    if (rowok && dist >= 0 && (!SWA || dist < kInkSwaWin)) {
                        validf = 1.0f;
                        if (!SWA && dist >= kInkRelExtent) {
                            b0 = rtr[0 * (kInkRelExtent + 1) + kInkRelExtent];
                            b1 = rtr[1 * (kInkRelExtent + 1) + kInkRelExtent];
                            b2 = rtr[2 * (kInkRelExtent + 1) + kInkRelExtent];
                        } else {
                            b0 = rtr[0 * (kInkRelExtent + 1) + dist];
                            b1 = rtr[1 * (kInkRelExtent + 1) + dist];
                            b2 = rtr[2 * (kInkRelExtent + 1) + dist];
                        }
                    }
                    bias_at(kl) = make_float4(b0, b1, b2, validf);
                }
            }
        }
        __syncthreads();
        float mtile[3] = {-1e30f, -1e30f, -1e30f};
        float scq[4][3];
        if (old_tile) {
#pragma unroll 4
            for (int kl = 0; kl < kc; ++kl) {
                const uint4 ka = *reinterpret_cast<const uint4*>(&sm_k[kl][0][sub][0]);
                const uint4 kb = *reinterpret_cast<const uint4*>(&sm_k[kl][1][sub][0]);
                float4 kq[4];
                {
                    const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&ka.x));
                    const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&ka.y));
                    const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&ka.z));
                    const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&ka.w));
                    const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&kb.x));
                    const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&kb.y));
                    const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&kb.z));
                    const float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&kb.w));
                    kq[0] = make_float4(a0.x, a0.y, a1.x, a1.y);
                    kq[1] = make_float4(a2.x, a2.y, a3.x, a3.y);
                    kq[2] = make_float4(b0.x, b0.y, b1.x, b1.y);
                    kq[3] = make_float4(b2.x, b2.y, b3.x, b3.y);
                }
                float dot[3];
#pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const float p0 = ink_pf_dot4(qv[r][0], kq[0]);
                    const float p1 = ink_pf_dot4(qv[r][2], kq[2]);
                    const float p2 = ink_pf_dot4(qv[r][1], kq[1]);
                    const float p3 = ink_pf_dot4(qv[r][3], kq[3]);
                    dot[r] = ink_pf_warp_sum_qtr(__fadd_rn(__fadd_rn(p0, p1), __fadd_rn(p2, p3)));
                }
                float sct[3];
#pragma unroll
                for (int r = 0; r < 3; ++r) {
                    sct[r] = __fmaf_rn(dot[r], scale, rz[r]);
                    mtile[r] = fmaxf(mtile[r], sct[r]);
                }
                if (sub == 0) sm_s[warp][grp][kl] = make_float4(sct[0], sct[1], sct[2], 0.0f);
            }
        } else {
#pragma unroll 4
            for (int kl = 0; kl < kc; ++kl) {
                const uint4 ka = *reinterpret_cast<const uint4*>(&sm_k[kl][0][sub][0]);
                const uint4 kb = *reinterpret_cast<const uint4*>(&sm_k[kl][1][sub][0]);
                float4 kq[4];
                {
                    const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&ka.x));
                    const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&ka.y));
                    const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&ka.z));
                    const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&ka.w));
                    const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&kb.x));
                    const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&kb.y));
                    const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&kb.z));
                    const float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&kb.w));
                    kq[0] = make_float4(a0.x, a0.y, a1.x, a1.y);
                    kq[1] = make_float4(a2.x, a2.y, a3.x, a3.y);
                    kq[2] = make_float4(b0.x, b0.y, b1.x, b1.y);
                    kq[3] = make_float4(b2.x, b2.y, b3.x, b3.y);
                }
                float dot[3];
#pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const float p0 = ink_pf_dot4(qv[r][0], kq[0]);
                    const float p1 = ink_pf_dot4(qv[r][2], kq[2]);
                    const float p2 = ink_pf_dot4(qv[r][1], kq[1]);
                    const float p3 = ink_pf_dot4(qv[r][3], kq[3]);
                    dot[r] = ink_pf_warp_sum_qtr(__fadd_rn(__fadd_rn(p0, p1), __fadd_rn(p2, p3)));
                }
                const float4 b4 = bias_at(kl);
                const bool valid = b4.w > 0.5f;
                float sct[3];
                sct[0] = valid ? __fmaf_rn(dot[0], scale, b4.x) : -1e30f;
                sct[1] = valid ? __fmaf_rn(dot[1], scale, b4.y) : -1e30f;
                sct[2] = valid ? __fmaf_rn(dot[2], scale, b4.z) : -1e30f;
                mtile[0] = fmaxf(mtile[0], sct[0]);
                mtile[1] = fmaxf(mtile[1], sct[1]);
                mtile[2] = fmaxf(mtile[2], sct[2]);
                if ((kl & 7) == sub) {
                    const int tt = kl >> 3;
                    scq[tt][0] = sct[0]; scq[tt][1] = sct[1]; scq[tt][2] = sct[2];
                }
            }
        }
        if (old_tile) __syncwarp();
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float m_new = fmaxf(mw[r], mtile[r]);
            const float alpha = __expf(mw[r] - m_new);
            lw[r] = lw[r] * alpha;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                av[r][g].x = av[r][g].x * alpha;
                av[r][g].y = av[r][g].y * alpha;
                av[r][g].z = av[r][g].z * alpha;
                av[r][g].w = av[r][g].w * alpha;
            }
            mw[r] = m_new;
        }
        if (old_tile) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int kl = sub + 8 * t;
                if (kl < kc) {
                    const float4 s = sm_s[warp][grp][kl];
                    const float p0 = __expf(s.x - mw[0]);
                    const float p1 = __expf(s.y - mw[1]);
                    const float p2 = __expf(s.z - mw[2]);
                    sm_s[warp][grp][kl] = make_float4(p0, p1, p2, 0.0f);
                }
            }
        } else {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int kl = sub + 8 * t;
                if (kl < kc) {
                    const float p0 = __expf(scq[t][0] - mw[0]);
                    const float p1 = __expf(scq[t][1] - mw[1]);
                    const float p2 = __expf(scq[t][2] - mw[2]);
                    sm_s[warp][grp][kl] = make_float4(p0, p1, p2, 0.0f);
                }
            }
        }
        __syncwarp();
#pragma unroll 4
        for (int kl = 0; kl < kc; ++kl) {
            const uint4 va = *reinterpret_cast<const uint4*>(&sm_v[kl][0][sub][0]);
            const uint4 vb = *reinterpret_cast<const uint4*>(&sm_v[kl][1][sub][0]);
            float4 vq[4];
            {
                const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&va.x));
                const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&va.y));
                const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&va.z));
                const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&va.w));
                const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&vb.x));
                const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&vb.y));
                const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&vb.z));
                const float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&vb.w));
                vq[0] = make_float4(a0.x, a0.y, a1.x, a1.y);
                vq[1] = make_float4(a2.x, a2.y, a3.x, a3.y);
                vq[2] = make_float4(b0.x, b0.y, b1.x, b1.y);
                vq[3] = make_float4(b2.x, b2.y, b3.x, b3.y);
            }
            const float4 pp = sm_s[warp][grp][kl];
            const float pv[3] = {pp.x, pp.y, pp.z};
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const float p = pv[r];
                lw[r] += p;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    av[r][g].x = __fmaf_rn(p, vq[g].x, av[r][g].x);
                    av[r][g].y = __fmaf_rn(p, vq[g].y, av[r][g].y);
                    av[r][g].z = __fmaf_rn(p, vq[g].z, av[r][g].z);
                    av[r][g].w = __fmaf_rn(p, vq[g].w, av[r][g].w);
                }
            }
        }
        if constexpr (SWA) {
            ring0 += BK;
            if (ring0 >= cap) ring0 -= cap;
        }
    }
    if (row < M) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float inv = 1.0f / lw[r];
            const size_t ob = ((size_t)row * kInkHeads + h0 + r) * kInkHeadDim;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                float4 o = make_float4(av[r][g].x * inv, av[r][g].y * inv, av[r][g].z * inv, av[r][g].w * inv);
                if (gate_attn) {
                    const float4 gv = *(const float4*)(gate_attn + ob + units[g] * 4);
                    o.x *= 1.0f / (1.0f + __expf(-gv.x));
                    o.y *= 1.0f / (1.0f + __expf(-gv.y));
                    o.z *= 1.0f / (1.0f + __expf(-gv.z));
                    o.w *= 1.0f / (1.0f + __expf(-gv.w));
                }
                *(float4*)(out + ob + units[g] * 4) = o;
            }
        }
    }
}

inline void ink_launch_flash_gqa_pf_tile(
    cudaStream_t st, const float* q, const float* rel_table, const float* sinks, const float* gate_attn,
    const InkKvVisitDesc& kv, int slot0, const int32_t* q_pos, float* out, int M) {
    const dim3 gr16((M + 15) / 16, kInkKVHeads);
    const dim3 gr48((M + 47) / 48, kInkKVHeads);
    const bool swa = kv.is_swa;
    const bool host = !swa && kv.host_cap > 0;   // a host K/V tail pays per row tile: share the tile across 48 rows (the most that keeps the baseline registers)
#define INK_PFTILE_CASE(FMT_)                                                                                       \
    if (swa)        k_ink_flash_gqa_pf_tile<FMT_, true, 16><<<gr16, 128, 0, st>>>(q, rel_table, sinks, gate_attn, kv, slot0, q_pos, out, M); \
    else if (host)  k_ink_flash_gqa_pf_tile<FMT_, false, 48><<<gr48, 384, 0, st>>>(q, rel_table, sinks, gate_attn, kv, slot0, q_pos, out, M); \
    else            k_ink_flash_gqa_pf_tile<FMT_, false, 16><<<gr16, 128, 0, st>>>(q, rel_table, sinks, gate_attn, kv, slot0, q_pos, out, M);
    switch (kv.kv_fmt) {
        case 0: INK_PFTILE_CASE(0) break;
        case 1: INK_PFTILE_CASE(1) break;
        case 2: INK_PFTILE_CASE(2) break;
        default: INK_PFTILE_CASE(3) break;
    }
#undef INK_PFTILE_CASE
}

// ============================================================================
// Tensor Core Prefill Flash-GQA Helpers (cuBLAS BF16 on sm_80+ and FP16 on sm_60..sm_75 -> 6-15x faster prefill!)
// ============================================================================
template <bool USE_FP16>
__device__ __forceinline__ uint16_t pf_cvt_from_f32(float v) {
    if constexpr (USE_FP16) {
        v = fminf(fmaxf(v, -65504.0f), 65504.0f);
        __half h = __float2half_rn(v);
        return *reinterpret_cast<const uint16_t*>(&h);
    } else {
        __nv_bfloat16 b = __float2bfloat16_rn(v);
        return *reinterpret_cast<const uint16_t*>(&b);
    }
}

template <bool USE_FP16 = false>
__global__ void __launch_bounds__(128) k_ink_pf_pack_q(
    const float* __restrict__ q,        // [M, 24, 128]
    void* __restrict__ q_out_v,         // [24, M, 128] BF16 or FP16
    int M) {
    const int h = blockIdx.x;  // 0..23
    const int m = blockIdx.y;  // 0..M-1
    const int d = threadIdx.x; // 0..127
    if (h >= kInkHeads || m >= M) return;
    uint16_t* q_out = reinterpret_cast<uint16_t*>(q_out_v);
    q_out[((size_t)h * M + m) * kInkHeadDim + d] = pf_cvt_from_f32<USE_FP16>(q[((size_t)m * kInkHeads + h) * kInkHeadDim + d]);
}

template <bool USE_FP16 = false>
__global__ void __launch_bounds__(128) k_ink_pf_pack_kv(
    InkKvVisitDesc kv,
    int slot0, int k_start, int K_len,
    void* __restrict__ k_out_v,         // [24, K_len, 128] BF16 or FP16
    void* __restrict__ v_out_v) {       // [24, K_len, 128] BF16 or FP16
    const int kh = blockIdx.x;  // 0..7
    const int ki = blockIdx.y;  // 0..K_len-1
    const int d  = threadIdx.x; // 0..127
    if (kh >= kInkKVHeads || ki >= K_len) return;
    const int kp = k_start + ki;
    const int p_idx = kv.is_swa ? (kp % kv.cap_pos) : min(max(kp, 0), kv.cap_pos - 1);
    const bool use_host = (!kv.is_swa && kv.host_cap > 0 && p_idx >= kv.dev_cap);
    const int stride = use_host ? kv.host_cap : (kv.host_cap > 0 ? kv.dev_cap : kv.cap_pos);
    const int pos_l  = use_host ? (p_idx - kv.dev_cap) : p_idx;
    const size_t hbase = ((size_t)slot0 * stride + pos_l) * kInkKVHeads + kh;
    const size_t base  = hbase * kInkHeadDim + d;
    const __half*  pk16 = use_host ? kv.h_k_f16 : kv.k_f16;
    const __half*  pv16 = use_host ? kv.h_v_f16 : kv.v_f16;
    const uint8_t* pk8  = use_host ? kv.h_k_f8  : kv.k_f8;
    const uint8_t* pv8  = use_host ? kv.h_v_f8  : kv.v_f8;
    const float*   pksc = use_host ? kv.h_k_sc  : kv.k_sc;
    const float*   pvsc = use_host ? kv.h_v_sc  : kv.v_sc;
    uint16_t kb, vb;
    if constexpr (USE_FP16) {
        if (kv.kv_fmt == 0) {
            kb = *reinterpret_cast<const uint16_t*>(&pk16[base]);
            vb = *reinterpret_cast<const uint16_t*>(&pv16[base]);
        } else {
            float kf, vf;
            if (kv.kv_fmt == 1) {
                kf = e4m3_to_f32(pk8[base]) * pksc[hbase];
                vf = e4m3_to_f32(pv8[base]) * pvsc[hbase];
            } else if (kv.kv_fmt == 2) {
                kf = (float)(int8_t)pk8[base] * pksc[hbase];
                vf = (float)(int8_t)pv8[base] * pvsc[hbase];
            } else {
                kf = (float)(int8_t)pk8[base] * pksc[hbase];
                const uint8_t pb = pv8[hbase * (kInkHeadDim / 2) + (d >> 1)];
                const int qv = (int)((d & 1) ? (pb >> 4) : (pb & 0xFu)) - 8;
                vf = (float)qv * pvsc[hbase];
            }
            kb = pf_cvt_from_f32<true>(kf);
            vb = pf_cvt_from_f32<true>(vf);
        }
    } else {
        float kf, vf;
        if (kv.kv_fmt == 0) {
            kf = __half2float(pk16[base]);
            vf = __half2float(pv16[base]);
        } else if (kv.kv_fmt == 1) {
            kf = e4m3_to_f32(pk8[base]) * pksc[hbase];
            vf = e4m3_to_f32(pv8[base]) * pvsc[hbase];
        } else if (kv.kv_fmt == 2) {
            kf = (float)(int8_t)pk8[base] * pksc[hbase];
            vf = (float)(int8_t)pv8[base] * pvsc[hbase];
        } else {
            kf = (float)(int8_t)pk8[base] * pksc[hbase];
            const uint8_t pb = pv8[hbase * (kInkHeadDim / 2) + (d >> 1)];
            const int qv = (int)((d & 1) ? (pb >> 4) : (pb & 0xFu)) - 8;
            vf = (float)qv * pvsc[hbase];
        }
        kb = pf_cvt_from_f32<false>(kf);
        vb = pf_cvt_from_f32<false>(vf);
    }
    uint16_t* k_out = reinterpret_cast<uint16_t*>(k_out_v);
    uint16_t* v_out = reinterpret_cast<uint16_t*>(v_out_v);
    const int h0 = 3 * kh;
    k_out[((size_t)(h0 + 0) * K_len + ki) * kInkHeadDim + d] = kb;
    k_out[((size_t)(h0 + 1) * K_len + ki) * kInkHeadDim + d] = kb;
    k_out[((size_t)(h0 + 2) * K_len + ki) * kInkHeadDim + d] = kb;
    v_out[((size_t)(h0 + 0) * K_len + ki) * kInkHeadDim + d] = vb;
    v_out[((size_t)(h0 + 1) * K_len + ki) * kInkHeadDim + d] = vb;
    v_out[((size_t)(h0 + 2) * K_len + ki) * kInkHeadDim + d] = vb;
}

// 1-Pass Register-Cached RelPos + Causal/SWA Mask + Exact Per-Query Sink Softmax -> BF16/FP16 probs [24, C, K_sub]!
template <bool USE_FP16 = false>
__global__ void __launch_bounds__(256) k_ink_pf_softmax_rel_sink(
    const float* __restrict__ scores,     // [24, C, K_len] F32 (already scaled by 1/sqrt(128))
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    const float* __restrict__ sinks,      // [M, 24]
    void* __restrict__ probs_v,           // [24, C, K_len] BF16 or FP16
    int q0, int C, int k_start, int K_len, int p0, bool is_swa) {
    const int ci = blockIdx.x;  // 0..C-1
    const int h  = blockIdx.y;  // 0..23
    if (ci >= C || h >= kInkHeads) return;
    const int tid = threadIdx.x;
    const int m = q0 + ci;
    const int qp = p0 + m;
    const float* sc_row = scores + ((size_t)h * C + ci) * K_len;
    const float* rt = rel_table + ((size_t)m * kInkHeads + h) * (kInkRelExtent + 1);
    const float sk = sinks[(size_t)m * kInkHeads + h];
    uint16_t* pr_row = reinterpret_cast<uint16_t*>(probs_v) + ((size_t)h * C + ci) * K_len;
    __shared__ float sh[32];

    if (K_len <= 2048) {
        float reg_v[8];
        uint8_t reg_ok[8];
        float mx = (tid == 0) ? sk : -1e30f;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int ki = t * 256 + tid;
            if (ki < K_len) {
                const int kp = k_start + ki;
                const int dist = qp - kp;
                const bool ok = (kp <= qp) && (!is_swa || dist < kInkSwaWin);
                reg_ok[t] = ok ? 1 : 0;
                if (ok) {
                    const float v = sc_row[ki] + rt[min(dist, kInkRelExtent)];
                    reg_v[t] = v;
                    mx = fmaxf(mx, v);
                }
            } else {
                reg_ok[t] = 0;
            }
        }
        mx = warp_max(mx);
        if ((tid & 31) == 0) sh[tid >> 5] = mx;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? sh[tid] : -1e30f;
            v = warp_max(v);
            if (tid == 0) sh[0] = v;
        }
        __syncthreads();
        const float mg = sh[0];
        __syncthreads();

        float lsum = (tid == 0) ? __expf(sk - mg) : 0.0f;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (reg_ok[t]) {
                const float e = __expf(reg_v[t] - mg);
                reg_v[t] = e;
                lsum += e;
            }
        }
        lsum = block_sum(lsum, sh);
        const float inv_l = 1.0f / lsum;

#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int ki = t * 256 + tid;
            if (ki < K_len) {
                pr_row[ki] = pf_cvt_from_f32<USE_FP16>(reg_ok[t] ? (reg_v[t] * inv_l) : 0.0f);
            }
        }
        return;
    }

    // General fallback for K_len > 2048
    float mx = (tid == 0) ? sk : -1e30f;
    for (int ki = tid; ki < K_len; ki += 256) {
        const int kp = k_start + ki;
        const int dist = qp - kp;
        if ((kp <= qp) && (!is_swa || dist < kInkSwaWin)) {
            mx = fmaxf(mx, sc_row[ki] + rt[min(dist, kInkRelExtent)]);
        }
    }
    mx = warp_max(mx);
    if ((tid & 31) == 0) sh[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sh[tid] : -1e30f;
        v = warp_max(v);
        if (tid == 0) sh[0] = v;
    }
    __syncthreads();
    const float mg = sh[0];

    float lsum = (tid == 0) ? __expf(sk - mg) : 0.0f;
    for (int ki = tid; ki < K_len; ki += 256) {
        const int kp = k_start + ki;
        const int dist = qp - kp;
        if ((kp <= qp) && (!is_swa || dist < kInkSwaWin)) {
            lsum += __expf(sc_row[ki] + rt[min(dist, kInkRelExtent)] - mg);
        }
    }
    lsum = block_sum(lsum, sh);
    const float inv_l = 1.0f / lsum;
    for (int ki = tid; ki < K_len; ki += 256) {
        const int kp = k_start + ki;
        const int dist = qp - kp;
        float p = 0.0f;
        if ((kp <= qp) && (!is_swa || dist < kInkSwaWin)) {
            p = __expf(sc_row[ki] + rt[min(dist, kInkRelExtent)] - mg) * inv_l;
        }
        pr_row[ki] = pf_cvt_from_f32<USE_FP16>(p);
    }
}

// Unpack O [24, C, 128] F32 -> out [q0..q0+C-1, 24, 128] F32 with fused * sigmoid(gate_attn)!
__global__ void __launch_bounds__(128) k_ink_pf_unpack_o_gate(
    const float* __restrict__ o_in,       // [24, C, 128]
    const float* __restrict__ gate_attn,  // [M, 24, 128]
    float* __restrict__ out,              // [M, 24, 128]
    int q0, int C) {
    const int h  = blockIdx.x;  // 0..23
    const int ci = blockIdx.y;  // 0..C-1
    const int d  = threadIdx.x; // 0..127
    if (h >= kInkHeads || ci >= C) return;
    const size_t ob = ((size_t)(q0 + ci) * kInkHeads + h) * kInkHeadDim + d;
    float v = o_in[((size_t)h * C + ci) * kInkHeadDim + d];
    if (gate_attn) v *= 1.0f / (1.0f + __expf(-gate_attn[ob]));
    out[ob] = v;
}

// ---- O(1)-VRAM KV-Tiled Online-Softmax Tensor Core Prefill Helpers (Fixes #6609 28k OOM & #6605 27k hang!) ----
// Bounded to KV_TILE <= 2048 so prefill workspace is strictly <= ~114 MiB forever (even at 256K..1M context)!
__global__ void __launch_bounds__(128) k_ink_pf_online_init(
    const float* __restrict__ sinks,      // [M, 24]
    float* __restrict__ m_acc,            // [24, C]
    float* __restrict__ l_acc,            // [24, C]
    float* __restrict__ o_acc,            // [24, C, 128]
    int q0, int C) {
    const int h  = blockIdx.x;  // 0..23
    const int ci = blockIdx.y;  // 0..C-1
    const int d  = threadIdx.x; // 0..127
    if (h >= kInkHeads || ci >= C) return;
    if (d == 0) {
        const size_t idx = (size_t)h * C + ci;
        m_acc[idx] = sinks[(size_t)(q0 + ci) * kInkHeads + h];
        l_acc[idx] = 1.0f;
    }
    o_acc[((size_t)h * C + ci) * kInkHeadDim + d] = 0.0f;
}

template <bool USE_FP16 = false>
__global__ void __launch_bounds__(256) k_ink_pf_softmax_tile_online(
    const float* __restrict__ scores,     // [24, C, K_t] F32 (K_t <= 2048)
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    void* __restrict__ probs_v,           // [24, C, K_t] BF16 or FP16 (unnormalized exp(s - m_new))
    float* __restrict__ m_acc,            // [24, C] in/out
    float* __restrict__ l_acc,            // [24, C] in/out
    float* __restrict__ alpha_out,        // [24, C] exp(m_old - m_new)
    int q0, int C, int k_tile_start, int K_t, int p0, bool is_swa) {
    const int ci = blockIdx.x;  // 0..C-1
    const int h  = blockIdx.y;  // 0..23
    if (ci >= C || h >= kInkHeads) return;
    const int tid = threadIdx.x;
    const int m   = q0 + ci;
    const int qp  = p0 + m;
    const size_t st_idx = (size_t)h * C + ci;
    const float* sc_row = scores + st_idx * K_t;
    const float* rt     = rel_table + ((size_t)m * kInkHeads + h) * (kInkRelExtent + 1);
    uint16_t* pr_row    = reinterpret_cast<uint16_t*>(probs_v) + st_idx * K_t;
    __shared__ float sh[32];

    const float m_old = m_acc[st_idx];
    float reg_v[8];
    uint8_t reg_ok[8];
    float mx = (tid == 0) ? m_old : -1e30f;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int ki = t * 256 + tid;
        if (ki < K_t) {
            const int kp = k_tile_start + ki;
            const int dist = qp - kp;
            const bool ok = (kp <= qp) && (!is_swa || dist < kInkSwaWin);
            reg_ok[t] = ok ? 1 : 0;
            if (ok) {
                const float v = sc_row[ki] + rt[min(dist, kInkRelExtent)];
                reg_v[t] = v;
                mx = fmaxf(mx, v);
            }
        } else {
            reg_ok[t] = 0;
        }
    }
    mx = warp_max(mx);
    if ((tid & 31) == 0) sh[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sh[tid] : -1e30f;
        v = warp_max(v);
        if (tid == 0) sh[0] = v;
    }
    __syncthreads();
    const float m_new = sh[0];
    __syncthreads();

    const float alpha = __expf(m_old - m_new);
    float tile_l = 0.0f;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int ki = t * 256 + tid;
        if (ki < K_t) {
            const float e = reg_ok[t] ? __expf(reg_v[t] - m_new) : 0.0f;
            tile_l += e;
            pr_row[ki] = pf_cvt_from_f32<USE_FP16>(e);
        }
    }
    tile_l = block_sum(tile_l, sh);
    if (tid == 0) {
        m_acc[st_idx]     = m_new;
        l_acc[st_idx]     = l_acc[st_idx] * alpha + tile_l;
        alpha_out[st_idx] = alpha;
    }
}

__global__ void __launch_bounds__(128) k_ink_pf_accum_tile(
    const float* __restrict__ o_tile,     // [24, C, 128]
    const float* __restrict__ alpha_in,   // [24, C]
    const float* __restrict__ l_acc,      // [24, C]
    float* __restrict__ o_acc,            // [24, C, 128]
    const float* __restrict__ gate_attn,  // [M, 24, 128]
    float* __restrict__ out,              // [M, 24, 128] (written on is_last!)
    int q0, int C, bool is_last) {
    const int h  = blockIdx.x;  // 0..23
    const int ci = blockIdx.y;  // 0..C-1
    const int d  = threadIdx.x; // 0..127
    if (h >= kInkHeads || ci >= C) return;
    const size_t st_idx = (size_t)h * C + ci;
    const size_t oi = st_idx * kInkHeadDim + d;
    const float v = o_acc[oi] * alpha_in[st_idx] + o_tile[oi];
    if (!is_last) {
        o_acc[oi] = v;
    } else {
        float res = v / l_acc[st_idx];
        const size_t ob = ((size_t)(q0 + ci) * kInkHeads + h) * kInkHeadDim + d;
        if (gate_attn) res *= 1.0f / (1.0f + __expf(-gate_attn[ob]));
        out[ob] = res;
    }
}

}  // namespace strata::ink
