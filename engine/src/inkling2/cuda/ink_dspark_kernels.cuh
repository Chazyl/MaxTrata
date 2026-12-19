// engine/src/inkling2/cuda/ink_dspark_kernels.cuh - Shared DSpark/DFlash2 drafter CUDA kernels
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#pragma once

#include "ink_attn.cuh"
#include "ink_cuda.cuh"
#include "ink_maxwell_kernels.cuh"
#include "ink_sm120_cfg.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::ink {

constexpr int kDsparkAttnSplits = 6;  // 8 kv heads * 6 = 48 CTAs = 3 concurrent blocks on each of Maxwell's 16 SMs

// ============================================================================
// 5. Batched Multi-Slot DSpark Block-8 Kernels (for B = 1..64 Concurrent Slots!)
// ============================================================================

/// Mix 4 taps for M tokens belonging to arbitrary slots & positions into per-slot d_f_rnn [max_slots, frnn_cap, 2304]!
__global__ void __launch_bounds__(256) k_dspark_mix_taps_ring_slots(
    const float* __restrict__ tap0,
    const float* __restrict__ tap1,
    const float* __restrict__ tap2,
    const float* __restrict__ tap3,
    const float* __restrict__ fuse_w,
    int row,
    const float* __restrict__ norm_w,
    float* __restrict__ out_ring,       // [max_slots, ring_cap, 2304]
    const int32_t* __restrict__ slots,  // [M] (null -> slot0)
    int slot0,
    const int32_t* __restrict__ pos,    // [M]
    int ring_cap, int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    __shared__ float sw[4], sh[32];
    if (tid == 0) {
        const float* fw = fuse_w + row * 4;
        float mx = fmaxf(fmaxf(fw[0], fw[1]), fmaxf(fw[2], fw[3]));
        float e0 = expf(fw[0] - mx), e1 = expf(fw[1] - mx), e2 = expf(fw[2] - mx), e3 = expf(fw[3] - mx);
        float inv = 1.0f / (e0 + e1 + e2 + e3);
        sw[0] = e0 * inv; sw[1] = e1 * inv; sw[2] = e2 * inv; sw[3] = e3 * inv;
    }
    __syncthreads();
    const int sl = slots ? slots[m] : slot0;
    const int p  = pos[m];
    const size_t src_off = (size_t)m * kInkHidden;
    const int dst_idx = p % ring_cap;
    float* dst = out_ring + ((size_t)sl * ring_cap + dst_idx) * kInkHidden;
    float ss = 0.0f;
    for (int d = tid; d < kInkHidden; d += 256) {
        float v = sw[0] * tap0[src_off + d] + sw[1] * tap1[src_off + d] + sw[2] * tap2[src_off + d] + sw[3] * tap3[src_off + d];
        dst[d] = v;
        ss += v * v;
    }
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / (float)kInkHidden + kInkRmsEps);
    for (int d = tid; d < kInkHidden; d += 256) dst[d] = dst[d] * inv * norm_w[d];
}

/// Fill DSpark input [B, 8, 2304]: token 0 = embed_norm(anchor_ids[b]), tokens 1..7 = mask_embed!
__global__ void __launch_bounds__(256) k_dspark_embed_mask_batch(
    const uint8_t* __restrict__ emb_raw,
    int emb_fmt,
    const float* __restrict__ norm_w,
    const float* __restrict__ mask_e,
    const int32_t* __restrict__ anchor_ids, // [B]
    float* __restrict__ dst_cur,            // [B * 8, 2304]
    int B) {
    const int b = blockIdx.y;
    const int s = blockIdx.x;  // 0..7
    const int tid = threadIdx.x;
    if (b >= B || s >= kInkDsparkBlock) return;
    float* dst = dst_cur + ((size_t)b * kInkDsparkBlock + s) * kInkHidden;
    if (s > 0) {
        for (int d = tid; d < kInkHidden; d += 256) dst[d] = mask_e[d];
        return;
    }
    const int32_t tok = anchor_ids[b];
    __shared__ float sh[32];
    float ss = 0.0f;
    for (int d = tid; d < kInkHidden; d += 256) {
        float v = 0.0f;
        if (emb_fmt == FMT_BF16) {
            v = bf16_to_f32(reinterpret_cast<const uint16_t*>(emb_raw)[(size_t)tok * kInkHidden + d]);
        } else if (emb_fmt == FMT_F32) {
            v = reinterpret_cast<const float*>(emb_raw)[(size_t)tok * kInkHidden + d];
        } else if (emb_fmt == FMT_Q8ROW) {
            const float sc = reinterpret_cast<const float*>(emb_raw)[tok];
            v = (float)reinterpret_cast<const int8_t*>(emb_raw + (size_t)kInkVocabPad * 4)[(size_t)tok * kInkHidden + d] * sc;
        }
        dst[d] = v;
        ss += v * v;
    }
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / (float)kInkHidden + kInkRmsEps);
    for (int d = tid; d < kInkHidden; d += 256) dst[d] = dst[d] * inv * norm_w[d];
}

/// Batched Multi-Slot Non-Causal DSpark Block-8 Attention across B slots (uses per-slot ctx_k/v [max_slots, ctx_cap, 8, 128])!
/// Grouped 24x (3 GQA heads x 8 block tokens) per CTA -> reads mapped-host ctx_k/v ONCE per (slot, kh) instead of 24x!
/// Grid = dim3(kInkKVHeads, B), Block = 128 (4 warps, 6 queries/warp, 28 KiB SMEM).
__global__ void __launch_bounds__(128) k_dspark_block_attn_batch(
    const float* __restrict__ q,           // [B * 8, 24, 128]
    const float* __restrict__ kd,          // [B * 8, 8, 128]
    const float* __restrict__ vd,          // [B * 8, 8, 128]
    const __half* __restrict__ ctx_k,      // [max_slots, ctx_cap, 8, 128] (VRAM or Mapped Host!)
    const __half* __restrict__ ctx_v,      // [max_slots, ctx_cap, 8, 128]
    const int32_t* __restrict__ slot_ids,  // [B]
    const int32_t* __restrict__ apos_arr,  // [B]
    bool is_swa,
    int swa_win,
    int ctx_cap,
    int B,
    int block_rows,
    float* __restrict__ out) {             // [B * 8, 24, 128]
    const int kh = blockIdx.x;  // 0..7
    const int b  = blockIdx.y;  // 0..B-1
    if (b >= B || kh >= kInkKVHeads || block_rows > kInkDsparkBlock) return;

    const int sl   = slot_ids ? slot_ids[b] : 0;
    const int apos = apos_arr[b];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale = 0.08838834764831845f;

    __shared__ float s_q[kInkDsparkBlock][3][kInkHeadDim];  // 12 KiB
    __shared__ float s_k[16][kInkHeadDim];                  // 8 KiB
    __shared__ float s_v[16][kInkHeadDim];                  // 8 KiB

    const int kNQ = block_rows * 3;
    for (int idx = warp; idx < kNQ; idx += 4) {
        const int s = idx / 3;
        const int g = idx % 3;
        const int h = kh * 3 + g;
        const int row = b * kInkDsparkBlock + s;
        *(float4*)(&s_q[s][g][lane * 4]) = *(const float4*)(q + ((size_t)row * kInkHeads + h) * kInkHeadDim + lane * 4);
    }
    __syncthreads();

    constexpr int kQPerWarp = 6;  // 24 / 4 = 6
    float mq[kQPerWarp], lq[kQPerWarp];
    float a0[kQPerWarp], a1[kQPerWarp], a2[kQPerWarp], a3[kQPerWarp];
#pragma unroll
    for (int qi = 0; qi < kQPerWarp; ++qi) {
        mq[qi] = -1e30f; lq[qi] = 0.0f;
        a0[qi] = a1[qi] = a2[qi] = a3[qi] = 0.0f;
    }

    const int c0    = is_swa ? max(0, apos - swa_win + 1) : 0;
    const int c_end = is_swa ? apos : min(apos, ctx_cap);
    const size_t sl_base = (size_t)sl * ctx_cap;

    // 1. Attend to context KV in 16-position cooperative tiles (reads ctx_k/v ONCE across all 24 queries!)
    for (int kt = c0; kt < c_end; kt += 16) {
        const int nt = min(16, c_end - kt);
        for (int j = warp; j < nt; j += 4) {
            const int kp = kt + j;
            const int p_idx = is_swa ? (kp % ctx_cap) : kp;
            const size_t base = ((sl_base + p_idx) * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
            const uint2 k2 = *(const uint2*)(ctx_k + base);
            const uint2 v2 = *(const uint2*)(ctx_v + base);
            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k2.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k2.y));
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v2.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v2.y));
            *(float4*)(&s_k[j][lane * 4]) = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
            *(float4*)(&s_v[j][lane * 4]) = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
        }
        __syncthreads();
#pragma unroll
        for (int qi = 0; qi < kQPerWarp; ++qi) {
            const int idx = warp + qi * 4;
            if (idx >= kNQ) continue;
            const int s = idx / 3;
            const int g = idx % 3;
            const float4 qv = *(const float4*)(&s_q[s][g][lane * 4]);
            float mw = mq[qi], lw = lq[qi];
            float o0 = a0[qi], o1 = a1[qi], o2 = a2[qi], o3 = a3[qi];
            for (int j = 0; j < nt; ++j) {
                const float4 kv4 = *(const float4*)(&s_k[j][lane * 4]);
                float dot = qv.x * kv4.x + qv.y * kv4.y + qv.z * kv4.z + qv.w * kv4.w;
                dot = warp_sum(dot) * scale;
                const float mn = fmaxf(mw, dot);
                const float al = __expf(mw - mn);
                const float p  = __expf(dot - mn);
                const float4 vv4 = *(const float4*)(&s_v[j][lane * 4]);
                lw = lw * al + p;
                o0 = o0 * al + p * vv4.x; o1 = o1 * al + p * vv4.y;
                o2 = o2 * al + p * vv4.z; o3 = o3 * al + p * vv4.w;
                mw = mn;
            }
            mq[qi] = mw; lq[qi] = lw;
            a0[qi] = o0; a1[qi] = o1; a2[qi] = o2; a3[qi] = o3;
        }
        __syncthreads();
    }

    // 2. Attend to the active local block K/V vectors (non-causal)
    const size_t blk_base = (size_t)b * kInkDsparkBlock;
    for (int j = warp; j < block_rows; j += 4) {
        const size_t base = ((blk_base + j) * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
        *(float4*)(&s_k[j][lane * 4]) = *(const float4*)(kd + base);
        *(float4*)(&s_v[j][lane * 4]) = *(const float4*)(vd + base);
    }
    __syncthreads();
#pragma unroll
    for (int qi = 0; qi < kQPerWarp; ++qi) {
        const int idx = warp + qi * 4;
        if (idx >= kNQ) continue;
        const int s = idx / 3;
        const int g = idx % 3;
        const int h = kh * 3 + g;
        const int row = b * kInkDsparkBlock + s;
        const float4 qv = *(const float4*)(&s_q[s][g][lane * 4]);
        float mw = mq[qi], lw = lq[qi];
        float o0 = a0[qi], o1 = a1[qi], o2 = a2[qi], o3 = a3[qi];
#pragma unroll
        for (int j = 0; j < kInkDsparkBlock; ++j) {
            if (j >= block_rows) break;
            const float4 kv4 = *(const float4*)(&s_k[j][lane * 4]);
            float dot = qv.x * kv4.x + qv.y * kv4.y + qv.z * kv4.z + qv.w * kv4.w;
            dot = warp_sum(dot) * scale;
            const float mn = fmaxf(mw, dot);
            const float al = __expf(mw - mn);
            const float p  = __expf(dot - mn);
            const float4 vv4 = *(const float4*)(&s_v[j][lane * 4]);
            lw = lw * al + p;
            o0 = o0 * al + p * vv4.x; o1 = o1 * al + p * vv4.y;
            o2 = o2 * al + p * vv4.z; o3 = o3 * al + p * vv4.w;
            mw = mn;
        }
        const float inv = 1.0f / fmaxf(lw, 1e-20f);
        const size_t ob = ((size_t)row * kInkHeads + h) * kInkHeadDim + lane * 4;
        *(float4*)(out + ob) = make_float4(o0 * inv, o1 * inv, o2 * inv, o3 * inv);
    }
}

#if defined(STRATA_INK_MAXWELL)
/// Maxwell single-slot split by head group: three CTAs per KV head (one per GQA head) with one query per warp.
/// Same per-query arithmetic and key order as k_dspark_block_attn_batch, just more CTAs (24 vs 8) for occupancy.
__global__ void __launch_bounds__(128) k_dspark_block_attn_batch_splitg(
    const float* __restrict__ q,           // [B * 8, 24, 128]
    const float* __restrict__ kd,          // [B * 8, 8, 128]
    const float* __restrict__ vd,          // [B * 8, 8, 128]
    const __half* __restrict__ ctx_k,      // [ctx_cap, 8, 128]
    const __half* __restrict__ ctx_v,      // [ctx_cap, 8, 128]
    const int32_t* __restrict__ apos_arr,  // [1]
    bool is_swa,
    int swa_win,
    int ctx_cap,
    int block_rows,
    float* __restrict__ out) {             // [B * 8, 24, 128]
    const int kh = blockIdx.x;
    const int g  = blockIdx.y;
    if (kh >= kInkKVHeads || g >= 3 || block_rows > kInkDsparkBlock) return;
    const int apos = apos_arr[0];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale = 0.08838834764831845f;

    __shared__ float s_q[kInkDsparkBlock][kInkHeadDim];
    __shared__ float s_k[16][kInkHeadDim];
    __shared__ float s_v[16][kInkHeadDim];

    const int h = kh * 3 + g;
    for (int s = warp; s < block_rows; s += 4) {
        *(float4*)(&s_q[s][lane * 4]) = *(const float4*)(q + ((size_t)s * kInkHeads + h) * kInkHeadDim + lane * 4);
    }
    __syncthreads();

    constexpr int kQPerWarp = 2;  // block_rows <= 8
    float mq[kQPerWarp], lq[kQPerWarp];
    float a0[kQPerWarp], a1[kQPerWarp], a2[kQPerWarp], a3[kQPerWarp];
#pragma unroll
    for (int qi = 0; qi < kQPerWarp; ++qi) {
        mq[qi] = -1e30f; lq[qi] = 0.0f;
        a0[qi] = a1[qi] = a2[qi] = a3[qi] = 0.0f;
    }

    const int c0    = is_swa ? max(0, apos - swa_win + 1) : 0;
    const int c_end = is_swa ? apos : min(apos, ctx_cap);
    for (int kt = c0; kt < c_end; kt += 16) {
        const int nt = min(16, c_end - kt);
        for (int j = warp; j < nt; j += 4) {
            const int kp = kt + j;
            const int p_idx = is_swa ? (kp % ctx_cap) : kp;
            const size_t base = ((size_t)p_idx * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
            const uint2 k2 = *(const uint2*)(ctx_k + base);
            const uint2 v2 = *(const uint2*)(ctx_v + base);
            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k2.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k2.y));
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v2.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v2.y));
            *(float4*)(&s_k[j][lane * 4]) = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
            *(float4*)(&s_v[j][lane * 4]) = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
        }
        __syncthreads();
#pragma unroll
        for (int qi = 0; qi < kQPerWarp; ++qi) {
            const int s = warp + qi * 4;
            if (s >= block_rows) continue;
            const float4 qv = *(const float4*)(&s_q[s][lane * 4]);
            float mw = mq[qi], lw = lq[qi];
            float o0 = a0[qi], o1 = a1[qi], o2 = a2[qi], o3 = a3[qi];
            for (int j = 0; j < nt; ++j) {
                const float4 kv4 = *(const float4*)(&s_k[j][lane * 4]);
                float dot = qv.x * kv4.x + qv.y * kv4.y + qv.z * kv4.z + qv.w * kv4.w;
                dot = warp_sum(dot) * scale;
                const float mn = fmaxf(mw, dot);
                const float al = __expf(mw - mn);
                const float p  = __expf(dot - mn);
                const float4 vv4 = *(const float4*)(&s_v[j][lane * 4]);
                lw = lw * al + p;
                o0 = o0 * al + p * vv4.x; o1 = o1 * al + p * vv4.y;
                o2 = o2 * al + p * vv4.z; o3 = o3 * al + p * vv4.w;
                mw = mn;
            }
            mq[qi] = mw; lq[qi] = lw;
            a0[qi] = o0; a1[qi] = o1; a2[qi] = o2; a3[qi] = o3;
        }
        __syncthreads();
    }

    for (int j = warp; j < block_rows; j += 4) {
        const size_t base = ((size_t)j * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
        *(float4*)(&s_k[j][lane * 4]) = *(const float4*)(kd + base);
        *(float4*)(&s_v[j][lane * 4]) = *(const float4*)(vd + base);
    }
    __syncthreads();
#pragma unroll
    for (int qi = 0; qi < kQPerWarp; ++qi) {
        const int s = warp + qi * 4;
        if (s >= block_rows) continue;
        const float4 qv = *(const float4*)(&s_q[s][lane * 4]);
        float mw = mq[qi], lw = lq[qi];
        float o0 = a0[qi], o1 = a1[qi], o2 = a2[qi], o3 = a3[qi];
#pragma unroll
        for (int j = 0; j < kInkDsparkBlock; ++j) {
            if (j >= block_rows) break;
            const float4 kv4 = *(const float4*)(&s_k[j][lane * 4]);
            float dot = qv.x * kv4.x + qv.y * kv4.y + qv.z * kv4.z + qv.w * kv4.w;
            dot = warp_sum(dot) * scale;
            const float mn = fmaxf(mw, dot);
            const float al = __expf(mw - mn);
            const float p  = __expf(dot - mn);
            const float4 vv4 = *(const float4*)(&s_v[j][lane * 4]);
            lw = lw * al + p;
            o0 = o0 * al + p * vv4.x; o1 = o1 * al + p * vv4.y;
            o2 = o2 * al + p * vv4.z; o3 = o3 * al + p * vv4.w;
            mw = mn;
        }
        const float inv = 1.0f / fmaxf(lw, 1e-20f);
        const size_t ob = ((size_t)s * kInkHeads + h) * kInkHeadDim + lane * 4;
        *(float4*)(out + ob) = make_float4(o0 * inv, o1 * inv, o2 * inv, o3 * inv);
    }
}
#endif

/// Split-context (context-parallel) variant of k_dspark_block_attn_batch for single-slot VRAM context.
/// One CTA per (kv head, context split); split 0 also owns the local block rows. Writes unnormalized
/// online-softmax partials for k_dspark_block_attn_merge. Grid = dim3(kInkKVHeads, n_splits), Block = 128.
__global__ void __launch_bounds__(128) k_dspark_block_attn_split(
    const float* __restrict__ q,           // [8, 24, 128]
    const float* __restrict__ kd,          // [8, 8, 128]
    const float* __restrict__ vd,          // [8, 8, 128]
    const __half* __restrict__ ctx_k,      // [ctx_cap, 8, 128]
    const __half* __restrict__ ctx_v,      // [ctx_cap, 8, 128]
    const int32_t* __restrict__ apos_arr,  // [1]
    bool is_swa,
    int swa_win,
    int ctx_cap,
    int block_rows,
    int n_splits,
    float* __restrict__ partial_ml,        // [n_splits, 8, 24, 2]
    float* __restrict__ partial_o) {       // [n_splits, 8, 24, 128]
    const int kh = blockIdx.x;
    const int sp = blockIdx.y;
    if (kh >= kInkKVHeads || sp >= n_splits || block_rows > kInkDsparkBlock) return;

    const int apos = apos_arr[0];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale = 0.08838834764831845f;

    __shared__ float s_q[kInkDsparkBlock][3][kInkHeadDim];
    __shared__ float s_k[16][kInkHeadDim];
    __shared__ float s_v[16][kInkHeadDim];

    const int kNQ = block_rows * 3;
    for (int idx = warp; idx < kNQ; idx += 4) {
        const int s = idx / 3;
        const int g = idx % 3;
        const int h = kh * 3 + g;
        *(float4*)(&s_q[s][g][lane * 4]) = *(const float4*)(q + ((size_t)s * kInkHeads + h) * kInkHeadDim + lane * 4);
    }
    __syncthreads();

    constexpr int kQPerWarp = 6;
    float mq[kQPerWarp], lq[kQPerWarp];
    float a0[kQPerWarp], a1[kQPerWarp], a2[kQPerWarp], a3[kQPerWarp];
#pragma unroll
    for (int qi = 0; qi < kQPerWarp; ++qi) {
        mq[qi] = -1e30f; lq[qi] = 0.0f;
        a0[qi] = a1[qi] = a2[qi] = a3[qi] = 0.0f;
    }

    const int c0    = is_swa ? max(0, apos - swa_win + 1) : 0;
    const int c_end = is_swa ? apos : min(apos, ctx_cap);
    const int c_len  = max(0, c_end - c0);
    const int ntiles = (c_len + 15) / 16;
    const int t0 = (int)((long long)ntiles * sp / n_splits);
    const int t1 = (int)((long long)ntiles * (sp + 1) / n_splits);
    const int kt_begin = c0 + t0 * 16;
    const int kt_stop  = min(c_end, c0 + t1 * 16);

    for (int kt = kt_begin; kt < kt_stop; kt += 16) {
        const int nt = min(16, c_end - kt);
        for (int j = warp; j < nt; j += 4) {
            const int kp = kt + j;
            const int p_idx = is_swa ? (kp % ctx_cap) : kp;
            const size_t base = ((size_t)p_idx * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
            const uint2 k2 = *(const uint2*)(ctx_k + base);
            const uint2 v2 = *(const uint2*)(ctx_v + base);
            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k2.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k2.y));
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v2.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v2.y));
            *(float4*)(&s_k[j][lane * 4]) = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
            *(float4*)(&s_v[j][lane * 4]) = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
        }
        __syncthreads();
#pragma unroll
        for (int qi = 0; qi < kQPerWarp; ++qi) {
            const int idx = warp + qi * 4;
            if (idx >= kNQ) continue;
            const int s = idx / 3;
            const int g = idx % 3;
            const float4 qv = *(const float4*)(&s_q[s][g][lane * 4]);
            float mw = mq[qi], lw = lq[qi];
            float o0 = a0[qi], o1 = a1[qi], o2 = a2[qi], o3 = a3[qi];
            for (int j = 0; j < nt; ++j) {
                const float4 kv4 = *(const float4*)(&s_k[j][lane * 4]);
                float dot = qv.x * kv4.x + qv.y * kv4.y + qv.z * kv4.z + qv.w * kv4.w;
                dot = warp_sum(dot) * scale;
                const float mn = fmaxf(mw, dot);
                const float al = __expf(mw - mn);
                const float p  = __expf(dot - mn);
                const float4 vv4 = *(const float4*)(&s_v[j][lane * 4]);
                lw = lw * al + p;
                o0 = o0 * al + p * vv4.x; o1 = o1 * al + p * vv4.y;
                o2 = o2 * al + p * vv4.z; o3 = o3 * al + p * vv4.w;
                mw = mn;
            }
            mq[qi] = mw; lq[qi] = lw;
            a0[qi] = o0; a1[qi] = o1; a2[qi] = o2; a3[qi] = o3;
        }
        __syncthreads();
    }

    if (sp == 0) {
        for (int j = warp; j < block_rows; j += 4) {
            const size_t base = ((size_t)j * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
            *(float4*)(&s_k[j][lane * 4]) = *(const float4*)(kd + base);
            *(float4*)(&s_v[j][lane * 4]) = *(const float4*)(vd + base);
        }
        __syncthreads();
#pragma unroll
        for (int qi = 0; qi < kQPerWarp; ++qi) {
            const int idx = warp + qi * 4;
            if (idx >= kNQ) continue;
            const int s = idx / 3;
            const int g = idx % 3;
            const float4 qv = *(const float4*)(&s_q[s][g][lane * 4]);
            float mw = mq[qi], lw = lq[qi];
            float o0 = a0[qi], o1 = a1[qi], o2 = a2[qi], o3 = a3[qi];
            for (int j = 0; j < block_rows; ++j) {
                const float4 kv4 = *(const float4*)(&s_k[j][lane * 4]);
                float dot = qv.x * kv4.x + qv.y * kv4.y + qv.z * kv4.z + qv.w * kv4.w;
                dot = warp_sum(dot) * scale;
                const float mn = fmaxf(mw, dot);
                const float al = __expf(mw - mn);
                const float p  = __expf(dot - mn);
                const float4 vv4 = *(const float4*)(&s_v[j][lane * 4]);
                lw = lw * al + p;
                o0 = o0 * al + p * vv4.x; o1 = o1 * al + p * vv4.y;
                o2 = o2 * al + p * vv4.z; o3 = o3 * al + p * vv4.w;
                mw = mn;
            }
            mq[qi] = mw; lq[qi] = lw;
            a0[qi] = o0; a1[qi] = o1; a2[qi] = o2; a3[qi] = o3;
        }
    }

#pragma unroll
    for (int qi = 0; qi < kQPerWarp; ++qi) {
        const int idx = warp + qi * 4;
        if (idx >= kNQ) continue;
        const int s = idx / 3;
        const int g = idx % 3;
        const int h = kh * 3 + g;
        const int pidx = (sp * kInkDsparkBlock + s) * kInkHeads + h;
        *(float2*)(partial_ml + (size_t)pidx * 2) = make_float2(mq[qi], lq[qi]);
        *(float4*)(partial_o + (size_t)pidx * kInkHeadDim + lane * 4) =
            make_float4(a0[qi], a1[qi], a2[qi], a3[qi]);
    }
}

/// Merge split-context partials (m, l, o) into the final DSpark block attention output.
/// Grid = dim3(ceil(kInkHeads/4), block_rows), Block = 128 (4 warps, one head per warp).
__global__ void __launch_bounds__(128) k_dspark_block_attn_merge(
    const float* __restrict__ partial_ml,  // [n_splits, 8, 24, 2]
    const float* __restrict__ partial_o,   // [n_splits, 8, 24, 128]
    int n_splits,
    int block_rows,
    float* __restrict__ out) {             // [8, 24, 128]
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 4 + warp;
    const int s = blockIdx.y;
    if (h >= kInkHeads || s >= block_rows) return;
    const int base_q = s * kInkHeads + h;

    float M = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const int qidx = sp * kInkDsparkBlock * kInkHeads + base_q;
        const float2 ml = *(const float2*)(partial_ml + (size_t)qidx * 2);
        if (ml.y > 0.0f) M = fmaxf(M, ml.x);
    }
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float lsum = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const int qidx = sp * kInkDsparkBlock * kInkHeads + base_q;
        const float2 ml = *(const float2*)(partial_ml + (size_t)qidx * 2);
        if (!(ml.y > 0.0f)) continue;
        const float w = __expf(ml.x - M);
        lsum += ml.y * w;
        const float4 oo = *(const float4*)(partial_o + (size_t)qidx * kInkHeadDim + lane * 4);
        acc.x += oo.x * w; acc.y += oo.y * w; acc.z += oo.z * w; acc.w += oo.w * w;
    }
    const float inv = 1.0f / fmaxf(lsum, 1e-20f);
    const size_t ob = ((size_t)s * kInkHeads + h) * kInkHeadDim + lane * 4;
    *(float4*)(out + ob) = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
}

/// FP8 Mapped-Host Variant of Batched Multi-Slot Non-Causal DSpark Block-8 Attention (2x less PCIe traffic!).
/// Grid = dim3(kInkKVHeads, B), Block = 128 (4 warps, 6 queries/warp, 20 KiB SMEM).
__global__ void __launch_bounds__(128) k_dspark_block_attn_batch_fp8(
    const float* __restrict__ q,           // [B * 8, 24, 128]
    const float* __restrict__ kd,          // [B * 8, 8, 128]
    const float* __restrict__ vd,          // [B * 8, 8, 128]
    InkKvVisitDesc kv,                     // [max_slots, ctx_cap, 8, 128] FP8 (kv_fmt=1)
    const int32_t* __restrict__ slot_ids,  // [B]
    const int32_t* __restrict__ apos_arr,  // [B]
    bool is_swa,
    int swa_win,
    int ctx_cap,
    int B,
    int block_rows,
    float* __restrict__ out) {             // [B * 8, 24, 128]
    const int kh = blockIdx.x;
    const int b  = blockIdx.y;
    if (b >= B || kh >= kInkKVHeads || block_rows > kInkDsparkBlock) return;

    const int sl   = slot_ids ? slot_ids[b] : 0;
    const int apos = apos_arr[b];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale = 0.08838834764831845f;

    __shared__ float  s_q[kInkDsparkBlock][3][kInkHeadDim];  // 12 KiB
    __shared__ float4 s_k[16][32];                           // 8 KiB (ZERO FP16 conversions!)
    __shared__ float4 s_v[16][32];                           // 8 KiB

    const int kNQ = block_rows * 3;
    for (int idx = warp; idx < kNQ; idx += 4) {
        const int s = idx / 3;
        const int g = idx % 3;
        const int h = kh * 3 + g;
        const int row = b * kInkDsparkBlock + s;
        *(float4*)(&s_q[s][g][lane * 4]) = *(const float4*)(q + ((size_t)row * kInkHeads + h) * kInkHeadDim + lane * 4);
    }
    __syncthreads();

    constexpr int kQPerWarp = 6;
    float mq[kQPerWarp], lq[kQPerWarp];
    float a0[kQPerWarp], a1[kQPerWarp], a2[kQPerWarp], a3[kQPerWarp];
#pragma unroll
    for (int qi = 0; qi < kQPerWarp; ++qi) {
        mq[qi] = -1e30f; lq[qi] = 0.0f;
        a0[qi] = a1[qi] = a2[qi] = a3[qi] = 0.0f;
    }

    const int c0    = is_swa ? max(0, apos - swa_win + 1) : 0;
    const int c_end = is_swa ? apos : min(apos, ctx_cap);

    for (int kt = c0; kt < c_end; kt += 16) {
        const int nt = min(16, c_end - kt);
        for (int j = warp; j < nt; j += 4) {
            const int kp = kt + j;
            const int p_idx = kv.is_swa ? (kp % kv.cap_pos) : kp;
            float4 kv4, vv4;
            ink_kv_load4(kv, sl, p_idx, kh, lane, kv4, vv4);
            s_k[j][lane] = kv4;
            s_v[j][lane] = vv4;
        }
        __syncthreads();
#pragma unroll
        for (int qi = 0; qi < kQPerWarp; ++qi) {
            const int idx = warp + qi * 4;
            if (idx >= kNQ) continue;
            const int s = idx / 3;
            const int g = idx % 3;
            const float4 qv = *(const float4*)(&s_q[s][g][lane * 4]);
            float mw = mq[qi], lw = lq[qi];
            float o0 = a0[qi], o1 = a1[qi], o2 = a2[qi], o3 = a3[qi];
            for (int j = 0; j < nt; ++j) {
                const float4 kv4 = s_k[j][lane];
                float dot = qv.x * kv4.x + qv.y * kv4.y + qv.z * kv4.z + qv.w * kv4.w;
                dot = warp_sum(dot) * scale;
                const float mn = fmaxf(mw, dot);
                const float al = __expf(mw - mn);
                const float p  = __expf(dot - mn);
                const float4 vv4 = s_v[j][lane];
                lw = lw * al + p;
                o0 = o0 * al + p * vv4.x; o1 = o1 * al + p * vv4.y;
                o2 = o2 * al + p * vv4.z; o3 = o3 * al + p * vv4.w;
                mw = mn;
            }
            mq[qi] = mw; lq[qi] = lw;
            a0[qi] = o0; a1[qi] = o1; a2[qi] = o2; a3[qi] = o3;
        }
        __syncthreads();
    }

    const size_t blk_base = (size_t)b * kInkDsparkBlock;
    for (int j = warp; j < block_rows; j += 4) {
        const size_t base = ((blk_base + j) * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
        s_k[j][lane] = *(const float4*)(kd + base);
        s_v[j][lane] = *(const float4*)(vd + base);
    }
    __syncthreads();
#pragma unroll
    for (int qi = 0; qi < kQPerWarp; ++qi) {
        const int idx = warp + qi * 4;
        if (idx >= kNQ) continue;
        const int s = idx / 3;
        const int g = idx % 3;
        const int h = kh * 3 + g;
        const int row = b * kInkDsparkBlock + s;
        const float4 qv = *(const float4*)(&s_q[s][g][lane * 4]);
        float mw = mq[qi], lw = lq[qi];
        float o0 = a0[qi], o1 = a1[qi], o2 = a2[qi], o3 = a3[qi];
#pragma unroll
        for (int j = 0; j < kInkDsparkBlock; ++j) {
            if (j >= block_rows) break;
            const float4 kv4 = s_k[j][lane];
            float dot = qv.x * kv4.x + qv.y * kv4.y + qv.z * kv4.z + qv.w * kv4.w;
            dot = warp_sum(dot) * scale;
            const float mn = fmaxf(mw, dot);
            const float al = __expf(mw - mn);
            const float p  = __expf(dot - mn);
            const float4 vv4 = s_v[j][lane];
            lw = lw * al + p;
            o0 = o0 * al + p * vv4.x; o1 = o1 * al + p * vv4.y;
            o2 = o2 * al + p * vv4.z; o3 = o3 * al + p * vv4.w;
            mw = mn;
        }
        const float inv = 1.0f / fmaxf(lw, 1e-20f);
        const size_t ob = ((size_t)row * kInkHeads + h) * kInkHeadDim + lane * 4;
        *(float4*)(out + ob) = make_float4(o0 * inv, o1 * inv, o2 * inv, o3 * inv);
    }
}

/// Ping-Pong Async PCIe DMA Visit-KV Prefetcher for C64 (hides 100% of mapped-host KV reads behind MoE compute!)
struct InkC64KvPrefetch {
    uint8_t*     d_slab = nullptr;
    size_t       slab_bytes = 0;
    uint8_t*     d_k[2] = {};
    uint8_t*     d_v[2] = {};
    float*       d_ksc[2] = {};
    float*       d_vsc[2] = {};
    cudaStream_t dma_st = nullptr;
    cudaEvent_t  ev_dma[2] = {};
    cudaEvent_t  ev_comp[2] = {};
    int          cap_slots = 0;
    int          cap_pos = 0;
    InkKvDtype   dtype = InkKvDtype::FP8;
    bool         ready = false;

    bool ensure(int slots, InkKvDtype kvd, int gpu_id) {
        if (ready && cap_slots >= slots && dtype == kvd) return true;
        if (kvd == InkKvDtype::FP16 || slots < 16) return false;
        free_all();
        auto bytes_for_pos = [&](int pos_c) -> size_t {
            const size_t k_b  = (size_t)slots * pos_c * kInkKVHeads * kInkHeadDim;
            const size_t v_b  = (kvd == InkKvDtype::K8V4) ? (k_b / 2u) : k_b;
            const size_t sc_b = (size_t)slots * pos_c * kInkKVHeads * sizeof(float);
            const size_t one  = ((k_b + 255ull) & ~255ull) + ((v_b + 255ull) & ~255ull)
                              + 2u * ((sc_b + 255ull) & ~255ull);
            return 2u * one;
        };
        size_t vf = 0, vt = 0;
        if (ink_cuda_mem_info(&vf, &vt, gpu_id) != cudaSuccess) return false;
        int chosen = 0;
        // Prefer cap_pos=256 (66 MiB FP8) unless >= 280 MiB free so VRAM ShortConv (117 MiB) + DSpark VRAM KV (99 MiB) all fit!
        if (vf > bytes_for_pos(512) + (160ull << 20))      chosen = 512;
        else if (vf > bytes_for_pos(384) + (120ull << 20)) chosen = 384;
        else if (vf > bytes_for_pos(256) + (28ull << 20))  chosen = 256;
        else if (vf > bytes_for_pos(192) + (24ull << 20))  chosen = 192;
        else if (vf > bytes_for_pos(160) + (20ull << 20))  chosen = 160;
        else return false;

        const size_t tot = bytes_for_pos(chosen);
        if (cudaMalloc(&d_slab, tot) != cudaSuccess) { cudaGetLastError(); d_slab = nullptr; slab_bytes = 0; return false; }
        slab_bytes = tot;
        const size_t k_b  = (size_t)slots * chosen * kInkKVHeads * kInkHeadDim;
        const size_t v_b  = (kvd == InkKvDtype::K8V4) ? (k_b / 2u) : k_b;
        const size_t sc_b = (size_t)slots * chosen * kInkKVHeads * sizeof(float);
        size_t off = 0;
        auto bump = [&](size_t b) -> uint8_t* {
            uint8_t* p = d_slab + off;
            off += (b + 255ull) & ~255ull;
            return p;
        };
        for (int i = 0; i < 2; ++i) {
            d_k[i]   = bump(k_b);
            d_v[i]   = bump(v_b);
            d_ksc[i] = reinterpret_cast<float*>(bump(sc_b));
            d_vsc[i] = reinterpret_cast<float*>(bump(sc_b));
            INK_CK(cudaEventCreateWithFlags(&ev_dma[i], cudaEventDisableTiming));
            INK_CK(cudaEventCreateWithFlags(&ev_comp[i], cudaEventDisableTiming));
        }
        INK_CK(cudaStreamCreateWithFlags(&dma_st, cudaStreamNonBlocking));
        cap_slots = slots;
        cap_pos   = chosen;
        dtype     = kvd;
        ready     = true;
        std::fprintf(stderr, "[Ink5060Ti] C64 Ping-Pong Async DMA KV Prefetch active (slots=%d, cap_pos=%d, %.1f MiB VRAM)\n",
                     cap_slots, cap_pos, (double)tot / 1048576.0);
        return true;
    }

    bool prefetch_visit(
        int buf, const InkKvVisitDesc& orig,
        const void* raw_h_k, const void* raw_h_v, const void* raw_h_ksc, const void* raw_h_vsc,
        int n_pos, bool wait_comp) {
        if (!ready) return false;
        const bool use_true_h2d = (raw_h_k && raw_h_v && raw_h_ksc && raw_h_vsc);
        const void* src_k   = use_true_h2d ? raw_h_k   : (orig.is_swa ? (const void*)orig.k_f8 : (const void*)orig.h_k_f8);
        const void* src_v   = use_true_h2d ? raw_h_v   : (orig.is_swa ? (const void*)orig.v_f8 : (const void*)orig.h_v_f8);
        const void* src_ksc = use_true_h2d ? raw_h_ksc : (orig.is_swa ? (const void*)orig.k_sc : (const void*)orig.h_k_sc);
        const void* src_vsc = use_true_h2d ? raw_h_vsc : (orig.is_swa ? (const void*)orig.v_sc : (const void*)orig.h_v_sc);
        const size_t src_cap = (size_t)(orig.is_swa ? orig.dev_cap : orig.host_cap);
        if (!src_k || !src_v || !src_ksc || !src_vsc || src_cap == 0) return false;
        const int len = std::max(1, std::min<int>((int)src_cap, std::min(cap_pos, n_pos)));
        if (wait_comp) INK_CK(cudaStreamWaitEvent(dma_st, ev_comp[buf], 0));
        const size_t k_row_b  = (size_t)kInkKVHeads * kInkHeadDim;
        const size_t v_row_b  = (dtype == InkKvDtype::K8V4) ? (k_row_b / 2u) : k_row_b;
        const size_t sc_row_b = (size_t)kInkKVHeads * sizeof(float);
        const cudaMemcpyKind kind = use_true_h2d ? cudaMemcpyHostToDevice : cudaMemcpyDefault;
        INK_CK(cudaMemcpy2DAsync(d_k[buf],   (size_t)cap_pos * k_row_b,  src_k,   src_cap * k_row_b,  (size_t)len * k_row_b,  cap_slots, kind, dma_st));
        INK_CK(cudaMemcpy2DAsync(d_v[buf],   (size_t)cap_pos * v_row_b,  src_v,   src_cap * v_row_b,  (size_t)len * v_row_b,  cap_slots, kind, dma_st));
        INK_CK(cudaMemcpy2DAsync(d_ksc[buf], (size_t)cap_pos * sc_row_b, src_ksc, src_cap * sc_row_b, (size_t)len * sc_row_b, cap_slots, kind, dma_st));
        INK_CK(cudaMemcpy2DAsync(d_vsc[buf], (size_t)cap_pos * sc_row_b, src_vsc, src_cap * sc_row_b, (size_t)len * sc_row_b, cap_slots, kind, dma_st));
        INK_CK(cudaEventRecord(ev_dma[buf], dma_st));
        return true;
    }

    InkKvVisitDesc make_desc(int buf, const InkKvVisitDesc& orig) const {
        InkKvVisitDesc d{};
        d.k_f8     = d_k[buf];
        d.v_f8     = d_v[buf];
        d.k_sc     = d_ksc[buf];
        d.v_sc     = d_vsc[buf];
        d.cap_pos  = cap_pos;
        d.dev_cap  = cap_pos;
        d.host_cap = 0;
        d.is_swa   = orig.is_swa;
        d.kv_fmt   = orig.kv_fmt;
        return d;
    }

    void free_all() {
        if (dma_st) { cudaStreamDestroy(dma_st); dma_st = nullptr; }
        for (int i = 0; i < 2; ++i) {
            if (ev_dma[i])  { cudaEventDestroy(ev_dma[i]);  ev_dma[i]  = nullptr; }
            if (ev_comp[i]) { cudaEventDestroy(ev_comp[i]); ev_comp[i] = nullptr; }
            d_k[i] = d_v[i] = nullptr; d_ksc[i] = d_vsc[i] = nullptr;
        }
        if (d_slab) { cudaFree(d_slab); d_slab = nullptr; }
        slab_bytes = 0;
        cap_slots = 0; cap_pos = 0; ready = false;
    }
};

/// Batched Markov RNN prep across B slots for draft step s in 0..6!
__global__ void __launch_bounds__(256) k_dspark_markov_prep_slots(
    const int32_t* __restrict__ prev_toks, // [B]
    const float* __restrict__ states,      // [B, 256]
    const float* __restrict__ d_cur_all,   // [B * 8, 2304]
    int step_s,                            // 0..6 (uses hidden at b*8 + step_s + 1)
    const float* __restrict__ f_rnn_slots, // [max_slots, frnn_cap, 2304]
    const int32_t* __restrict__ slot_ids,  // [B]
    const int32_t* __restrict__ apos_arr,  // [B]
    int frnn_cap,
    const uint8_t* __restrict__ mw1_raw, int mw1_fmt,
    float* __restrict__ joint_out,         // [B, 5120]
    int B) {
    constexpr int R = kInkMarkovRank;
    constexpr int J = 2 * R + 2 * kInkHidden;
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int32_t pt = prev_toks[b];
    const int sl     = slot_ids[b];
    const int apos   = apos_arr[b];
    const int fidx   = (apos > 0 ? (apos - 1) : 0) % frnn_cap;
    const float* ctx = f_rnn_slots + ((size_t)sl * frnn_cap + fidx) * kInkHidden;
    const float* hs  = d_cur_all + ((size_t)b * kInkDsparkBlock + (step_s + 1)) * kInkHidden;
    float* jo        = joint_out + (size_t)b * J;

    jo[tid] = states[(size_t)b * R + tid];
    float mv = 0.0f;
    if (mw1_fmt == FMT_BF16) mv = bf16_to_f32(reinterpret_cast<const uint16_t*>(mw1_raw)[(size_t)pt * R + tid]);
    else if (mw1_fmt == FMT_F32) mv = reinterpret_cast<const float*>(mw1_raw)[(size_t)pt * R + tid];
    else {
        const float sc = reinterpret_cast<const float*>(mw1_raw)[pt];
        mv = (float)reinterpret_cast<const int8_t*>(mw1_raw + (size_t)kInkVocabPad * 4)[(size_t)pt * R + tid] * sc;
    }
    jo[R + tid] = mv;
    for (int d = tid; d < kInkHidden; d += 256) {
        jo[2 * R + d]              = hs[d];
        jo[2 * R + kInkHidden + d] = ctx[d];
    }
}

/// Batched GRU update in-place across B slots!
__global__ void __launch_bounds__(256) k_dspark_gru_upd_slots(
    const float* __restrict__ proj,  // [B, 768]
    const float* __restrict__ rp_b,  // [768]
    float* __restrict__ states,      // [B, 256] in/out
    float* __restrict__ lat_out,     // [B, 256]
    int B) {
    constexpr int R = kInkMarkovRank;
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const float* pr = proj + (size_t)b * (3 * R);
    float* st_b     = states + (size_t)b * R;
    const float p0 = pr[tid]         + rp_b[tid];
    const float p1 = pr[R + tid]     + rp_b[R + tid];
    const float p2 = pr[2 * R + tid] + rp_b[2 * R + tid];
    const float g  = 1.0f / (1.0f + __expf(-p0));
    const float c  = tanhf(p1);
    st_b[tid]      = c + g * (st_b[tid] - c);
    lat_out[(size_t)b * R + tid] = tanhf(p2);
}

/// Batched add hidden_out bias + per-slot hs!
__global__ void __launch_bounds__(256) k_dspark_add_bias_h_slots(
    float* __restrict__ corr,              // [B, 2304]
    const float* __restrict__ ho_b,        // [2304]
    const float* __restrict__ d_cur_all,   // [B * 8, 2304]
    int step_s,
    bool add_hs,
    int B) {
    const int b = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (b >= B || d >= kInkHidden) return;
    const float* hs = d_cur_all + ((size_t)b * kInkDsparkBlock + (step_s + 1)) * kInkHidden;
    corr[(size_t)b * kInkHidden + d] += ho_b[d] + (add_hs ? hs[d] : 0.0f);
}

/// Batched dp4a candidate scorer where EACH slot b in 0..B-1 has its OWN K_cand candidate list `cand_ids[b, K_cand]`!
/// Grid = dim3((K_cand + 7) / 8, B), Block = 256.
__global__ void __launch_bounds__(256) k_dspark_score_cand_dp4a_slots(
    const int8_t* __restrict__ q8,         // [V, 2304]
    const float* __restrict__ sc,          // [V]
    const float* __restrict__ corr,        // [B, 2304]
    const int32_t* __restrict__ cand_ids,  // [B, n_slots, K_cand]
    int step_s,
    int n_slots,
    int K_cand,
    int B,
    float* __restrict__ cand_scores) {     // [B, K_cand]
    const int b = blockIdx.y;
    if (b >= B) return;
    __shared__ int8_t s_q[kInkHidden];
    __shared__ float s_sc;
    __shared__ float sh_max[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* cb = corr + (size_t)b * kInkHidden;

    float am = 0.0f;
    for (int d = tid; d < kInkHidden; d += 256) am = fmaxf(am, fabsf(cb[d]));
    am = warp_max(am);
    if (lane == 0) sh_max[warp] = am;
    __syncthreads();
    if (tid == 0) {
        float g = sh_max[0];
        for (int i = 1; i < 8; ++i) g = fmaxf(g, sh_max[i]);
        s_sc = (g > 0.0f) ? (g * (1.0f / 127.0f)) : 1.0f;
    }
    __syncthreads();
    const float inv = (s_sc > 0.0f) ? (1.0f / s_sc) : 0.0f;
    for (int d = tid; d < kInkHidden; d += 256) {
        s_q[d] = (int8_t)max(-127, min(127, __float2int_rn(cb[d] * inv)));
    }
    __syncthreads();

    const int k = blockIdx.x * 8 + warp;
    if (k >= K_cand) return;
    const int32_t row = cand_ids[((size_t)b * n_slots + step_s) * K_cand + k];
    const uint4* w16 = reinterpret_cast<const uint4*>(q8 + (size_t)row * kInkHidden);
    const uint4* x16 = reinterpret_cast<const uint4*>(s_q);
    int32_t acc = 0;
    for (int i = lane; i < (kInkHidden / 16); i += 32) {
        const uint4 w = w16[i];
        const uint4 x = x16[i];
        acc = dp4a_i8((int)w.x, (int)x.x, acc);
        acc = dp4a_i8((int)w.y, (int)x.y, acc);
        acc = dp4a_i8((int)w.z, (int)x.z, acc);
        acc = dp4a_i8((int)w.w, (int)x.w, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        const float logit = (float)acc * sc[row] * s_sc;
        cand_scores[(size_t)b * K_cand + k] = kInkSoftcap * tanhf(logit * (1.0f / kInkSoftcap));
    }
}

/// Batched Top-1 argmax over K_cand scores for B slots -> writes draft token `out_draft[b, step_s]` and `prev_toks[b]`!
/// Grid = B, Block = 256.
__global__ void __launch_bounds__(256) k_dspark_top1_reduce_slots(
    const float* __restrict__ cand_scores, // [B, K_cand]
    const int32_t* __restrict__ cand_ids,  // [B, n_slots, K_cand]
    int step_s,
    int n_slots,
    int K_cand,
    int B,
    int32_t* __restrict__ prev_toks,       // [B] out
    int32_t* __restrict__ out_drafts) {    // [B, 7] out
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const float* sc = cand_scores + (size_t)b * K_cand;
    const int32_t* ids = cand_ids + ((size_t)b * n_slots + step_s) * K_cand;

    float bv = -3e38f;
    int32_t bi = 0;
    for (int k = tid; k < K_cand; k += 256) {
        const float v = sc[k];
        const int32_t id = ids[k];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float best = sm_v[0];
        int32_t best_i = sm_i[0];
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > best || (sm_v[w] == best && sm_i[w] < best_i)) { best = sm_v[w]; best_i = sm_i[w]; }
        }
        prev_toks[b] = best_i;
        out_drafts[(size_t)b * 7 + step_s] = best_i;
    }
}

/// Compact selected accepted tap rows from [B*K, 2304] into [n_tot, 2304] for multi-slot DSpark ingest!
__global__ void __launch_bounds__(256) k_ink_compact_taps_rows(
    const float* __restrict__ src,         // [B * K, 2304]
    float* __restrict__ dst,               // [n_tot, 2304]
    const int32_t* __restrict__ src_rows,  // [n_tot]
    int n_tot) {
    const int i = blockIdx.x;
    if (i >= n_tot) return;
    const int r = src_rows[i];
    const float4* s4 = reinterpret_cast<const float4*>(src + (size_t)r * kInkHidden);
    float4* d4 = reinterpret_cast<float4*>(dst + (size_t)i * kInkHidden);
    for (int d = threadIdx.x; d < (kInkHidden / 4); d += 256) d4[d] = s4[d];
}

/// Quantize B * n_slots DSpark draft hidden states from ms_cur[B, 8, 2304] (slots 1..n_slots) to int8 [B*n_slots, 2304] + scale [B*n_slots]!
/// Grid = B * n_slots, Block = 256.
__global__ void __launch_bounds__(256) k_dspark_quant_h_q8_slots(
    const float* __restrict__ ms_cur,  // [B * 8, 2304]
    int8_t* __restrict__ h_q8,         // [R_pad, 2304]
    float* __restrict__ h_sc,          // [R_pad]
    int B, int n_slots) {
    const int r = blockIdx.x;  // 0 .. B*n_slots-1
    if (r >= B * n_slots) return;
    const int b = r / n_slots;
    const int s = r % n_slots;
    const float* src = ms_cur + ((size_t)b * kInkDsparkBlock + (s + 1)) * kInkHidden;
    int8_t* dst      = h_q8 + (size_t)r * kInkHidden;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    __shared__ float sh_max[8];
    __shared__ float s_sc;
    float am = 0.0f;
    for (int d = tid; d < kInkHidden; d += 256) am = fmaxf(am, fabsf(src[d]));
    am = warp_max(am);
    if (lane == 0) sh_max[warp] = am;
    __syncthreads();
    if (tid == 0) {
        float g = sh_max[0];
        for (int i = 1; i < 8; ++i) g = fmaxf(g, sh_max[i]);
        s_sc = (g > 0.0f) ? (g * (1.0f / 127.0f)) : 1.0f;
        h_sc[r] = s_sc;
    }
    __syncthreads();
    const float inv = (s_sc > 0.0f) ? (1.0f / s_sc) : 0.0f;
    for (int d = tid; d < kInkHidden; d += 256) {
        dst[d] = (int8_t)max(-127, min(127, __float2int_rn(src[d] * inv)));
    }
}

/// Extract Top-16 candidates per `n_ch` striped sub-chunks of a vocab tile [v0, v0+vt) from cuBLAS INT8 TC GEMM output!
/// Writes directly into tmp_ids/tmp_vals [R, 2048] matching k_dspark_top_cand_s2's exact 128x16 layout!
/// Grid = dim3(n_ch, R), Block = 256 (n_tiles * n_ch == 128, e.g. 8 tiles x 16 sub-chunks = 128!).
__global__ void __launch_bounds__(256) k_dspark_tile_top16_i32(
    const int32_t* __restrict__ tile_i32,  // [R_pad, vt] (row r, col j in [0..vt))
    const float* __restrict__ unemb_sc,    // [V]
    const float* __restrict__ h_sc,        // [R_pad]
    int v0, int vt, int tile_idx, int n_ch, int V,
    int32_t* __restrict__ tmp_ids,         // [R, 2048]
    float* __restrict__ tmp_vals) {        // [R, 2048]
    const int r  = blockIdx.y;
    const int ch = blockIdx.x;  // 0..n_ch-1
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t* row = tile_i32 + (size_t)r * vt;
    const float hsc = h_sc[r];

    float b0 = -3e38f, b1 = -3e38f;
    int32_t i0 = 0, i1 = 0;
    for (int base = ch * 256; base < vt; base += n_ch * 256) {
        const int j = base + tid;
        if (j < vt && (v0 + j) < V) {
            const int32_t vid = v0 + j;
            const float v = (float)row[j] * unemb_sc[vid] * hsc;
            if (v > b0) { b1 = b0; i1 = i0; b0 = v; i0 = vid; }
            else if (v > b1) { b1 = v; i1 = vid; }
        }
    }
    float wv0 = b0; int32_t wi0 = i0;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, wv0, o);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi0, o);
        if (ov > wv0 || (ov == wv0 && oi < wi0)) { wv0 = ov; wi0 = oi; }
    }
    float cand2 = (i0 == wi0) ? b1 : b0;
    int32_t cid2 = (i0 == wi0) ? i1 : i0;
    float wv1 = cand2; int32_t wi1 = cid2;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, wv1, o);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi1, o);
        if (ov > wv1 || (ov == wv1 && oi < wi1)) { wv1 = ov; wi1 = oi; }
    }
    if (lane == 0) {
        const size_t ob = (size_t)r * 2048 + (size_t)(tile_idx * n_ch + ch) * 16 + warp * 2;
        tmp_ids[ob + 0]  = wi0; tmp_vals[ob + 0] = wv0;
        tmp_ids[ob + 1]  = wi1; tmp_vals[ob + 1] = wv1;
    }
}

// ============================================================================
// 6. 100%-VRAM 16 GB Compact Loader Kernels (BF16->Q8_ROW, MX8->SF4, Q8_ROW INT8 TC Argmax)
// ============================================================================

/// Convert BF16 [N_src, K] -> FMT_Q8ROW ([N_pad] float scales followed by [N_pad, K] int8), zero-padding rows >= N_src!
/// Grid = N_pad, Block = 256.
__global__ void __launch_bounds__(256) k_ink_bf16_to_q8row(
    const uint16_t* __restrict__ src,  // [N_src, K] BF16
    float* __restrict__ dst_sc,        // [N_pad]
    int8_t* __restrict__ dst_q,        // [N_pad, K]
    int N_src, int N_pad, int K) {
    const int r = blockIdx.x;
    if (r >= N_pad) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int8_t* qr = dst_q + (size_t)r * K;
    if (r >= N_src) {
        if (tid == 0) dst_sc[r] = 0.0f;
        for (int c = tid; c < K; c += 256) qr[c] = 0;
        return;
    }
    const uint16_t* wr = src + (size_t)r * K;
    __shared__ float sh_max[8];
    __shared__ float s_sc;
    float am = 0.0f;
    for (int c = tid; c < K; c += 256) {
        am = fmaxf(am, fabsf(bf16_to_f32(wr[c])));
    }
    am = warp_max(am);
    if (lane == 0) sh_max[warp] = am;
    __syncthreads();
    if (tid == 0) {
        float g = sh_max[0];
        for (int i = 1; i < 8; ++i) g = fmaxf(g, sh_max[i]);
        s_sc = (g > 0.0f) ? (g * (1.0f / 127.0f)) : 0.0f;
        dst_sc[r] = s_sc;
    }
    __syncthreads();
    const float inv = (s_sc > 0.0f) ? (1.0f / s_sc) : 0.0f;
    for (int c = tid; c < K; c += 256) {
        const float v = bf16_to_f32(wr[c]);
        qr[c] = (int8_t)max(-127, min(127, __float2int_rn(v * inv)));
    }
}

__device__ __forceinline__ uint8_t ink_pack_e2m1x2_portable(float v_lo, float v_hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    const __nv_fp4x2_e2m1 q2(make_float2(v_lo, v_hi));
    return q2.__x;
#else
    auto q1 = [](float x) -> uint8_t {
        uint8_t s = (x < 0.0f) ? 8u : 0u;
        float a = fabsf(x);
        uint8_t m = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u : (a < 1.75f) ? 3u
                  : (a < 2.5f)  ? 4u : (a < 3.5f)  ? 5u : (a < 5.0f)  ? 6u : 7u;
        return s | m;
    };
    return q1(v_lo) | (uint8_t)(q1(v_hi) << 4);
#endif
}

}  // namespace strata::ink
