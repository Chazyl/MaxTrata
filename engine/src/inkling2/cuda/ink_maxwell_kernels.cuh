// engine/src/inkling2/cuda/ink_maxwell_kernels.cuh - Generic Q8_ROW/SF4 kernels shared by the Maxwell and upstream builds
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// These definitions used to live in ink_rtx5060ti_opt.cuh, which the Maxwell
// build excludes.  Moving them here gives both builds exactly one definition.
#pragma once

#include "ink_cuda.cuh"

namespace strata::ink {

/// Q8_ROW Loop Controller Down Projection (small M <= 16, 4x less GDDR7 bandwidth than F32!)
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_ctrl_down_q8_smallM(
    const float* __restrict__ cat,    // [M, D2]
    const uint8_t* __restrict__ w_q8, // FMT_Q8ROW [64, D2]
    float* __restrict__ gate,         // [M, 64]
    int M, int D2) {
    const int r = blockIdx.x;
    if (r >= kInkGateRank) return;
    const int tid = threadIdx.x;
    const int D2_4 = D2 >> 2;
    const float wsc = reinterpret_cast<const float*>(w_q8)[r];
    const int32_t* wr = reinterpret_cast<const int32_t*>(w_q8 + (size_t)kInkGateRank * 4u + (size_t)r * D2);
    float acc[MAX_M] = {};
    for (int i = tid; i < D2_4; i += 256) {
        const int32_t pk = wr[i];
        const float w0 = (float)(int8_t)(pk & 0xFF);
        const float w1 = (float)(int8_t)((pk >> 8) & 0xFF);
        const float w2 = (float)(int8_t)((pk >> 16) & 0xFF);
        const float w3 = (float)(int8_t)((pk >> 24) & 0xFF);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4 x = reinterpret_cast<const float4*>(cat + (size_t)m * D2)[i];
                acc[m] = fmaf(w0, x.x, acc[m]);
                acc[m] = fmaf(w1, x.y, acc[m]);
                acc[m] = fmaf(w2, x.z, acc[m]);
                acc[m] = fmaf(w3, x.w, acc[m]);
            }
        }
    }
    __shared__ float sh[32];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float s = block_sum(acc[m], sh);
            if (tid == 0) gate[(size_t)m * kInkGateRank + r] = s * wsc;
        }
    }
}

/// Q8_ROW Loop Controller Apply (gain + forget, small M <= 16, 4x less GDDR7 bandwidth than F32!)
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_ctrl_apply_q8_smallM(
    const float* __restrict__ cur,
    const float* __restrict__ msg,
    const float* __restrict__ gate,    // [M, 64]
    const uint8_t* __restrict__ wg_q8, // FMT_Q8ROW [D, 64]
    const uint8_t* __restrict__ wf_q8, // FMT_Q8ROW [D, 64]
    float* __restrict__ out,
    int M, int D) {
    __shared__ float s_gate[MAX_M][kInkGateRank];
    const int tid = threadIdx.x;
    for (int i = tid; i < M * kInkGateRank; i += 256) s_gate[i >> 6][i & 63] = gate[i];
    __syncthreads();

    const int sub = tid >> 4;  // 0..15
    const int lg  = tid & 15;  // 0..15 -> 4 elems each (64 total)
    const int d   = blockIdx.x * 16 + sub;
    if (d >= D) return;

    const float scg = reinterpret_cast<const float*>(wg_q8)[d];
    const float scf = reinterpret_cast<const float*>(wf_q8)[d];
    const int32_t pkg = reinterpret_cast<const int32_t*>(wg_q8 + (size_t)D * 4u + (size_t)d * kInkGateRank)[lg];
    const int32_t pkf = reinterpret_cast<const int32_t*>(wf_q8 + (size_t)D * 4u + (size_t)d * kInkGateRank)[lg];
    const float g0 = (float)(int8_t)(pkg & 0xFF),        g1 = (float)(int8_t)((pkg >> 8) & 0xFF),
                g2 = (float)(int8_t)((pkg >> 16) & 0xFF), g3 = (float)(int8_t)((pkg >> 24) & 0xFF);
    const float f0 = (float)(int8_t)(pkf & 0xFF),        f1 = (float)(int8_t)((pkf >> 8) & 0xFF),
                f2 = (float)(int8_t)((pkf >> 16) & 0xFF), f3 = (float)(int8_t)((pkf >> 24) & 0xFF);

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float4 gv = reinterpret_cast<const float4*>(s_gate[m])[lg];
            float ag = g0 * gv.x + g1 * gv.y + g2 * gv.z + g3 * gv.w;
            float af = f0 * gv.x + f1 * gv.y + f2 * gv.z + f3 * gv.w;
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) {
                ag += __shfl_xor_sync(0xFFFFFFFFu, ag, o);
                af += __shfl_xor_sync(0xFFFFFFFFu, af, o);
            }
            if (lg == 0) {
                const size_t idx = (size_t)m * D + d;
                out[idx] = (1.0f - tanhf(af * scf)) * cur[idx] + tanhf(ag * scg) * msg[idx];
            }
        }
    }
}

/// 3x Fused Q8_ROW Loop Controller Down Projection (attn, k, v in 1 launch!)
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_ctrl_3x_down_q8_smallM(
    const float* __restrict__ cat3,  // [3, M, D2]
    const uint8_t* __restrict__ wd0, const uint8_t* __restrict__ wd1, const uint8_t* __restrict__ wd2,
    float* __restrict__ gate3,       // [3, M, 64]
    int M, int D2) {
    const int r = blockIdx.x;
    const int c = blockIdx.y;
    if (r >= kInkGateRank || c >= 3) return;
    const int tid = threadIdx.x;
    const int D2_4 = D2 >> 2;
    const uint8_t* wd = (c == 0) ? wd0 : (c == 1 ? wd1 : wd2);
    const float* cat  = cat3 + (size_t)c * M * D2;
    float* gate       = gate3 + (size_t)c * M * kInkGateRank;
    const float wsc   = reinterpret_cast<const float*>(wd)[r];
    const int32_t* wr = reinterpret_cast<const int32_t*>(wd + (size_t)kInkGateRank * 4u + (size_t)r * D2);
    float acc[MAX_M] = {};
    for (int i = tid; i < D2_4; i += 256) {
        const int32_t pk = wr[i];
        const float w0 = (float)(int8_t)(pk & 0xFF);
        const float w1 = (float)(int8_t)((pk >> 8) & 0xFF);
        const float w2 = (float)(int8_t)((pk >> 16) & 0xFF);
        const float w3 = (float)(int8_t)((pk >> 24) & 0xFF);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4 x = reinterpret_cast<const float4*>(cat + (size_t)m * D2)[i];
                acc[m] = fmaf(w0, x.x, acc[m]);
                acc[m] = fmaf(w1, x.y, acc[m]);
                acc[m] = fmaf(w2, x.z, acc[m]);
                acc[m] = fmaf(w3, x.w, acc[m]);
            }
        }
    }
    __shared__ float sh[32];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float s = block_sum(acc[m], sh);
            if (tid == 0) gate[(size_t)m * kInkGateRank + r] = s * wsc;
        }
    }
}

/// 3x Fused Q8_ROW Loop Controller Apply (attn, k, v in 1 launch!)
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_ctrl_3x_apply_q8_smallM(
    const float* __restrict__ cur0, const float* __restrict__ cur1, const float* __restrict__ cur2,
    const float* __restrict__ msgs,   // [3, M, D]
    const float* __restrict__ gate3,  // [3, M, 64]
    const uint8_t* __restrict__ wg0, const uint8_t* __restrict__ wg1, const uint8_t* __restrict__ wg2,
    const uint8_t* __restrict__ wf0, const uint8_t* __restrict__ wf1, const uint8_t* __restrict__ wf2,
    float* __restrict__ out0, float* __restrict__ out1, float* __restrict__ out2,
    int M, int D) {
    const int c = blockIdx.y;
    if (c >= 3) return;
    __shared__ float s_gate[MAX_M][kInkGateRank];
    const int tid = threadIdx.x;
    const float* gate = gate3 + (size_t)c * M * kInkGateRank;
    for (int i = tid; i < M * kInkGateRank; i += 256) s_gate[i >> 6][i & 63] = gate[i];
    __syncthreads();

    const int sub = tid >> 4;
    const int lg  = tid & 15;
    const int d   = blockIdx.x * 16 + sub;
    if (d >= D) return;

    const float* cur   = (c == 0) ? cur0 : (c == 1 ? cur1 : cur2);
    const float* msg   = msgs + (size_t)c * M * D;
    const uint8_t* wg  = (c == 0) ? wg0 : (c == 1 ? wg1 : wg2);
    const uint8_t* wf  = (c == 0) ? wf0 : (c == 1 ? wf1 : wf2);
    float* out         = (c == 0) ? out0 : (c == 1 ? out1 : out2);

    const float scg = reinterpret_cast<const float*>(wg)[d];
    const float scf = reinterpret_cast<const float*>(wf)[d];
    const int32_t pkg = reinterpret_cast<const int32_t*>(wg + (size_t)D * 4u + (size_t)d * kInkGateRank)[lg];
    const int32_t pkf = reinterpret_cast<const int32_t*>(wf + (size_t)D * 4u + (size_t)d * kInkGateRank)[lg];
    const float g0 = (float)(int8_t)(pkg & 0xFF),        g1 = (float)(int8_t)((pkg >> 8) & 0xFF),
                g2 = (float)(int8_t)((pkg >> 16) & 0xFF), g3 = (float)(int8_t)((pkg >> 24) & 0xFF);
    const float f0 = (float)(int8_t)(pkf & 0xFF),        f1 = (float)(int8_t)((pkf >> 8) & 0xFF),
                f2 = (float)(int8_t)((pkf >> 16) & 0xFF), f3 = (float)(int8_t)((pkf >> 24) & 0xFF);

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            const float4 gv = reinterpret_cast<const float4*>(s_gate[m])[lg];
            float ag = g0 * gv.x + g1 * gv.y + g2 * gv.z + g3 * gv.w;
            float af = f0 * gv.x + f1 * gv.y + f2 * gv.z + f3 * gv.w;
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) {
                ag += __shfl_xor_sync(0xFFFFFFFFu, ag, o);
                af += __shfl_xor_sync(0xFFFFFFFFu, af, o);
            }
            if (lg == 0) {
                const size_t idx = (size_t)m * D + d;
                out[idx] = (1.0f - tanhf(af * scf)) * cur[idx] + tanhf(ag * scg) * msg[idx];
            }
        }
    }
}

/// Ultra-fast 1-pass Q8_ROW unembed exact argmax for small M <= 8 (~1.0 ms @ 448 GB/s GDDR7 peak, ZERO 32x cuBLAS overhead!).
/// Grid = 256 CTAs (each scans V/256 vocab rows), Block = 256 (8 warps). Writes [M, 256] partial maxes -> P2 final reduce!
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_q8row_argmax_smallm_p1(
    const int8_t* __restrict__ w_q,    // [V_pad, 2304]
    const float*  __restrict__ w_sc,   // [V_pad]
    const int8_t* __restrict__ x_q,    // [M, 2304]
    int M, int V,
    float*   __restrict__ out_val,     // [M, gridDim.x]
    int32_t* __restrict__ out_id) {    // [M, gridDim.x]
    __shared__ alignas(16) int8_t s_x[MAX_M][kInkHidden];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int m = 0; m < M; ++m) {
        const int4* sx = reinterpret_cast<const int4*>(x_q + (size_t)m * kInkHidden);
        int4* dx = reinterpret_cast<int4*>(s_x[m]);
        for (int i = tid; i < (kInkHidden / 16); i += 256) dx[i] = sx[i];
    }
    __syncthreads();

    float   bv[MAX_M];
    int32_t bi[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) { bv[m] = -3e38f; bi[m] = 0; }

    const int row_stride = gridDim.x * 8;
    const int row0 = blockIdx.x * 8 + warp;
    constexpr int K16 = kInkHidden / 16;  // 144
    for (int row = row0; row < V; row += row_stride) {
        const int4* w4 = reinterpret_cast<const int4*>(w_q + (size_t)row * kInkHidden);
        int32_t acc[MAX_M] = {};
        for (int i = lane; i < K16; i += 32) {
            const int4 wv = w4[i];
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const int4 xv = reinterpret_cast<const int4*>(s_x[m])[i];
                    acc[m] = dp4a_i8(wv.x, xv.x, acc[m]);
                    acc[m] = dp4a_i8(wv.y, xv.y, acc[m]);
                    acc[m] = dp4a_i8(wv.z, xv.z, acc[m]);
                    acc[m] = dp4a_i8(wv.w, xv.w, acc[m]);
                }
            }
        }
        const float ws = w_sc[row];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                int32_t a = acc[m];
#pragma unroll
                for (int o = 16; o >= 1; o >>= 1) a += __shfl_xor_sync(0xFFFFFFFFu, a, o);
                if (lane == 0) {
                    const float v = (float)a * ws;
                    if (v > bv[m] || (v == bv[m] && row < bi[m])) { bv[m] = v; bi[m] = row; }
                }
            }
        }
    }
    __shared__ float   sm_v[MAX_M][8];
    __shared__ int32_t sm_i[MAX_M][8];
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) { sm_v[m][warp] = bv[m]; sm_i[m][warp] = bi[m]; }
    }
    __syncthreads();
    if (tid < M) {
        float best = sm_v[tid][0];
        int32_t best_i = sm_i[tid][0];
        for (int w = 1; w < 8; ++w) {
            if (sm_v[tid][w] > best || (sm_v[tid][w] == best && sm_i[tid][w] < best_i)) {
                best = sm_v[tid][w]; best_i = sm_i[tid][w];
            }
        }
        out_val[(size_t)tid * gridDim.x + blockIdx.x] = best;
        out_id [(size_t)tid * gridDim.x + blockIdx.x] = best_i;
    }
}

/// Pass 2 final argmax over n_blk <= 256 blocks -> d_argmax[M]! Grid = M, Block = 256.
__global__ void __launch_bounds__(256) k_ink_q8row_argmax_smallm_p2(
    const float*   __restrict__ blk_val,  // [M, n_blk]
    const int32_t* __restrict__ blk_id,   // [M, n_blk]
    int n_blk,
    int32_t* __restrict__ d_argmax) {     // [M]
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float bv = (tid < n_blk) ? blk_val[(size_t)m * n_blk + tid] : -3e38f;
    int32_t bi = (tid < n_blk) ? blk_id[(size_t)m * n_blk + tid] : 0;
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
        float best = sm_v[0]; int32_t best_i = sm_i[0];
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > best || (sm_v[w] == best && sm_i[w] < best_i)) { best = sm_v[w]; best_i = sm_i[w]; }
        }
        d_argmax[m] = best_i;
    }
}

/// Fused Small-M (M <= 16) Multi-Projection NVFP4 (FMT_SF4) GEMV with FP32 activations (2x less GDDR7 BW than Q8_ROW!).
/// Grid = (cumN[count] + 3) / 4, Block = 128 (4 warps = 4 output rows/CTA; 32 lanes = 128 weights/step, 100% coalesced!).
template <int MAX_M, typename MP>
__global__ void __launch_bounds__(128) k_ink_gemv_multi_sf4(
    MP mp,
    const float* __restrict__ X,  // [M, K] FP32
    int M, int K) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_row = blockIdx.x * 4 + warp;
    if (g_row >= mp.cumN[mp.count]) return;

    int pi = 0;
#pragma unroll
    for (int i = 1; i < 5; ++i) {
        if (i < mp.count && g_row >= mp.cumN[i]) pi = i;
    }
    const int row = g_row - mp.cumN[pi];
    const int Np  = mp.N[pi];
    const uint8_t* w_sf4 = mp.W[pi];
    const float    w_outer = *reinterpret_cast<const float*>(w_sf4);
    const uint8_t* w_p = w_sf4 + 16u + (size_t)row * (K >> 1);
    const uint8_t* w_s = w_sf4 + 16u + (size_t)Np * (K >> 1) + (size_t)row * (K >> 4);

    // Each lane processes 4 consecutive weights (2 packed bytes) per step: 4 lanes = 16-elem sub-block, 32 lanes = 128 weights!
    static constexpr float kE2M1[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    float acc[MAX_M] = {};
    const int sub_lane = lane >> 2;  // 0..7 (which 16-elem sub-block within the 128-elem chunk)
    const int in_sub   = lane & 3;   // 0..3 -> elems 4*in_sub .. 4*in_sub+3
    for (int k0 = 0; k0 < K; k0 += 128) {
        const int b16 = (k0 >> 4) + sub_lane;
        const float sc = e4m3_to_f32(w_s[b16]);
        const int col = k0 + lane * 4;
        const uint16_t pk = *reinterpret_cast<const uint16_t*>(w_p + (col >> 1));
        const float w0 = kE2M1[ pk        & 0xFu] * sc;
        const float w1 = kE2M1[(pk >>  4) & 0xFu] * sc;
        const float w2 = kE2M1[(pk >>  8) & 0xFu] * sc;
        const float w3 = kE2M1[(pk >> 12) & 0xFu] * sc;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4 xv = *reinterpret_cast<const float4*>(X + (size_t)m * K + col);
                acc[m] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[m]))));
            }
        }
        (void)in_sub;
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            if (lane == 0) mp.Y[pi][(size_t)m * Np + row] = v * w_outer;
        }
    }
}

}  // namespace strata::ink
