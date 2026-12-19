// engine/src/inkling2/cuda/ink_attn_shared.cuh - split-K verify attention that reads every cached K/V cell ONCE for a group of verify rows.
//
// STRATA_INK_VERIFY_SHARED_KV=1|2|4|6|8 = rows per CTA, 1 = 4; on by default on Maxwell for verify steps that actually read a host tail (rows=2).  The old k_ink_flash_gqa_splitk launches one CTA per (kv head, split, ROW), so a
// verify step of M rows streams the whole global KV M times.  This kernel launches one CTA per (kv head, split, group of RG rows): each K/V cell is loaded once and
// used by all RG rows of the group (M = 12 -> 2..3 CTAs read it instead of 12).
//
// It is bit-identical to the old kernel by construction.  Per row m the old kernel
//   - cuts the keys [0, qp_m] into n_splits ranges of per_sp_m = ceil((qp_m + 1) / n_splits) keys,
//   - gives virtual warp w (0..3) of split sp the keys s_beg_m + w, + 4, + 8, ... (increasing), starting from the sink (split 0, warp 0) or empty,
//   - takes each key through the same attend3 arithmetic and merges the four warps in the order 0, 1, 2, 3.
// Here a physical warp pw walks the keys u_beg + pw, + 4, ... of the UNION of the group's ranges, and a row only takes the keys inside its own range.  For one row the keys
// of physical warp pw are exactly the keys of its virtual warp vw = (u_beg + pw - s_beg_m) & 3, in the same increasing order, so every accumulator sees the same values
// in the same order with the same rounding; the four accumulators are put back in virtual-warp order for the merge.  The attend arithmetic is the old lambda, expression for
// expression.  Global (non-SWA) visits only; tree rows read their own tree ancestors for kp >= tree_p0 exactly like the old kernel.
#pragma once

#include "ink_attn.cuh"
#include "ink_cuda.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::ink {

template <int RG>
__global__ void __launch_bounds__(128) k_ink_flash_gqa_splitk_shared(
    const float* __restrict__ q,          // [M, 24, 128]
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    const float* __restrict__ sinks,      // [M, 24]
    InkKvVisitDesc kv,
    int slot0,
    const int32_t* __restrict__ q_pos,    // [M]
    const float* __restrict__ tree_k,     // [M, 8, 128] optional
    const float* __restrict__ tree_v,     // [M, 8, 128] optional
    const uint8_t* __restrict__ tree_anc, // [M, 16]
    float* __restrict__ part_m,           // [M, 24, n_splits]
    float* __restrict__ part_l,           // [M, 24, n_splits]
    float* __restrict__ part_o,           // [M, 24, n_splits, 128]
    int M,
    int n_splits) {
    // 1-D grid with the row group FASTEST: the CTAs that read the same keys (one per row group) are launched next to each other, so they run in step and the L2 serves
    // the later ones (the old kernel's row index is the slowest, so its rows run one after the other and every row re-reads the KV from VRAM or over PCIe)
    const int n_groups = (M + RG - 1) / RG;
    const int g  = blockIdx.x % n_groups;
    const int kh = (blockIdx.x / n_groups) % kInkKVHeads;
    const int sp = blockIdx.x / (n_groups * kInkKVHeads);
    if (sp >= n_splits) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale = 0.08838834764831845f;
    const int h0 = 3 * kh;
    const int tp0 = tree_k ? q_pos[0] : 0;

    // ---- per-row ranges (the old kernel's, global visit: k_start = 0) ----
    int sb[RG], se[RG], qpr[RG];
    int u_beg = 0x7fffffff, u_end = 0;
#pragma unroll
    for (int i = 0; i < RG; ++i) {
        const int m = g * RG + i;
        if (m < M) {
            const int qp = q_pos[m];
            const int k_end = qp + 1;
            const int k_len = max(0, k_end);
            const int per_sp = (k_len + n_splits - 1) / n_splits;
            sb[i] = sp * per_sp;
            se[i] = min(k_end, sb[i] + per_sp);
            qpr[i] = qp;
            u_beg = min(u_beg, sb[i]);
            u_end = max(u_end, se[i]);
        } else {
            sb[i] = 0x3fffffff;
            se[i] = 0;
            qpr[i] = 0;
        }
    }
    if (u_beg == 0x7fffffff) return;   // no row of this group (cannot happen: grid.z = ceil(M / RG))

    // q of the group's rows lives in shared memory (RG * 3 float4 per lane would not fit the registers of the larger groups)
    __shared__ float4 sq[RG][3][32];
    int rto[RG];
    if (warp == 0) {
#pragma unroll
        for (int i = 0; i < RG; ++i) {
            const int m = min(g * RG + i, M - 1);
            sq[i][0][lane] = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 0) * kInkHeadDim + lane * 4);
            sq[i][1][lane] = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 1) * kInkHeadDim + lane * 4);
            sq[i][2][lane] = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 2) * kInkHeadDim + lane * 4);
        }
    }
#pragma unroll
    for (int i = 0; i < RG; ++i) rto[i] = (min(g * RG + i, M - 1) * kInkHeads + h0) * (kInkRelExtent + 1);
    __syncthreads();

    float mw[RG][3], lw[RG][3], a[RG][3][4];
#pragma unroll
    for (int i = 0; i < RG; ++i) {
        const int m = min(g * RG + i, M - 1);
        const int vw = (warp + u_beg - sb[i]) & 3;   // the virtual warp of the old kernel this physical warp stands for
        const bool first = (sp == 0 && vw == 0);
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            mw[i][r] = first ? sinks[(size_t)m * kInkHeads + h0 + r] : -1e30f;
            lw[i][r] = first ? 1.0f : 0.0f;
            a[i][r][0] = 0.0f; a[i][r][1] = 0.0f; a[i][r][2] = 0.0f; a[i][r][3] = 0.0f;
        }
    }

    for (int kp = u_beg + warp; kp < u_end; kp += 4) {
        const bool from_tree = (tree_k != nullptr) && (kp >= tp0);
        float4 ck4 = make_float4(0.f, 0.f, 0.f, 0.f), cv4 = ck4;
        if (!from_tree) {
            if (kp < 0 || kp >= kv.cap_pos) continue;   // the old kernel skips the key for every row
            ink_kv_load4(kv, slot0, kp, kh, lane, ck4, cv4);
        }
#pragma unroll
        for (int i = 0; i < RG; ++i) {
            if (kp < sb[i] || kp >= se[i]) continue;
            float4 kv4 = ck4, vv4 = cv4;
            if (from_tree) {
                const int m = g * RG + i;
                const int anc_node = (int)tree_anc[m * kInkMaxTreeDepth + (kp - tp0)];
                const size_t tbase = ((size_t)anc_node * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
                kv4 = *(const float4*)(tree_k + tbase);
                vv4 = *(const float4*)(tree_v + tbase);
            }
            const int dist = min(max(qpr[i] - kp, 0), kInkRelExtent);
            // The arithmetic of the old kernel's attend3, with the fused / unfused choices written out (what its compiled code does: x*x, then three FMAs, a * al is a
            // separate multiply and p * v the FMA) so that the contraction the compiler picks for this kernel cannot differ from the old one.
            float sc[3];
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const float4 q4 = sq[i][r][lane];
                float t = __fmul_rn(q4.x, kv4.x);
                t = __fmaf_rn(q4.y, kv4.y, t);
                t = __fmaf_rn(q4.z, kv4.z, t);
                t = __fmaf_rn(q4.w, kv4.w, t);
                sc[r] = __fmaf_rn(warp_sum(t), scale, rel_table[rto[i] + r * (kInkRelExtent + 1) + dist]);
            }
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const float mn = fmaxf(mw[i][r], sc[r]);
                const float al = __expf(mw[i][r] - mn);
                const float p  = __expf(sc[r] - mn);
                lw[i][r] = __fmaf_rn(lw[i][r], al, p);
                a[i][r][0] = __fmaf_rn(p, vv4.x, __fmul_rn(a[i][r][0], al));
                a[i][r][1] = __fmaf_rn(p, vv4.y, __fmul_rn(a[i][r][1], al));
                a[i][r][2] = __fmaf_rn(p, vv4.z, __fmul_rn(a[i][r][2], al));
                a[i][r][3] = __fmaf_rn(p, vv4.w, __fmul_rn(a[i][r][3], al));
                mw[i][r] = mn;
            }
        }
    }

    // ---- merge the four (virtual) warps of each row in the old order and write the partials ----
    __shared__ float sm_m[4], sm_l[4], sm_a[4][kInkHeadDim];
#pragma unroll
    for (int i = 0; i < RG; ++i) {
        const int m = g * RG + i;
        const int vw = (warp + u_beg - sb[i]) & 3;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (lane == 0) { sm_m[vw] = mw[i][r]; sm_l[vw] = lw[i][r]; }
            sm_a[vw][lane * 4 + 0] = a[i][r][0];
            sm_a[vw][lane * 4 + 1] = a[i][r][1];
            sm_a[vw][lane * 4 + 2] = a[i][r][2];
            sm_a[vw][lane * 4 + 3] = a[i][r][3];
            __syncthreads();
            if (warp == 0 && m < M) {
                float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
                float w0 = sm_l[0] > 0.0f ? __expf(sm_m[0] - mg) : 0.0f;
                float w1 = sm_l[1] > 0.0f ? __expf(sm_m[1] - mg) : 0.0f;
                float w2 = sm_l[2] > 0.0f ? __expf(sm_m[2] - mg) : 0.0f;
                float w3 = sm_l[3] > 0.0f ? __expf(sm_m[3] - mg) : 0.0f;
                // the old merge: X0 * w0 + X1 * w1 + X2 * w2 + X3 * w3 is compiled as fma(X3, w3, fma(X2, w2, fma(X0, w0, X1 * w1)))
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
}


#if defined(STRATA_INK_MAXWELL)
// Maxwell M=2 verify: the half-warp v2 kernel reads each K/V cell once for the two rows of the verify step.
// Each physical half-warp walks the union of the rows' split ranges (u_beg + hw + 8n); a row's keys keep the
// same virtual-half-warp assignment as k_ink_flash_gqa_splitk_v2, and the merge restores the 0..7 order.
template <bool SWA, int FMT>
__device__ __forceinline__ bool ink_v2_shared_load16(
    const InkKvVisitDesc& kv, int sl, int kh, int kp, int sub,
    float4& ka, float4& kb, float4& va, float4& vb) {
    if constexpr (!SWA) {
        if (kp < 0 || kp >= kv.cap_pos) return false;
    }
    bool use_host = false;
    int stride, pos_l;
    if constexpr (SWA) {
        stride = kv.cap_pos;
        pos_l = kp % kv.cap_pos;
    } else {
        use_host = (kv.host_cap > 0 && kp >= kv.dev_cap);
        stride = use_host ? kv.host_cap : (kv.host_cap > 0 ? kv.dev_cap : kv.cap_pos);
        pos_l = use_host ? (kp - kv.dev_cap) : kp;
    }
    const size_t hbase = (((size_t)sl * stride + pos_l) * kInkKVHeads + kh) * kInkHeadDim + (size_t)sub * 8;
    if constexpr (FMT == 0) {
        const __half* pk = use_host ? kv.h_k_f16 : kv.k_f16;
        const __half* pv = use_host ? kv.h_v_f16 : kv.v_f16;
        const uint4 kr = *(const uint4*)(pk + hbase);
        const uint4 vr = *(const uint4*)(pv + hbase);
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
        const uint8_t* pk = use_host ? kv.h_k_f8 : kv.k_f8;
        const uint8_t* pv = use_host ? kv.h_v_f8 : kv.v_f8;
        const size_t shbase = (((size_t)sl * stride + pos_l) * kInkKVHeads + kh);
        const float sk = (use_host ? kv.h_k_sc : kv.k_sc)[shbase];
        const float sv = (use_host ? kv.h_v_sc : kv.v_sc)[shbase];
        const uint2 kr = *(const uint2*)(pk + hbase);
        const uint2 vr = *(const uint2*)(pv + hbase);
        const float4 k0 = e4m3x4_to_f32x4(kr.x);
        const float4 k1 = e4m3x4_to_f32x4(kr.y);
        const float4 v0 = e4m3x4_to_f32x4(vr.x);
        const float4 v1 = e4m3x4_to_f32x4(vr.y);
        ka = make_float4(k0.x * sk, k0.y * sk, k0.z * sk, k0.w * sk);
        kb = make_float4(k1.x * sk, k1.y * sk, k1.z * sk, k1.w * sk);
        va = make_float4(v0.x * sv, v0.y * sv, v0.z * sv, v0.w * sv);
        vb = make_float4(v1.x * sv, v1.y * sv, v1.z * sv, v1.w * sv);
    }
    return true;
}

template <bool SWA, bool TREE, int FMT>
__global__ void __launch_bounds__(128) k_ink_flash_gqa_splitk_v2_shared2(
    const float* __restrict__ q,
    const float* __restrict__ rel_table,
    const float* __restrict__ sinks,
    InkKvVisitDesc kv,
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
    int n_splits) {
    INK_PDL_WAIT();
    const int kh = blockIdx.x;
    const int sp = blockIdx.y;
    const int m0 = blockIdx.z * 2;
    if (kh >= kInkKVHeads || sp >= n_splits || m0 >= M) return;
    const int m1 = (m0 + 1 < M) ? (m0 + 1) : m0;
    const bool has1 = (m0 + 1 < M);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = lane >> 4;
    const int sub = lane & 15;
    const int hw = warp * 2 + half;
    const int sl = slot0;
    const float scale = 0.08838834764831845f;
    const int h0 = 3 * kh;

    __shared__ float4 s_qa[2][3][16];
    __shared__ float4 s_qb[2][3][16];
    if (warp < 3 && half == 0) {
        {
            const float* qr = q + (((size_t)m0 * kInkHeads + h0 + warp) * kInkHeadDim) + sub * 8;
            s_qa[0][warp][sub] = *(const float4*)(qr);
            s_qb[0][warp][sub] = *(const float4*)(qr + 4);
        }
        if (has1) {
            const float* qr = q + (((size_t)m1 * kInkHeads + h0 + warp) * kInkHeadDim) + sub * 8;
            s_qa[1][warp][sub] = *(const float4*)(qr);
            s_qb[1][warp][sub] = *(const float4*)(qr + 4);
        }
    }
    const int tm = m0;
    const int qp0 = q_pos[m0];
    const int qp1 = q_pos[m1];
    const int tp0 = tree_k ? q_pos[0] : tree_p0;
    const int ks0 = SWA ? max(0, qp0 - kInkSwaWin + 1) : 0;
    const int ks1 = SWA ? max(0, qp1 - kInkSwaWin + 1) : 0;
    const int ke0 = qp0 + 1;
    const int ke1 = qp1 + 1;
    const int kl0 = max(0, ke0 - ks0);
    const int kl1 = max(0, ke1 - ks1);
    const int ps0 = (kl0 + n_splits - 1) / n_splits;
    const int ps1 = (kl1 + n_splits - 1) / n_splits;
    const int sb0 = ks0 + sp * ps0, se0 = min(ke0, sb0 + ps0);
    const int sb1 = ks1 + sp * ps1, se1 = min(ke1, sb1 + ps1);
    const int u_beg = min(sb0, sb1);
    const int u_end = max(se0, se1);
    const int vw0 = (hw + u_beg - sb0) & 7;
    const int vw1 = (hw + u_beg - sb1) & 7;
    const bool first0 = (sp == 0 && vw0 == 0);
    const bool first1 = (sp == 0 && vw1 == 0);

    const float* rt00 = rel_table + ((size_t)m0 * kInkHeads + h0 + 0) * (kInkRelExtent + 1);
    const float* rt01 = rel_table + ((size_t)m0 * kInkHeads + h0 + 1) * (kInkRelExtent + 1);
    const float* rt02 = rel_table + ((size_t)m0 * kInkHeads + h0 + 2) * (kInkRelExtent + 1);
    const float* rt10 = rel_table + ((size_t)m1 * kInkHeads + h0 + 0) * (kInkRelExtent + 1);
    const float* rt11 = rel_table + ((size_t)m1 * kInkHeads + h0 + 1) * (kInkRelExtent + 1);
    const float* rt12 = rel_table + ((size_t)m1 * kInkHeads + h0 + 2) * (kInkRelExtent + 1);
    const float z00 = rt00[kInkRelExtent], z01 = rt01[kInkRelExtent], z02 = rt02[kInkRelExtent];
    const float z10 = rt10[kInkRelExtent], z11 = rt11[kInkRelExtent], z12 = rt12[kInkRelExtent];

    float mw[2][3], lw[2][3], acc[2][3][8];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        mw[0][r] = first0 ? sinks[(size_t)m0 * kInkHeads + h0 + r] : -1e30f;
        lw[0][r] = first0 ? 1.0f : 0.0f;
        mw[1][r] = (has1 && first1) ? sinks[(size_t)m1 * kInkHeads + h0 + r] : -1e30f;
        lw[1][r] = (has1 && first1) ? 1.0f : 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) { acc[0][r][c] = 0.0f; acc[1][r][c] = 0.0f; }
    }

    for (int kp = u_beg + hw; kp < u_end; kp += 8) {
        const bool in0 = (kp >= sb0 && kp < se0);
        const bool in1 = has1 && (kp >= sb1 && kp < se1);
        if (!in0 && !in1) continue;
        bool use0 = in0, use1 = in1;
        if constexpr (TREE && SWA) {
            if (use0 && kp >= tp0 && (qp0 - kp) >= kInkSwaWin) use0 = false;
            if (use1 && kp >= tp0 && (qp1 - kp) >= kInkSwaWin) use1 = false;
        }
        const bool tree0 = TREE && in0 && kp >= tp0;
        const bool tree1 = TREE && in1 && kp >= tp0;
        const bool need_committed = (in0 && !tree0) || (in1 && !tree1);
        float4 cka, ckb, cva, cvb;
        if (need_committed) {
            if (!ink_v2_shared_load16<SWA, FMT>(kv, sl, kh, kp, sub, cka, ckb, cva, cvb))
                cka = ckb = cva = cvb = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (in0 && use0) {
            float4 ka = cka, kb = ckb, va = cva, vb = cvb;
            if (tree0) {
                const int anc_node = (int)tree_anc[m0 * kInkMaxTreeDepth + (kp - tp0)];
                const size_t tbase = ((size_t)anc_node * kInkKVHeads + kh) * kInkHeadDim + sub * 8;
                ka = *(const float4*)(tree_k + tbase);
                kb = *(const float4*)(tree_k + tbase + 4);
                va = *(const float4*)(tree_v + tbase);
                vb = *(const float4*)(tree_v + tbase + 4);
            }
            const int dist = min(max(qp0 - kp, 0), kInkRelExtent);
            const float b0 = dist < kInkRelExtent ? rt00[dist] : z00;
            const float b1 = dist < kInkRelExtent ? rt01[dist] : z01;
            const float b2 = dist < kInkRelExtent ? rt02[dist] : z02;
            const float4 qa0 = s_qa[0][0][sub], qb0 = s_qb[0][0][sub];
            const float4 qa1 = s_qa[0][1][sub], qb1 = s_qb[0][1][sub];
            const float4 qa2 = s_qa[0][2][sub], qb2 = s_qb[0][2][sub];
            const float s0 = __fmaf_rn(ink_warp_sum16(ink_dot8_rn(qa0, qb0, ka, kb)), scale, b0);
            const float s1 = __fmaf_rn(ink_warp_sum16(ink_dot8_rn(qa1, qb1, ka, kb)), scale, b1);
            const float s2 = __fmaf_rn(ink_warp_sum16(ink_dot8_rn(qa2, qb2, ka, kb)), scale, b2);
            const float sc[3] = {s0, s1, s2};
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const float mn = fmaxf(mw[0][r], sc[r]);
                const float al = __expf(mw[0][r] - mn);
                const float p  = __expf(sc[r] - mn);
                lw[0][r] = __fmaf_rn(lw[0][r], al, p);
                acc[0][r][0] = __fmaf_rn(p, va.x, __fmul_rn(acc[0][r][0], al));
                acc[0][r][1] = __fmaf_rn(p, va.y, __fmul_rn(acc[0][r][1], al));
                acc[0][r][2] = __fmaf_rn(p, va.z, __fmul_rn(acc[0][r][2], al));
                acc[0][r][3] = __fmaf_rn(p, va.w, __fmul_rn(acc[0][r][3], al));
                acc[0][r][4] = __fmaf_rn(p, vb.x, __fmul_rn(acc[0][r][4], al));
                acc[0][r][5] = __fmaf_rn(p, vb.y, __fmul_rn(acc[0][r][5], al));
                acc[0][r][6] = __fmaf_rn(p, vb.z, __fmul_rn(acc[0][r][6], al));
                acc[0][r][7] = __fmaf_rn(p, vb.w, __fmul_rn(acc[0][r][7], al));
                mw[0][r] = mn;
            }
        }
        if (in1 && use1) {
            float4 ka = cka, kb = ckb, va = cva, vb = cvb;
            if (tree1) {
                const int anc_node = (int)tree_anc[m1 * kInkMaxTreeDepth + (kp - tp0)];
                const size_t tbase = ((size_t)anc_node * kInkKVHeads + kh) * kInkHeadDim + sub * 8;
                ka = *(const float4*)(tree_k + tbase);
                kb = *(const float4*)(tree_k + tbase + 4);
                va = *(const float4*)(tree_v + tbase);
                vb = *(const float4*)(tree_v + tbase + 4);
            }
            const int dist = min(max(qp1 - kp, 0), kInkRelExtent);
            const float b0 = dist < kInkRelExtent ? rt10[dist] : z10;
            const float b1 = dist < kInkRelExtent ? rt11[dist] : z11;
            const float b2 = dist < kInkRelExtent ? rt12[dist] : z12;
            const float4 qa0 = s_qa[1][0][sub], qb0 = s_qb[1][0][sub];
            const float4 qa1 = s_qa[1][1][sub], qb1 = s_qb[1][1][sub];
            const float4 qa2 = s_qa[1][2][sub], qb2 = s_qb[1][2][sub];
            const float s0 = __fmaf_rn(ink_warp_sum16(ink_dot8_rn(qa0, qb0, ka, kb)), scale, b0);
            const float s1 = __fmaf_rn(ink_warp_sum16(ink_dot8_rn(qa1, qb1, ka, kb)), scale, b1);
            const float s2 = __fmaf_rn(ink_warp_sum16(ink_dot8_rn(qa2, qb2, ka, kb)), scale, b2);
            const float sc[3] = {s0, s1, s2};
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const float mn = fmaxf(mw[1][r], sc[r]);
                const float al = __expf(mw[1][r] - mn);
                const float p  = __expf(sc[r] - mn);
                lw[1][r] = __fmaf_rn(lw[1][r], al, p);
                acc[1][r][0] = __fmaf_rn(p, va.x, __fmul_rn(acc[1][r][0], al));
                acc[1][r][1] = __fmaf_rn(p, va.y, __fmul_rn(acc[1][r][1], al));
                acc[1][r][2] = __fmaf_rn(p, va.z, __fmul_rn(acc[1][r][2], al));
                acc[1][r][3] = __fmaf_rn(p, va.w, __fmul_rn(acc[1][r][3], al));
                acc[1][r][4] = __fmaf_rn(p, vb.x, __fmul_rn(acc[1][r][4], al));
                acc[1][r][5] = __fmaf_rn(p, vb.y, __fmul_rn(acc[1][r][5], al));
                acc[1][r][6] = __fmaf_rn(p, vb.z, __fmul_rn(acc[1][r][6], al));
                acc[1][r][7] = __fmaf_rn(p, vb.w, __fmul_rn(acc[1][r][7], al));
                mw[1][r] = mn;
            }
        }
    }

    __shared__ float sm_m[8], sm_l[8], sm_a[8][kInkHeadDim];
#define INK_V2_SHARED_MERGE_ROW(I_, M_, VW_) do { \
        const int m_ = (M_); \
        const int vw_ = (VW_); \
        _Pragma("unroll") \
        for (int r = 0; r < 3; ++r) { \
            if (sub == 0) { sm_m[vw_] = mw[I_][r]; sm_l[vw_] = lw[I_][r]; } \
            _Pragma("unroll") \
            for (int c = 0; c < 8; ++c) sm_a[vw_][sub * 8 + c] = acc[I_][r][c]; \
            __syncthreads(); \
            if (warp == 0) { \
                float mg = sm_m[0]; \
                _Pragma("unroll") \
                for (int h = 1; h < 8; ++h) mg = fmaxf(mg, sm_m[h]); \
                float w[8]; \
                _Pragma("unroll") \
                for (int h = 0; h < 8; ++h) w[h] = sm_l[h] > 0.0f ? __expf(sm_m[h] - mg) : 0.0f; \
                float lt = 0.0f; \
                _Pragma("unroll") \
                for (int h = 0; h < 8; ++h) lt = __fmaf_rn(sm_l[h], w[h], lt); \
                const size_t idx_sp = ((size_t)m_ * kInkHeads + h0 + r) * n_splits + sp; \
                if (lane == 0) { part_m[idx_sp] = mg; part_l[idx_sp] = lt; } \
                float o[4]; \
                _Pragma("unroll") \
                for (int c = 0; c < 4; ++c) { \
                    float aacc = 0.0f; \
                    _Pragma("unroll") \
                    for (int h = 0; h < 8; ++h) aacc = __fmaf_rn(sm_a[h][lane * 4 + c], w[h], aacc); \
                    o[c] = aacc; \
                } \
                *(float4*)(part_o + idx_sp * kInkHeadDim + lane * 4) = make_float4(o[0], o[1], o[2], o[3]); \
            } \
            __syncthreads(); \
        } \
    } while (0)
    INK_V2_SHARED_MERGE_ROW(0, m0, vw0);
    if (has1) INK_V2_SHARED_MERGE_ROW(1, m1, vw1);
#undef INK_V2_SHARED_MERGE_ROW
    (void)tm;
}
#endif  // STRATA_INK_MAXWELL

// ---------------------------------------------------------------------------------------------------------------------------------------------------------------
// Switch, dispatch and start-up self check.
//
// STRATA_INK_VERIFY_SHARED_KV   unset     = on Maxwell, on for global visits whose step actually reads a host tail (rows default 2); off on other builds
//                               0         = off (the old kernel runs, nothing else changes)
//                               1         = on for the global visits whose K/V has a host tail (host_cap > 0): there every verify row re-reads the tail over PCIe
//                               all       = on for every global visit (A/B only: with the whole K/V in VRAM the old kernel is as fast or faster)
// STRATA_INK_VERIFY_SHARED_ROWS rows per CTA, 1 / 2 / 4 / 6 / 8 (default 8 explicit, 2 Maxwell auto): a step of M rows reads each cell ceil(M / rows) times instead of M times
//
// On first use (the runner's init calls ink_verify_shared_cfg()) the kernel is checked against the old one on synthetic data; a single differing bit switches the
// feature off again with a message, so "on" can never mean "different answers" on a compiler / card where the two would not round the same way.
// ---------------------------------------------------------------------------------------------------------------------------------------------------------------
inline bool ink_launch_splitk_shared_raw(
    cudaStream_t st, int rg, const float* q, const float* rel_table, const float* sinks, const InkKvVisitDesc& kv, int slot0, const int32_t* q_pos,
    const float* tree_k, const float* tree_v, const uint8_t* tree_anc, float* part_m, float* part_l, float* part_o, int M, int n_splits);

__global__ void k_shared_selfcheck_fill(float* p, size_t n, uint32_t seed, float amp) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint64_t x = (uint64_t)i * 0x9E3779B97F4A7C15ull + seed * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        p[i] = (((uint32_t)((x ^ (x >> 31)) >> 40) & 0xFFFFFF) * (1.0f / 16777216.0f) - 0.5f) * amp;
    }
}
__global__ void k_shared_selfcheck_f16(__half* p, const float* src, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = __float2half_rn(src[i]);
}

inline bool ink_shared_selfcheck(int rg) {
    constexpr int kCap = 6000, kM = 8, kSp = kInkAttnMaxSplits, kTp0 = 5000;
    const size_t kv_n = (size_t)kCap * kInkKVHeads * kInkHeadDim, np = (size_t)kM * kInkHeads * kSp;
    float *fk = nullptr, *fv = nullptr, *q = nullptr, *rel = nullptr, *sinks = nullptr, *tk = nullptr, *tv = nullptr, *pm[2] = {}, *pl[2] = {}, *po[2] = {};
    __half *hk = nullptr, *hv = nullptr;
    int32_t* pos = nullptr;
    uint8_t *anc = nullptr, *dep = nullptr;
    bool ok = true;
    ok = ok && cudaMalloc(&fk, kv_n * 4) == cudaSuccess && cudaMalloc(&fv, kv_n * 4) == cudaSuccess && cudaMalloc(&hk, kv_n * 2) == cudaSuccess && cudaMalloc(&hv, kv_n * 2) == cudaSuccess;
    ok = ok && cudaMalloc(&q, (size_t)kM * kInkHeads * kInkHeadDim * 4) == cudaSuccess && cudaMalloc(&rel, (size_t)kM * kInkHeads * (kInkRelExtent + 1) * 4) == cudaSuccess;
    ok = ok && cudaMalloc(&sinks, (size_t)kM * kInkHeads * 4) == cudaSuccess && cudaMalloc(&tk, (size_t)kM * kInkKVHeads * kInkHeadDim * 4) == cudaSuccess;
    ok = ok && cudaMalloc(&tv, (size_t)kM * kInkKVHeads * kInkHeadDim * 4) == cudaSuccess && cudaMalloc(&pos, kM * 4) == cudaSuccess;
    ok = ok && cudaMalloc(&anc, 32 * kInkMaxTreeDepth) == cudaSuccess && cudaMalloc(&dep, 32) == cudaSuccess;
    for (int i = 0; i < 2 && ok; ++i)
        ok = ok && cudaMalloc(&pm[i], np * 4) == cudaSuccess && cudaMalloc(&pl[i], np * 4) == cudaSuccess && cudaMalloc(&po[i], np * kInkHeadDim * 4) == cudaSuccess;
    bool same = false;
    if (ok) {
        k_shared_selfcheck_fill<<<256, 256>>>(fk, kv_n, 1, 6.0f);
        k_shared_selfcheck_fill<<<256, 256>>>(fv, kv_n, 2, 4.0f);
        k_shared_selfcheck_f16<<<256, 256>>>(hk, fk, kv_n);
        k_shared_selfcheck_f16<<<256, 256>>>(hv, fv, kv_n);
        k_shared_selfcheck_fill<<<256, 256>>>(q, (size_t)kM * kInkHeads * kInkHeadDim, 3, 6.0f);
        k_shared_selfcheck_fill<<<256, 256>>>(rel, (size_t)kM * kInkHeads * (kInkRelExtent + 1), 4, 4.0f);
        k_shared_selfcheck_fill<<<8, 256>>>(sinks, (size_t)kM * kInkHeads, 5, 8.0f);
        k_shared_selfcheck_fill<<<64, 256>>>(tk, (size_t)kM * kInkKVHeads * kInkHeadDim, 6, 4.0f);
        k_shared_selfcheck_fill<<<64, 256>>>(tv, (size_t)kM * kInkKVHeads * kInkHeadDim, 7, 4.0f);
        int32_t hp[kM];
        uint8_t ha[32 * kInkMaxTreeDepth] = {}, hd[32] = {};
        for (int i = 0; i < kM; ++i) {   // a chain of 8 nodes: node i sees ancestors 0..i
            hp[i] = kTp0 + i;
            hd[i] = (uint8_t)i;
            for (int d = 0; d <= i && d < kInkMaxTreeDepth; ++d) ha[i * kInkMaxTreeDepth + d] = (uint8_t)d;
        }
        cudaMemcpy(pos, hp, sizeof(hp), cudaMemcpyHostToDevice);
        cudaMemcpy(anc, ha, sizeof(ha), cudaMemcpyHostToDevice);
        cudaMemcpy(dep, hd, sizeof(hd), cudaMemcpyHostToDevice);
        InkKvVisitDesc kv{};
        kv.k_f16 = hk; kv.v_f16 = hv; kv.cap_pos = kCap; kv.dev_cap = kCap; kv.host_cap = 0; kv.is_swa = false; kv.kv_fmt = 0;
        cudaMemset(pm[0], 0xFF, np * 4); cudaMemset(pl[0], 0xFF, np * 4); cudaMemset(po[0], 0xFF, np * kInkHeadDim * 4);
        cudaMemset(pm[1], 0x00, np * 4); cudaMemset(pl[1], 0x00, np * 4); cudaMemset(po[1], 0x00, np * kInkHeadDim * 4);
        k_ink_flash_gqa_splitk<<<dim3(kInkKVHeads, kSp, kM), 128>>>(q, rel, sinks, kv, nullptr, 0, pos, tk, tv, anc, dep, 0, pm[0], pl[0], po[0], kM, kSp);
        const bool launched = ink_launch_splitk_shared_raw(0, rg, q, rel, sinks, kv, 0, pos, tk, tv, anc, pm[1], pl[1], po[1], kM, kSp);
        if (launched && cudaDeviceSynchronize() == cudaSuccess) {
            std::vector<float> a(np), b(np), c(np), d(np), e(np * kInkHeadDim), f(np * kInkHeadDim);
            cudaMemcpy(a.data(), pm[0], np * 4, cudaMemcpyDeviceToHost); cudaMemcpy(b.data(), pm[1], np * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(c.data(), pl[0], np * 4, cudaMemcpyDeviceToHost); cudaMemcpy(d.data(), pl[1], np * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(e.data(), po[0], np * kInkHeadDim * 4, cudaMemcpyDeviceToHost); cudaMemcpy(f.data(), po[1], np * kInkHeadDim * 4, cudaMemcpyDeviceToHost);
            same = std::memcmp(a.data(), b.data(), np * 4) == 0 && std::memcmp(c.data(), d.data(), np * 4) == 0 && std::memcmp(e.data(), f.data(), np * kInkHeadDim * 4) == 0;
        }
    }
    cudaGetLastError();
    for (void* p : {(void*)fk, (void*)fv, (void*)hk, (void*)hv, (void*)q, (void*)rel, (void*)sinks, (void*)tk, (void*)tv, (void*)pos, (void*)anc, (void*)dep,
                    (void*)pm[0], (void*)pm[1], (void*)pl[0], (void*)pl[1], (void*)po[0], (void*)po[1]})
        if (p) cudaFree(p);
    return ok && same;
}

#if defined(STRATA_INK_MAXWELL)
__global__ void k_shared_selfcheck_u8(uint8_t* p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint64_t x = (uint64_t)i * 0x9E3779B97F4A7C15ull + seed * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        p[i] = (uint8_t)(((x ^ (x >> 31)) >> 16) & 0x77u);
    }
}

// Checks the M=2 shared v2 kernel against k_ink_flash_gqa_splitk_v2 bit for bit (global tree, SWA, fp8).
inline bool ink_shared_v2_selfcheck() {
    constexpr int kCap = 6000, kM = 2, kSp = 8;
    const size_t kvdim = (size_t)kCap * kInkKVHeads * kInkHeadDim;
    const size_t np = (size_t)kM * kInkHeads * kSp;
    float *fk = nullptr, *fv = nullptr, *q = nullptr, *rel = nullptr, *sinks = nullptr, *tk = nullptr, *tv = nullptr;
    float *pm[2] = {}, *pl[2] = {}, *po[2] = {}, *ksc = nullptr, *vsc = nullptr;
    __half *hk = nullptr, *hv = nullptr;
    uint8_t *k8 = nullptr, *v8 = nullptr, *anc = nullptr, *dep = nullptr;
    int32_t* pos = nullptr;
    bool ok = cudaMalloc(&fk, kvdim * 4) == cudaSuccess && cudaMalloc(&fv, kvdim * 4) == cudaSuccess &&
              cudaMalloc(&hk, kvdim * 2) == cudaSuccess && cudaMalloc(&hv, kvdim * 2) == cudaSuccess &&
              cudaMalloc(&k8, kvdim) == cudaSuccess && cudaMalloc(&v8, kvdim) == cudaSuccess &&
              cudaMalloc(&q, (size_t)kM * kInkHeads * kInkHeadDim * 4) == cudaSuccess &&
              cudaMalloc(&rel, (size_t)kM * kInkHeads * (kInkRelExtent + 1) * 4) == cudaSuccess &&
              cudaMalloc(&sinks, (size_t)kM * kInkHeads * 4) == cudaSuccess &&
              cudaMalloc(&tk, (size_t)kM * kInkKVHeads * kInkHeadDim * 4) == cudaSuccess &&
              cudaMalloc(&tv, (size_t)kM * kInkKVHeads * kInkHeadDim * 4) == cudaSuccess &&
              cudaMalloc(&ksc, (size_t)kCap * kInkKVHeads * 4) == cudaSuccess &&
              cudaMalloc(&vsc, (size_t)kCap * kInkKVHeads * 4) == cudaSuccess &&
              cudaMalloc(&pos, kM * 4) == cudaSuccess && cudaMalloc(&anc, 32 * kInkMaxTreeDepth) == cudaSuccess &&
              cudaMalloc(&dep, 32) == cudaSuccess;
    for (int i = 0; i < 2 && ok; ++i)
        ok = cudaMalloc(&pm[i], np * 4) == cudaSuccess && cudaMalloc(&pl[i], np * 4) == cudaSuccess &&
             cudaMalloc(&po[i], np * kInkHeadDim * 4) == cudaSuccess;
    bool all_same = ok;
    if (ok) {
        k_shared_selfcheck_fill<<<256, 256>>>(fk, kvdim, 11, 5.0f);
        k_shared_selfcheck_fill<<<256, 256>>>(fv, kvdim, 12, 3.0f);
        k_shared_selfcheck_f16<<<256, 256>>>(hk, fk, kvdim);
        k_shared_selfcheck_f16<<<256, 256>>>(hv, fv, kvdim);
        k_shared_selfcheck_u8<<<256, 256>>>(k8, kvdim, 13);
        k_shared_selfcheck_u8<<<256, 256>>>(v8, kvdim, 14);
        k_shared_selfcheck_fill<<<64, 256>>>(ksc, (size_t)kCap * kInkKVHeads, 15, 4.0f);
        k_shared_selfcheck_fill<<<64, 256>>>(vsc, (size_t)kCap * kInkKVHeads, 16, 4.0f);
        k_shared_selfcheck_fill<<<256, 256>>>(q, (size_t)kM * kInkHeads * kInkHeadDim, 17, 4.0f);
        k_shared_selfcheck_fill<<<256, 256>>>(rel, (size_t)kM * kInkHeads * (kInkRelExtent + 1), 18, 3.0f);
        k_shared_selfcheck_fill<<<8, 256>>>(sinks, (size_t)kM * kInkHeads, 19, 2.0f);
        k_shared_selfcheck_fill<<<64, 256>>>(tk, (size_t)kM * kInkKVHeads * kInkHeadDim, 20, 2.0f);
        k_shared_selfcheck_fill<<<64, 256>>>(tv, (size_t)kM * kInkKVHeads * kInkHeadDim, 21, 2.0f);
        int32_t hp[kM] = {5000, 5001};
        uint8_t ha[32 * kInkMaxTreeDepth] = {}, hd[32] = {};
        ha[0] = 0; ha[kInkMaxTreeDepth + 0] = 0; ha[kInkMaxTreeDepth + 1] = 1;
        hd[0] = 0; hd[1] = 1;
        cudaMemcpy(pos, hp, sizeof(hp), cudaMemcpyHostToDevice);
        cudaMemcpy(anc, ha, sizeof(ha), cudaMemcpyHostToDevice);
        cudaMemcpy(dep, hd, sizeof(hd), cudaMemcpyHostToDevice);

        auto check = [&](const char* name, InkKvVisitDesc kv, bool swa, bool tree, int fmt, int tp0) {
            if (!all_same) return;
            cudaMemset(pm[0], 0xFF, np * 4); cudaMemset(pl[0], 0xFF, np * 4); cudaMemset(po[0], 0xFF, np * kInkHeadDim * 4);
            cudaMemset(pm[1], 0x00, np * 4); cudaMemset(pl[1], 0x00, np * 4); cudaMemset(po[1], 0x00, np * kInkHeadDim * 4);
#define SC_LAUNCH(A, B, C) do { \
                k_ink_flash_gqa_splitk_v2<A, B, C><<<dim3(kInkKVHeads, kSp, kM), 128>>>( \
                    q, rel, sinks, kv, nullptr, 0, pos, tree ? tk : nullptr, tree ? tv : nullptr, anc, dep, tp0, pm[0], pl[0], po[0], kM, kSp); \
                k_ink_flash_gqa_splitk_v2_shared2<A, B, C><<<dim3(kInkKVHeads, kSp, 1), 128>>>( \
                    q, rel, sinks, kv, 0, pos, tree ? tk : nullptr, tree ? tv : nullptr, anc, dep, tp0, pm[1], pl[1], po[1], kM, kSp); \
            } while (0)
            if (swa) { if (fmt == 0) { if (tree) SC_LAUNCH(true, true, 0); else SC_LAUNCH(true, false, 0); }
                       else          { if (tree) SC_LAUNCH(true, true, 1); else SC_LAUNCH(true, false, 1); } }
            else     { if (fmt == 0) { if (tree) SC_LAUNCH(false, true, 0); else SC_LAUNCH(false, false, 0); }
                       else          { if (tree) SC_LAUNCH(false, true, 1); else SC_LAUNCH(false, false, 1); } }
#undef SC_LAUNCH
            if (cudaDeviceSynchronize() != cudaSuccess) { (void)cudaGetLastError(); all_same = false; return; }
            std::vector<float> a(np), b(np), c(np), d(np), e(np * kInkHeadDim), f(np * kInkHeadDim);
            cudaMemcpy(a.data(), pm[0], np * 4, cudaMemcpyDeviceToHost); cudaMemcpy(b.data(), pm[1], np * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(c.data(), pl[0], np * 4, cudaMemcpyDeviceToHost); cudaMemcpy(d.data(), pl[1], np * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(e.data(), po[0], np * kInkHeadDim * 4, cudaMemcpyDeviceToHost); cudaMemcpy(f.data(), po[1], np * kInkHeadDim * 4, cudaMemcpyDeviceToHost);
            // pm entries whose part_l <= 0 may be ignored by the merge; still require the same bits where written.
            bool same = std::memcmp(c.data(), d.data(), np * 4) == 0 && std::memcmp(e.data(), f.data(), np * kInkHeadDim * 4) == 0;
            for (size_t i = 0; i < np && same; ++i) if (c[i] > 0.0f && a[i] != b[i]) same = false;
            if (!same) { all_same = false; }
            (void)name;
        };
        InkKvVisitDesc kv{};
        kv.k_f16 = hk; kv.v_f16 = hv; kv.cap_pos = kCap; kv.dev_cap = kCap; kv.host_cap = 0; kv.is_swa = false; kv.kv_fmt = 0;
        check("global-fp16-tree", kv, false, true, 0, 5000);
        kv.is_swa = true; kv.cap_pos = 1025; kv.dev_cap = 1025; kv.host_cap = 0; kv.kv_fmt = 0;
        check("swa-fp16", kv, true, false, 0, 0);
        kv.is_swa = false; kv.cap_pos = kCap; kv.dev_cap = kCap; kv.host_cap = 0; kv.kv_fmt = 1;
        kv.k_f8 = k8; kv.v_f8 = v8; kv.k_sc = ksc; kv.v_sc = vsc;
        check("global-fp8-tree", kv, false, true, 1, 5000);
        kv.is_swa = true; kv.cap_pos = 1025; kv.dev_cap = 1025; kv.host_cap = 0; kv.kv_fmt = 1;
        check("swa-fp8", kv, true, false, 1, 0);
    }
    cudaGetLastError();
    for (void* p : {(void*)fk, (void*)fv, (void*)hk, (void*)hv, (void*)k8, (void*)v8, (void*)q, (void*)rel, (void*)sinks,
                    (void*)tk, (void*)tv, (void*)ksc, (void*)vsc, (void*)pos, (void*)anc, (void*)dep,
                    (void*)pm[0], (void*)pm[1], (void*)pl[0], (void*)pl[1], (void*)po[0], (void*)po[1]})
        if (p) cudaFree(p);
    return ok && all_same;
}
#endif

struct InkSharedCfg {
    int rg = 0;                  // 0 = off
    bool all = false;            // also the visits whose K/V is entirely in VRAM
    bool host_tail_only = false; // Maxwell auto: only when the step's max key reaches past dev_cap
    bool v2 = false;             // Maxwell M=2 half-warp shared kernel self-check passed
};

inline const InkSharedCfg& ink_verify_shared_cfg() {
    static const InkSharedCfg cfg = [] {
        InkSharedCfg c;
        const char* e = std::getenv("STRATA_INK_VERIFY_SHARED_KV");
#if defined(STRATA_INK_MAXWELL)
        const bool auto_on = (!e || !e[0]);
#else
        const bool auto_on = false;
#endif
        if (e && e[0] == '0') return c;
        if (!auto_on && (!e || !e[0])) return c;
        c.all = e && (e[0] == 'a' || e[0] == 'A');
        c.host_tail_only = auto_on;
        int rg = auto_on ? 2 : 8;
        if (const char* r = std::getenv("STRATA_INK_VERIFY_SHARED_ROWS")) rg = std::atoi(r);
        if (!(rg == 1 || rg == 2 || rg == 4 || rg == 6 || rg == 8)) rg = 8;
        if (!ink_shared_selfcheck(rg)) {
            std::fprintf(stderr, "[InkCUDA] STRATA_INK_VERIFY_SHARED_KV: the one-read verify kernel does not reproduce the old kernel's bits on this build / card: left OFF\n");
            return c;
        }
        c.rg = rg;
#if defined(STRATA_INK_MAXWELL)
        c.v2 = ink_shared_v2_selfcheck();
        if (!c.v2) std::fprintf(stderr, "[InkCUDA] STRATA_INK_VERIFY_SHARED_KV: M=2 shared-v2 kernel did not match the splitk_v2 bits: left OFF (regular v2 path)\n");
#endif
        std::fprintf(stderr, "[InkCUDA] STRATA_INK_VERIFY_SHARED_KV: verify steps read each KV cell once per group of %d rows (%s); bit-identical to the old kernel (start-up check passed)\n",
                     rg, c.all ? "every global visit" : (c.host_tail_only ? "global visits with an actual host tail (Maxwell auto)" : "global visits with a host tail"));
        return c;
    }();
    return cfg;
}

// Launch the shared kernel for the given row-group size.  Returns false when it does not apply (the caller launches the old kernel).
inline bool ink_launch_splitk_shared_raw(
    cudaStream_t st, int rg, const float* q, const float* rel_table, const float* sinks, const InkKvVisitDesc& kv, int slot0, const int32_t* q_pos,
    const float* tree_k, const float* tree_v, const uint8_t* tree_anc, float* part_m, float* part_l, float* part_o, int M, int n_splits) {
    if (rg <= 0 || kv.is_swa || M < 2) return false;
#define INK_SHARED_CASE(R)                                                                                                       \
    case R: {                                                                                                                    \
        const unsigned grid = (unsigned)(kInkKVHeads * n_splits * ((M + R - 1) / R));                                            \
        k_ink_flash_gqa_splitk_shared<R><<<grid, 128, 0, st>>>(q, rel_table, sinks, kv, slot0, q_pos, tree_k, tree_v, tree_anc, \
                                                               part_m, part_l, part_o, M, n_splits);                             \
        return true;                                                                                                             \
    }
    switch (rg) {
        INK_SHARED_CASE(1)
        INK_SHARED_CASE(2)
        INK_SHARED_CASE(4)
        INK_SHARED_CASE(6)
        INK_SHARED_CASE(8)
        default: return false;
    }
#undef INK_SHARED_CASE
}

// The runner's call (verify step, global visit): applies the switch and the host-tail rule.
inline bool ink_launch_splitk_shared(
    cudaStream_t st, const float* q, const float* rel_table, const float* sinks, const InkKvVisitDesc& kv, int slot0, const int32_t* q_pos,
    const float* tree_k, const float* tree_v, const uint8_t* tree_anc, float* part_m, float* part_l, float* part_o, int M, int n_splits, int max_pos) {
    const InkSharedCfg& c = ink_verify_shared_cfg();
    if (c.rg <= 0 || (!c.all && kv.host_cap <= 0)) return false;
    if (c.host_tail_only && max_pos < kv.dev_cap) return false;
    return ink_launch_splitk_shared_raw(st, c.rg, q, rel_table, sinks, kv, slot0, q_pos, tree_k, tree_v, tree_anc, part_m, part_l, part_o, M, n_splits);
}

#if defined(STRATA_INK_MAXWELL)
// M=2 verify: launch the shared half-warp v2 kernel (falls back when the config is off or the shape is not supported).
inline bool ink_launch_splitk_v2_shared(
    cudaStream_t st, const float* q, const float* rel_table, const float* sinks, const InkKvVisitDesc& kv, int slot0,
    const int32_t* q_pos, const float* tree_k, const float* tree_v, const uint8_t* tree_anc, const uint8_t* tree_dep,
    int tree_p0, float* part_m, float* part_l, float* part_o, int M, int n_splits) {
    const InkSharedCfg& c = ink_verify_shared_cfg();
    if (!c.v2 || c.rg <= 0 || M != 2 || (kv.kv_fmt != 0 && kv.kv_fmt != 1)) return false;
    if (!(c.all || c.host_tail_only || kv.host_cap > 0)) return false;
    const int tp0 = tree_p0;
    const dim3 grid(kInkKVHeads, n_splits, 1);
#define INK_V2_SHARED_LAUNCH(SWA_, TREE_, FMT_) \
    k_ink_flash_gqa_splitk_v2_shared2<SWA_, TREE_, FMT_><<<grid, 128, 0, st>>>( \
        q, rel_table, sinks, kv, slot0, q_pos, tree_k, tree_v, tree_anc, tree_dep, tp0, \
        part_m, part_l, part_o, M, n_splits)
    if (kv.is_swa) {
        if (kv.kv_fmt == 1) {
            if (tree_k) INK_V2_SHARED_LAUNCH(true, true, 1); else INK_V2_SHARED_LAUNCH(true, false, 1);
        } else {
            if (tree_k) INK_V2_SHARED_LAUNCH(true, true, 0); else INK_V2_SHARED_LAUNCH(true, false, 0);
        }
    } else {
        if (kv.kv_fmt == 1) {
            if (tree_k) INK_V2_SHARED_LAUNCH(false, true, 1); else INK_V2_SHARED_LAUNCH(false, false, 1);
        } else {
            if (tree_k) INK_V2_SHARED_LAUNCH(false, true, 0); else INK_V2_SHARED_LAUNCH(false, false, 0);
        }
    }
#undef INK_V2_SHARED_LAUNCH
    return true;
}
#endif

}  // namespace strata::ink
