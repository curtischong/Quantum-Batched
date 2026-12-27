#pragma once
// ============================================================================
// High-Throughput Tensor Core Complex GEMM Kernels for Quantum-VYVANSE Batcher
//   - Ozaki-II INT8 CRT (opA=C, opB=N, K>>M,N): S=8 (~1e-8), S=10 (~5e-11)
//   - 1-Pass Scaled 1/2-Split FP16 (opA=N, opB=N, M>>K): ns=1 / ns=2 (1.4e-6)
// Ported from patches/qe_gpu_accel.cu (Wave 5/6) with Engine-owned scratch.
// ============================================================================

#include <cuda_fp16.h>

namespace vyv_batch {

static const int H_OZ_MODS[13] = {256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 211, 199};
static const int H_OZ_S_CFG[3] = {8, 10, 12};
__constant__ int D_OZ_MODS[16];
__constant__ double D_OZ_MODS_F[16];
__constant__ int D_OZ_HM[16];
__constant__ int D_OZ_WINV[3][16];
__constant__ double D_OZ_INV_M[16];
__constant__ double D_OZ_INV_ML[16];

static bool g_vyv_oz_tables_inited = false;
static double g_vyv_oz_M_hi[3] = {0.0, 0.0, 0.0};
static double g_vyv_oz_M_lo[3] = {0.0, 0.0, 0.0};
static double g_vyv_oz_hlog[3] = {0.0, 0.0, 0.0};

static inline int vyv_oz_mod_inv(int a, int m) {
    int t = 0, newt = 1, r = m, newr = ((a % m) + m) % m;
    while (newr != 0) {
        int q = r / newr;
        int tmp = t - q * newt; t = newt; newt = tmp;
        tmp = r - q * newr; r = newr; newr = tmp;
    }
    return (t < 0) ? t + m : t;
}

static inline void vyv_ensure_ozaki_tables() {
    if (g_vyv_oz_tables_inited) return;
    int hm[16] = {0};
    double mf[16] = {0}, inv_hi[16] = {0}, inv_lo[16] = {0};
    for (int s = 0; s < 13; ++s) {
        int m = H_OZ_MODS[s];
        mf[s] = (double)m;
        hm[s] = m >> 1;
        double ih = 1.0 / (double)m;
        inv_hi[s] = ih;
        inv_lo[s] = fma(-ih, (double)m, 1.0) / (double)m;
    }
    int winv[3][16] = {{0}};
    for (int c = 0; c < 3; ++c) {
        int S = H_OZ_S_CFG[c];
        double log2M = 0.0, mh = 1.0, ml = 0.0;
        for (int s = 0; s < S; ++s) {
            int m = H_OZ_MODS[s];
            log2M += log2((double)m);
            double p = mh * (double)m;
            double e = fma(mh, (double)m, -p) + ml * (double)m;
            mh = p + e; ml = e - (mh - p);
            int pm = 1;
            for (int t = 0; t < S; ++t) if (t != s) pm = (pm * (H_OZ_MODS[t] % m)) % m;
            winv[c][s] = vyv_oz_mod_inv(pm, m);
        }
        g_vyv_oz_M_hi[c] = mh;
        g_vyv_oz_M_lo[c] = ml;
        g_vyv_oz_hlog[c] = std::min(51.0, 0.5 * (log2M + log2(0.45)));
    }
    CUDA_CHECK_VOID(cudaMemcpyToSymbol(D_OZ_MODS, H_OZ_MODS, 13 * sizeof(int)));
    CUDA_CHECK_VOID(cudaMemcpyToSymbol(D_OZ_MODS_F, mf, 13 * sizeof(double)));
    CUDA_CHECK_VOID(cudaMemcpyToSymbol(D_OZ_HM, hm, 13 * sizeof(int)));
    CUDA_CHECK_VOID(cudaMemcpyToSymbol(D_OZ_WINV, winv, sizeof(winv)));
    CUDA_CHECK_VOID(cudaMemcpyToSymbol(D_OZ_INV_M, inv_hi, 13 * sizeof(double)));
    CUDA_CHECK_VOID(cudaMemcpyToSymbol(D_OZ_INV_ML, inv_lo, 13 * sizeof(double)));
    g_vyv_oz_tables_inited = true;
}

__device__ __forceinline__ int vyv_oz_cmod_f64(double x, double mf, double im, int hm) {
    int r = (int)fma(-rint(x * im), mf, x);
    if (r > hm) r -= (int)mf; else if (r < -hm) r += (int)mf;
    return r;
}
__device__ __forceinline__ int vyv_oz_cmod_sum(int rr, int ri, int m, int hm) {
    int rs = rr + ri;
    if (rs > hm) rs -= m; else if (rs < -hm) rs += m;
    return rs;
}
__device__ __forceinline__ int32_t vyv_oz_pack4(int a, int b, int c, int d) {
    return ((int32_t)(uint8_t)(int8_t)a) | (((int32_t)(uint8_t)(int8_t)b) << 8) |
           (((int32_t)(uint8_t)(int8_t)c) << 16) | (((int32_t)(uint8_t)(int8_t)d) << 24);
}
__device__ __forceinline__ void vyv_oz_dd_add(double& ah, double& al, double bh, double bl) {
    double s = ah + bh, v = s - ah;
    double e = (ah - (s - v)) + (bh - v) + al + bl;
    ah = s + e; al = e - (ah - s);
}

__global__ void k_vyv_oz_col_exp(int K, int N, int ld, int conj_flag, const double2* __restrict__ X, double hlog, int* __restrict__ exp_out) {
    int j = blockIdx.x; if (j >= N) return;
    const double2* col = X + (long long)j * ld;
    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        double2 v = col[k];
        double vr = v.x, vi = conj_flag ? -v.y : v.y, vs = vr + vi;
        s0 += vr * vr; s1 += vi * vi; s2 += vs * vs;
    }
    __shared__ double sh0[256], sh1[256], sh2[256];
    sh0[threadIdx.x] = s0; sh1[threadIdx.x] = s1; sh2[threadIdx.x] = s2;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            sh0[threadIdx.x] += sh0[threadIdx.x + off];
            sh1[threadIdx.x] += sh1[threadIdx.x + off];
            sh2[threadIdx.x] += sh2[threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double nrm = sqrt(fmax(fmax(sh0[0], sh1[0]), sh2[0]));
        exp_out[j] = (nrm > 0.0 && isfinite(nrm)) ? (int)floor(hlog - log2(nrm) - 0.05) : 0;
    }
}

__global__ void k_vyv_oz_quant_col_vec4(
    int k0, int Kt, int Kt_pad, int N, int ld, int conj_flag, int S,
    const double2* __restrict__ X, const int* __restrict__ exp_s, int32_t* __restrict__ Q4
) {
    int j = blockIdx.y; if (j >= N) return;
    int k4 = blockIdx.x * blockDim.x + threadIdx.x;
    int K4_pad = Kt_pad >> 2;
    if (k4 >= K4_pad) return;
    int k = k4 << 2;
    double sc = ldexp(1.0, exp_s[j]);
    double xr[4], xi[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        if (k + u < Kt) {
            double2 v = X[(long long)j * ld + (k0 + k + u)];
            xr[u] = rint(v.x * sc);
            xi[u] = rint((conj_flag ? -v.y : v.y) * sc);
        } else { xr[u] = xi[u] = 0.0; }
    }
    long long ps4 = (long long)N * K4_pad;
    long long idx4 = (long long)j * K4_pad + k4;
    {
        int rr[4], ri[4], rs[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int r0 = (int)fma(-rint(xr[u] * 0.00390625), 256.0, xr[u]);
            if (r0 >= 128) r0 -= 256; else if (r0 < -128) r0 += 256;
            int r1 = (int)fma(-rint(xi[u] * 0.00390625), 256.0, xi[u]);
            if (r1 >= 128) r1 -= 256; else if (r1 < -128) r1 += 256;
            int r2 = r0 + r1; if (r2 >= 128) r2 -= 256; else if (r2 < -128) r2 += 256;
            rr[u] = r0; ri[u] = r1; rs[u] = r2;
        }
        Q4[(0 * S + 0) * ps4 + idx4] = vyv_oz_pack4(rr[0], rr[1], rr[2], rr[3]);
        Q4[(1 * S + 0) * ps4 + idx4] = vyv_oz_pack4(ri[0], ri[1], ri[2], ri[3]);
        Q4[(2 * S + 0) * ps4 + idx4] = vyv_oz_pack4(rs[0], rs[1], rs[2], rs[3]);
    }
    for (int s = 1; s < S; ++s) {
        int m = D_OZ_MODS[s], hm = D_OZ_HM[s];
        double mf = D_OZ_MODS_F[s], im = D_OZ_INV_M[s];
        int rr[4], ri[4], rs[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            rr[u] = vyv_oz_cmod_f64(xr[u], mf, im, hm);
            ri[u] = vyv_oz_cmod_f64(xi[u], mf, im, hm);
            rs[u] = vyv_oz_cmod_sum(rr[u], ri[u], m, hm);
        }
        Q4[(0 * S + s) * ps4 + idx4] = vyv_oz_pack4(rr[0], rr[1], rr[2], rr[3]);
        Q4[(1 * S + s) * ps4 + idx4] = vyv_oz_pack4(ri[0], ri[1], ri[2], ri[3]);
        Q4[(2 * S + s) * ps4 + idx4] = vyv_oz_pack4(rs[0], rs[1], rs[2], rs[3]);
    }
}

__global__ void k_vyv_oz_crt_out(
    int M, int N, int ldc, int cfg, int S, double M_hi, double M_lo,
    double alpha, double beta,
    const int* __restrict__ ea, const int* __restrict__ eb,
    const int32_t* __restrict__ C_i32, double2* __restrict__ C_out
) {
    long long mn = (long long)M * N;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= mn) return;
    int i = (int)(idx % M), j = (int)(idx / M);
    double unscale = alpha * ldexp(1.0, -(ea[i] + eb[j]));
    double vals[3];
    #pragma unroll
    for (int p = 0; p < 3; ++p) {
        double fh = 0.0, fl = 0.0;
        for (int s = 0; s < S; ++s) {
            int m = D_OZ_MODS[s], w = D_OZ_WINV[cfg][s], hm = D_OZ_HM[s];
            int32_t c = C_i32[(p * S + s) * mn + idx];
            int r;
            if (m == 256) { r = (int)(((int64_t)c * w) & 255); if (r >= 128) r -= 256; }
            else {
                double dc = (double)c;
                int cm = (int)fma(-rint(dc * D_OZ_INV_M[s]), D_OZ_MODS_F[s], dc);
                double cw = (double)(cm * w);
                r = (int)fma(-rint(cw * D_OZ_INV_M[s]), D_OZ_MODS_F[s], cw);
                if (r > hm) r -= m; else if (r < -hm) r += m;
            }
            double th = (double)r * D_OZ_INV_M[s];
            double tl = fma((double)r, D_OZ_INV_M[s], -th) + (double)r * D_OZ_INV_ML[s];
            vyv_oz_dd_add(fh, fl, th, tl);
        }
        double q = rint(fh);
        vyv_oz_dd_add(fh, fl, -q, 0.0);
        vals[p] = (M_hi * fh + (M_hi * fl + M_lo * fh)) * unscale;
    }
    double re = vals[0] - vals[1], im = vals[2] - vals[0] - vals[1];
    long long dst = (long long)j * ldc + i;
    if (beta == 0.0) C_out[dst] = make_double2(re, im);
    else { double2 old = C_out[dst]; C_out[dst] = make_double2(re + beta * old.x, im + beta * old.y); }
}

__global__ void k_vyv_sp16_row_exp(int M, int K, int ld, const double2* __restrict__ A, int* __restrict__ ea) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    double mx = 0.0;
    for (int k = 0; k < K; ++k) {
        double2 v = A[(long long)k * ld + i];
        mx = fmax(mx, fmax(fabs(v.x), fabs(v.y)));
    }
    ea[i] = (mx > 0.0 && isfinite(mx)) ? (ilogb(mx) + 1) : 0;
}

__global__ void k_vyv_sp16_col_exp(int K, int N, int ld, const double2* __restrict__ B, int* __restrict__ eb) {
    int j = blockIdx.x; if (j >= N) return;
    const double2* col = B + (long long)j * ld;
    double mx = 0.0;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        double2 v = col[k];
        mx = fmax(mx, fmax(fabs(v.x), fabs(v.y)));
    }
    __shared__ double sh[256];
    sh[threadIdx.x] = mx;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) sh[threadIdx.x] = fmax(sh[threadIdx.x], sh[threadIdx.x + off]);
        __syncthreads();
    }
    if (threadIdx.x == 0) eb[j] = (sh[0] > 0.0 && isfinite(sh[0])) ? (ilogb(sh[0]) + 1) : 0;
}

__global__ void k_vyv_sp16_split_A_tile(int m0, int Mt, int K, int ld, int ns,
                                        const double2* __restrict__ A, const int* __restrict__ ea,
                                        __half* __restrict__ Ah) {
    long long tot = (long long)Mt * K;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    int li = (int)(idx % Mt), k = (int)(idx / Mt);
    double sc = ldexp(1.0, -ea[m0 + li]);
    double2 v = A[(long long)k * ld + (m0 + li)];
    double vr = v.x * sc, vi = v.y * sc, vs = vr + vi;
    __half hr0 = __double2half(vr), hi0 = __double2half(vi), hs0 = __double2half(vs);
    Ah[(0 * ns + 0) * tot + idx] = hr0;
    Ah[(1 * ns + 0) * tot + idx] = hi0;
    Ah[(2 * ns + 0) * tot + idx] = hs0;
    if (ns >= 2) {
        Ah[(0 * ns + 1) * tot + idx] = __double2half((vr - __half2float(hr0)) * 1024.0);
        Ah[(1 * ns + 1) * tot + idx] = __double2half((vi - __half2float(hi0)) * 1024.0);
        Ah[(2 * ns + 1) * tot + idx] = __double2half((vs - __half2float(hs0)) * 1024.0);
    }
}

__global__ void k_vyv_sp16_split_B(int K, int N, int ld, int ns,
                                   const double2* __restrict__ B, const int* __restrict__ eb,
                                   __half* __restrict__ Bh) {
    long long tot = (long long)K * N;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    int k = (int)(idx % K), j = (int)(idx / K);
    double sc = ldexp(1.0, -eb[j]);
    double2 v = B[(long long)j * ld + k];
    double vr = v.x * sc, vi = v.y * sc, vs = vr + vi;
    __half hr0 = __double2half(vr), hi0 = __double2half(vi), hs0 = __double2half(vs);
    Bh[(0 * ns + 0) * tot + idx] = hr0;
    Bh[(1 * ns + 0) * tot + idx] = hi0;
    Bh[(2 * ns + 0) * tot + idx] = hs0;
    if (ns >= 2) {
        Bh[(0 * ns + 1) * tot + idx] = __double2half((vr - __half2float(hr0)) * 1024.0);
        Bh[(1 * ns + 1) * tot + idx] = __double2half((vi - __half2float(hi0)) * 1024.0);
        Bh[(2 * ns + 1) * tot + idx] = __double2half((vs - __half2float(hs0)) * 1024.0);
    }
}

__global__ void k_vyv_sp16_unscale_out(int m0, int Mt, int N, int ldc, double alpha, double beta,
                                       const int* __restrict__ ea, const int* __restrict__ eb,
                                       const float* __restrict__ C32, double2* __restrict__ C64) {
    long long mn = (long long)Mt * N;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= mn) return;
    int li = (int)(idx % Mt), j = (int)(idx / Mt);
    double sc = alpha * ldexp(1.0, ea[m0 + li] + eb[j]);
    double p1 = (double)C32[0 * mn + idx];
    double p2 = (double)C32[1 * mn + idx];
    double p3 = (double)C32[2 * mn + idx];
    double re = (p1 - p2) * sc;
    double im = (p3 - p1 - p2) * sc;
    long long dst = (long long)j * ldc + (m0 + li);
    if (beta == 0.0) C64[dst] = make_double2(re, im);
    else { double2 o = C64[dst]; C64[dst] = make_double2(re + beta * o.x, im + beta * o.y); }
}

__global__ void k_vyv_cast_z2c(long long n, const double2* __restrict__ src, float2* __restrict__ dst) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { double2 v = src[i]; dst[i] = make_float2((float)v.x, (float)v.y); }
}
__global__ void k_vyv_cast_c2z(long long n, const float2* __restrict__ src, double2* __restrict__ dst) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float2 v = src[i]; dst[i] = make_double2((double)v.x, (double)v.y); }
}
__global__ void k_vyv_cast_f2d(long long n, const float* __restrict__ src, double* __restrict__ dst) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (double)src[i];
}

}  // namespace vyv_batch
