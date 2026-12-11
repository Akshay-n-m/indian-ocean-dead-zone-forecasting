// =============================================================================
//  spmm_bench.cu  -  GPU acceleration benchmarks (CUDA)
//
//  Mode "spmm"   : graph aggregation Z = A X (the core of every ST-GCN layer)
//                  CPU sequential | CPU OpenMP | 4 CUDA kernels:
//                    naive      one thread per row (uncoalesced feature reads)
//                    warp_row   one warp per row, lanes over features (coalesced)
//                    crc        GE-SpMM style Coalesced Row Caching in __shared__
//                               memory + Coarse-grained Warp Merging (CF = 2)
//                    vec4       float4-packed features, one 16-byte load per edge
//                               (F == 4: [Chl, SST, Depth, O2])
//  Mode "streams": daily batches through PCIe: synchronous pageable copies vs
//                  pinned memory + N asynchronous CUDA streams (overlap)
//  Mode "regrid" : bilinear upsampling of a float4 grid: CPU seq | CPU OpenMP |
//                  CUDA global memory | CUDA 2D texture memory (hardware filter)
//
//  Every GPU result is checked against the CPU reference (max abs error).
//
//  Usage:
//    ./spmm_bench --mode all --outdir ../results [--csr graph.csr] [--quick]
// =============================================================================
#include <cuda_runtime.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#define CK(call)                                                                      \
    do {                                                                              \
        cudaError_t e_ = (call);                                                      \
        if (e_ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),  \
                         __FILE__, __LINE__);                                         \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

static double wall_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ------------------------------------------------------------------ graphs ---
struct CSR {
    int N = 0, nnz = 0;
    std::vector<int> row_ptr, col_ind;
    std::vector<float> val;
};

// 2-D ocean-like grid graph: 8 neighbours + self loop, ~half the edges pruned
// (only "upstream" neighbours whose current flows towards the node), row-normalised.
static CSR make_grid_graph(int n_target, unsigned seed) {
    int side = std::max(2, (int)std::lround(std::sqrt((double)n_target)));
    CSR g;
    g.N = side * side;
    g.row_ptr.assign(g.N + 1, 0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    std::vector<float> cu(g.N), cv(g.N);
    for (int i = 0; i < g.N; ++i) { cu[i] = U(rng) * 0.3f; cv[i] = -0.2f + U(rng) * 0.2f; }
    const int dy[8] = {-1, -1, -1, 0, 0, 1, 1, 1}, dx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    for (int n = 0; n < g.N; ++n) {
        int y = n / side, x = n % side;
        float sum = 0.1f;
        size_t start = g.col_ind.size();
        for (int k = 0; k < 8; ++k) {
            int yy = y + dy[k], xx = x + dx[k];
            if (k == 4) { g.col_ind.push_back(n); g.val.push_back(0.1f); }
            if (yy < 0 || yy >= side || xx < 0 || xx >= side) continue;
            int m = yy * side + xx;
            float len = std::sqrt((float)(dy[k] * dy[k] + dx[k] * dx[k]));
            float w = cu[m] * (-dx[k] / len) + cv[m] * (-dy[k] / len);
            if (w > 0) { g.col_ind.push_back(m); g.val.push_back(w); sum += w; }
        }
        for (size_t p = start; p < g.col_ind.size(); ++p) g.val[p] /= sum;
        g.row_ptr[n + 1] = (int)g.col_ind.size();
    }
    g.nnz = (int)g.col_ind.size();
    return g;
}

static bool load_csr(const std::string& path, CSR& g) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    int32_t hdr[2];
    in.read(reinterpret_cast<char*>(hdr), 8);
    g.N = hdr[0]; g.nnz = hdr[1];
    g.row_ptr.resize(g.N + 1); g.col_ind.resize(g.nnz); g.val.resize(g.nnz);
    in.read(reinterpret_cast<char*>(g.row_ptr.data()), 4 * (size_t)(g.N + 1));
    in.read(reinterpret_cast<char*>(g.col_ind.data()), 4 * (size_t)g.nnz);
    in.read(reinterpret_cast<char*>(g.val.data()), 4 * (size_t)g.nnz);
    return (bool)in;
}

// --------------------------------------------------------------- CPU SpMM ---
static void spmm_cpu(const CSR& g, const float* X, float* Y, int F, bool par) {
#pragma omp parallel for schedule(dynamic, 256) if (par)
    for (int i = 0; i < g.N; ++i) {
        float* y = Y + (size_t)i * F;
        for (int f = 0; f < F; ++f) y[f] = 0.f;
        for (int p = g.row_ptr[i]; p < g.row_ptr[i + 1]; ++p) {
            const float w = g.val[p];
            const float* x = X + (size_t)g.col_ind[p] * F;
            for (int f = 0; f < F; ++f) y[f] += w * x[f];
        }
    }
}

// ------------------------------------------------------------ GPU kernels ---
__global__ void spmm_naive(int N, int F, const int* __restrict__ rp, const int* __restrict__ ci,
                           const float* __restrict__ v, const float* __restrict__ X,
                           float* __restrict__ Y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    int s = rp[row], e = rp[row + 1];
    for (int f = 0; f < F; ++f) {
        float acc = 0.f;
        for (int p = s; p < e; ++p) acc += v[p] * X[(size_t)ci[p] * F + f];
        Y[(size_t)row * F + f] = acc;
    }
}

__global__ void spmm_warp_row(int N, int F, const int* __restrict__ rp, const int* __restrict__ ci,
                              const float* __restrict__ v, const float* __restrict__ X,
                              float* __restrict__ Y) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int s = rp[row], e = rp[row + 1];
    for (int f = lane; f < F; f += 32) {
        float acc = 0.f;
        for (int p = s; p < e; ++p) acc += __ldg(&v[p]) * __ldg(&X[(size_t)__ldg(&ci[p]) * F + f]);
        Y[(size_t)row * F + f] = acc;
    }
}

constexpr int WARPS_PER_BLOCK = 8;

// GE-SpMM style: the warp loads up to 32 (col, val) pairs of its row in ONE
// coalesced transaction into shared memory, then every lane reuses them for its
// CF feature columns (coarse-grained warp merging).
template <int CF>
__global__ void spmm_crc(int N, int F, const int* __restrict__ rp, const int* __restrict__ ci,
                         const float* __restrict__ v, const float* __restrict__ X,
                         float* __restrict__ Y) {
    __shared__ int sh_col[WARPS_PER_BLOCK][32];
    __shared__ float sh_val[WARPS_PER_BLOCK][32];
    int wib = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS_PER_BLOCK + wib;
    if (row >= N) return;  // whole warp leaves together
    int s = rp[row], e = rp[row + 1];
    for (int fbase = 0; fbase < F; fbase += 32 * CF) {
        float acc[CF];
#pragma unroll
        for (int q = 0; q < CF; ++q) acc[q] = 0.f;
        for (int p0 = s; p0 < e; p0 += 32) {
            int p = p0 + lane;
            if (p < e) { sh_col[wib][lane] = ci[p]; sh_val[wib][lane] = v[p]; }
            __syncwarp();
            int cnt = min(32, e - p0);
            for (int k = 0; k < cnt; ++k) {
                int c = sh_col[wib][k];
                float w = sh_val[wib][k];
#pragma unroll
                for (int q = 0; q < CF; ++q) {
                    int f = fbase + lane + q * 32;
                    if (f < F) acc[q] += w * __ldg(&X[(size_t)c * F + f]);
                }
            }
            __syncwarp();
        }
#pragma unroll
        for (int q = 0; q < CF; ++q) {
            int f = fbase + lane + q * 32;
            if (f < F) Y[(size_t)row * F + f] = acc[q];
        }
    }
}

__global__ void spmm_vec4(int N, const int* __restrict__ rp, const int* __restrict__ ci,
                          const float* __restrict__ v, const float4* __restrict__ X,
                          float4* __restrict__ Y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = rp[row]; p < rp[row + 1]; ++p) {
        float w = __ldg(&v[p]);
        float4 x = __ldg(&X[__ldg(&ci[p])]);
        acc.x += w * x.x; acc.y += w * x.y; acc.z += w * x.z; acc.w += w * x.w;
    }
    Y[row] = acc;
}

struct DevCSR { int N, nnz; int* rp; int* ci; float* v; };

static DevCSR upload(const CSR& g) {
    DevCSR d{g.N, g.nnz, nullptr, nullptr, nullptr};
    CK(cudaMalloc(&d.rp, 4 * (size_t)(g.N + 1)));
    CK(cudaMalloc(&d.ci, 4 * (size_t)g.nnz));
    CK(cudaMalloc(&d.v, 4 * (size_t)g.nnz));
    CK(cudaMemcpy(d.rp, g.row_ptr.data(), 4 * (size_t)(g.N + 1), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.ci, g.col_ind.data(), 4 * (size_t)g.nnz, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.v, g.val.data(), 4 * (size_t)g.nnz, cudaMemcpyHostToDevice));
    return d;
}
static void release(DevCSR& d) { cudaFree(d.rp); cudaFree(d.ci); cudaFree(d.v); }

static void launch(const std::string& k, const DevCSR& g, int F, const float* X, float* Y,
                   cudaStream_t st = 0) {
    if (k == "naive") {
        spmm_naive<<<(g.N + 255) / 256, 256, 0, st>>>(g.N, F, g.rp, g.ci, g.v, X, Y);
    } else if (k == "warp_row") {
        size_t threads = (size_t)g.N * 32;
        spmm_warp_row<<<(unsigned)((threads + 255) / 256), 256, 0, st>>>(g.N, F, g.rp, g.ci, g.v, X, Y);
    } else if (k == "crc") {
        unsigned blocks = (g.N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        if (F > 32) spmm_crc<2><<<blocks, 32 * WARPS_PER_BLOCK, 0, st>>>(g.N, F, g.rp, g.ci, g.v, X, Y);
        else        spmm_crc<1><<<blocks, 32 * WARPS_PER_BLOCK, 0, st>>>(g.N, F, g.rp, g.ci, g.v, X, Y);
    } else if (k == "vec4") {
        spmm_vec4<<<(g.N + 255) / 256, 256, 0, st>>>(g.N, g.rp, g.ci, g.v,
                                                     reinterpret_cast<const float4*>(X),
                                                     reinterpret_cast<float4*>(Y));
    }
    CK(cudaGetLastError());
}

static float time_kernel(const std::string& k, const DevCSR& g, int F, const float* X, float* Y, int reps) {
    for (int i = 0; i < 3; ++i) launch(k, g, F, X, Y);
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a));
    for (int i = 0; i < reps; ++i) launch(k, g, F, X, Y);
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms / reps;
}

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, (double)std::fabs(a[i] - b[i]));
    return m;
}

static void bench_spmm(FILE* fo, const CSR& g, const std::string& gname, const std::vector<int>& Fs, bool quick) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    DevCSR dg = upload(g);
    for (int F : Fs) {
        size_t nx = (size_t)g.N * F;
        std::vector<float> X(nx), Yref(nx), Yomp(nx), Ygpu(nx);
        for (auto& x : X) x = U(rng);
        double flops = 2.0 * g.nnz * F;
        int cpu_reps = g.N > 2000000 ? 1 : 3;

        double t0 = wall_ms();
        for (int r = 0; r < cpu_reps; ++r) spmm_cpu(g, X.data(), Yref.data(), F, false);
        double t_seq = (wall_ms() - t0) / cpu_reps;
        spmm_cpu(g, X.data(), Yomp.data(), F, true);
        t0 = wall_ms();
        for (int r = 0; r < cpu_reps; ++r) spmm_cpu(g, X.data(), Yomp.data(), F, true);
        double t_omp = (wall_ms() - t0) / cpu_reps;

        float *dX, *dY;
        CK(cudaMalloc(&dX, nx * 4)); CK(cudaMalloc(&dY, nx * 4));
        t0 = wall_ms();
        CK(cudaMemcpy(dX, X.data(), nx * 4, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
        double t_h2d = wall_ms() - t0;

        std::fprintf(fo, "%s,%d,%d,%d,cpu_sequential,%.4f,%.3f,0,%.3f\n", gname.c_str(), g.N, g.nnz, F, t_seq, flops / t_seq / 1e6, 1.0);
        std::fprintf(fo, "%s,%d,%d,%d,cpu_openmp,%.4f,%.3f,%g,%.3f\n", gname.c_str(), g.N, g.nnz, F, t_omp, flops / t_omp / 1e6, max_abs_diff(Yref, Yomp), t_seq / t_omp);
        std::printf("  N=%-8d nnz=%-9d F=%-3d cpu_seq %9.3f ms | cpu_omp %8.3f ms (%5.1fx) | H2D X %.2f ms\n",
                    g.N, g.nnz, F, t_seq, t_omp, t_seq / t_omp, t_h2d);
        std::vector<std::string> kernels = {"naive", "warp_row", "crc"};
        if (F == 4) kernels.push_back("vec4");
        for (auto& k : kernels) {
            CK(cudaMemset(dY, 0, nx * 4));
            float ms = time_kernel(k, dg, F, dX, dY, quick ? 5 : 20);
            CK(cudaMemcpy(Ygpu.data(), dY, nx * 4, cudaMemcpyDeviceToHost));
            double err = max_abs_diff(Yref, Ygpu);
            std::fprintf(fo, "%s,%d,%d,%d,cuda_%s,%.4f,%.3f,%g,%.3f\n", gname.c_str(), g.N, g.nnz, F,
                         k.c_str(), ms, flops / ms / 1e6, err, t_seq / ms);
            std::printf("      cuda_%-9s %8.4f ms  %7.1f GFLOP/s  speedup vs seq %7.1fx  max err %.1e %s\n",
                        k.c_str(), ms, flops / ms / 1e6, t_seq / ms, err, err < 1e-3 ? "ok" : "CHECK");
        }
        std::fprintf(fo, "%s,%d,%d,%d,h2d_transfer_X,%.4f,0,0,0\n", gname.c_str(), g.N, g.nnz, F, t_h2d);
        cudaFree(dX); cudaFree(dY);
    }
    release(dg);
}

// ---------------------------------------------------------------- streams ---
// Each daily batch runs LAYERS graph aggregations, like one ST-GCN forward pass
// (2 ST-Conv blocks x 2 hops x 2 directions = 8 SpMMs), ping-ponging between buffers.
constexpr int LAYERS = 8;

static void bench_streams(FILE* fo, const CSR& g, int F, int days) {
    size_t nx = (size_t)g.N * F, bytes = nx * 4;
    DevCSR dg = upload(g);
    std::vector<float> Xp(nx * days);  // pageable host memory
    for (size_t i = 0; i < Xp.size(); ++i) Xp[i] = (float)((i * 2654435761u) % 1000) / 1000.f;
    std::vector<float> Yp(nx * days);
    float *Xpin, *Ypin;
    CK(cudaMallocHost(&Xpin, bytes * days));
    CK(cudaMallocHost(&Ypin, bytes * days));
    std::memcpy(Xpin, Xp.data(), bytes * days);
    std::printf("  streams: N=%d F=%d, %d daily batches of %.1f MB, %d SpMM layers per batch\n", g.N, F, days, bytes / 1e6, LAYERS);

    // (a) synchronous, pageable memory, one buffer
    float *dX, *dY;
    CK(cudaMalloc(&dX, bytes)); CK(cudaMalloc(&dY, bytes));
    CK(cudaDeviceSynchronize());
    double t0 = wall_ms();
    for (int d = 0; d < days; ++d) {
        CK(cudaMemcpy(dX, Xp.data() + d * nx, bytes, cudaMemcpyHostToDevice));
        for (int l = 0; l < LAYERS; ++l) launch("crc", dg, F, l % 2 ? dY : dX, l % 2 ? dX : dY);
        CK(cudaMemcpy(Yp.data() + d * nx, dX, bytes, cudaMemcpyDeviceToHost));
    }
    CK(cudaDeviceSynchronize());
    double t_sync = wall_ms() - t0;
    std::fprintf(fo, "sync_pageable,1,%d,%d,%d,%.3f,1.0\n", g.N, F, days, t_sync);
    std::printf("      sync pageable                     : %8.2f ms\n", t_sync);
    cudaFree(dX); cudaFree(dY);

    // (b) pinned memory + S asynchronous streams, two issue orders:
    //   depth-first  : per day H2D -> kernels -> D2H on its stream. With ONE copy engine the
    //                  D2H of day d sits in the copy queue in front of the H2D of day d+1,
    //                  so copies and compute barely overlap.
    //   breadth-first: for a round of S days issue all H2D, then all kernels, then all D2H,
    //                  so the copy engine can upload the next batch while the GPU computes.
    for (int breadth = 0; breadth < 2; ++breadth) {
        for (int S : {1, 2, 4, 8}) {
            std::vector<cudaStream_t> st(S);
            std::vector<float*> bx(S), by(S);
            for (int s = 0; s < S; ++s) {
                CK(cudaStreamCreate(&st[s]));
                CK(cudaMalloc(&bx[s], bytes)); CK(cudaMalloc(&by[s], bytes));
            }
            auto h2d = [&](int d, int s) {
                CK(cudaMemcpyAsync(bx[s], Xpin + d * nx, bytes, cudaMemcpyHostToDevice, st[s])); };
            auto run = [&](int s) {
                for (int l = 0; l < LAYERS; ++l)
                    launch("crc", dg, F, l % 2 ? by[s] : bx[s], l % 2 ? bx[s] : by[s], st[s]); };
            auto d2h = [&](int d, int s) {
                CK(cudaMemcpyAsync(Ypin + d * nx, bx[s], bytes, cudaMemcpyDeviceToHost, st[s])); };
            std::memset(Ypin, 0, bytes * days);
            CK(cudaDeviceSynchronize());
            t0 = wall_ms();
            if (!breadth) {
                for (int d = 0; d < days; ++d) { int s = d % S; h2d(d, s); run(s); d2h(d, s); }
            } else {
                for (int d0 = 0; d0 < days; d0 += S) {
                    int n = std::min(S, days - d0);
                    for (int i = 0; i < n; ++i) h2d(d0 + i, i);
                    for (int i = 0; i < n; ++i) run(i);
                    for (int i = 0; i < n; ++i) d2h(d0 + i, i);
                }
            }
            CK(cudaDeviceSynchronize());
            double t = wall_ms() - t0;
            bool same = std::memcmp(Ypin, Yp.data(), bytes * days) == 0;
            const char* name = breadth ? "breadth_first" : "depth_first";
            std::fprintf(fo, "%s,%d,%d,%d,%d,%.3f,%.3f\n", name, S, g.N, F, days, t, t_sync / t);
            std::printf("      pinned %-13s %d stream(s): %8.2f ms  (%.2fx vs sync) %s\n", name, S, t,
                        t_sync / t, same ? "[results identical]" : "[results differ!]");
            for (int s = 0; s < S; ++s) { cudaStreamDestroy(st[s]); cudaFree(bx[s]); cudaFree(by[s]); }
        }
    }
    cudaFreeHost(Xpin); cudaFreeHost(Ypin);
    release(dg);
}

// ----------------------------------------------------------------- regrid ---
static void regrid_cpu(const float4* src, int H, int W, int K, float4* dst, bool par) {
    int Ht = H * K, Wt = W * K;
    float invK = 1.0f / K;
#pragma omp parallel for schedule(static) if (par)
    for (int y = 0; y < Ht; ++y) {
        float sy = std::min(std::max((y + 0.5f) * invK - 0.5f, 0.f), (float)(H - 1));
        int i0 = (int)sy, i1 = std::min(i0 + 1, H - 1);
        float fy = sy - i0;
        for (int x = 0; x < Wt; ++x) {
            float sx = std::min(std::max((x + 0.5f) * invK - 0.5f, 0.f), (float)(W - 1));
            int j0 = (int)sx, j1 = std::min(j0 + 1, W - 1);
            float fx = sx - j0;
            float4 a = src[i0 * W + j0], b = src[i0 * W + j1], c = src[i1 * W + j0], d = src[i1 * W + j1];
            float w00 = (1 - fy) * (1 - fx), w01 = (1 - fy) * fx, w10 = fy * (1 - fx), w11 = fy * fx;
            dst[(size_t)y * Wt + x] = make_float4(w00 * a.x + w01 * b.x + w10 * c.x + w11 * d.x,
                                                  w00 * a.y + w01 * b.y + w10 * c.y + w11 * d.y,
                                                  w00 * a.z + w01 * b.z + w10 * c.z + w11 * d.z,
                                                  w00 * a.w + w01 * b.w + w10 * c.w + w11 * d.w);
        }
    }
}

__global__ void regrid_global(const float4* __restrict__ src, int H, int W, int K, float4* __restrict__ dst) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    int Ht = H * K, Wt = W * K;
    if (x >= Wt || y >= Ht) return;
    float invK = 1.0f / K;
    float sy = fminf(fmaxf((y + 0.5f) * invK - 0.5f, 0.f), (float)(H - 1));
    float sx = fminf(fmaxf((x + 0.5f) * invK - 0.5f, 0.f), (float)(W - 1));
    int i0 = (int)sy, j0 = (int)sx, i1 = min(i0 + 1, H - 1), j1 = min(j0 + 1, W - 1);
    float fy = sy - i0, fx = sx - j0;
    float4 a = __ldg(&src[i0 * W + j0]), b = __ldg(&src[i0 * W + j1]);
    float4 c = __ldg(&src[i1 * W + j0]), d = __ldg(&src[i1 * W + j1]);
    float w00 = (1 - fy) * (1 - fx), w01 = (1 - fy) * fx, w10 = fy * (1 - fx), w11 = fy * fx;
    dst[(size_t)y * Wt + x] = make_float4(w00 * a.x + w01 * b.x + w10 * c.x + w11 * d.x,
                                          w00 * a.y + w01 * b.y + w10 * c.y + w11 * d.y,
                                          w00 * a.z + w01 * b.z + w10 * c.z + w11 * d.z,
                                          w00 * a.w + w01 * b.w + w10 * c.w + w11 * d.w);
}

// Texture path: the texture unit does the bilinear interpolation in hardware,
// caches 2-D neighbourhoods and clamps at the borders without branches.
__global__ void regrid_texture(cudaTextureObject_t tex, int Ht, int Wt, float K, float4* __restrict__ dst) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= Wt || y >= Ht) return;
    dst[(size_t)y * Wt + x] = tex2D<float4>(tex, (x + 0.5f) / K, (y + 0.5f) / K);
}

static void bench_regrid(FILE* fo, int H, int W, int K) {
    int Ht = H * K, Wt = W * K;
    size_t ns = (size_t)H * W, nt = (size_t)Ht * Wt;
    std::vector<float4> src(ns), ref(nt), out(nt), gpu(nt);
    for (int i = 0; i < H; ++i)
        for (int j = 0; j < W; ++j)
            src[(size_t)i * W + j] = make_float4(0.5f + 0.4f * std::sin(0.05f * i), 28.f + std::cos(0.03f * j),
                                                 (float)(i + j), 120.f + 50.f * std::sin(0.02f * (i - j)));
    double t0 = wall_ms(); regrid_cpu(src.data(), H, W, K, ref.data(), false); double t_seq = wall_ms() - t0;
    regrid_cpu(src.data(), H, W, K, out.data(), true);
    t0 = wall_ms(); regrid_cpu(src.data(), H, W, K, out.data(), true); double t_omp = wall_ms() - t0;

    float4 *dsrc, *ddst;
    CK(cudaMalloc(&dsrc, ns * sizeof(float4))); CK(cudaMalloc(&ddst, nt * sizeof(float4)));
    CK(cudaMemcpy(dsrc, src.data(), ns * sizeof(float4), cudaMemcpyHostToDevice));
    dim3 block(16, 16), grid((Wt + 15) / 16, (Ht + 15) / 16);

    cudaChannelFormatDesc desc = cudaCreateChannelDesc<float4>();
    cudaArray_t arr;
    CK(cudaMallocArray(&arr, &desc, W, H));
    CK(cudaMemcpy2DToArray(arr, 0, 0, src.data(), W * sizeof(float4), W * sizeof(float4), H, cudaMemcpyHostToDevice));
    cudaResourceDesc rd; std::memset(&rd, 0, sizeof(rd));
    rd.resType = cudaResourceTypeArray; rd.res.array.array = arr;
    cudaTextureDesc td; std::memset(&td, 0, sizeof(td));
    td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModeLinear; td.readMode = cudaReadModeElementType; td.normalizedCoords = 0;
    cudaTextureObject_t tex; CK(cudaCreateTextureObject(&tex, &rd, &td, nullptr));

    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    auto timeit = [&](auto fn) {
        fn(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(a)); for (int r = 0; r < 20; ++r) fn(); CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms, a, b)); return ms / 20;
    };
    float t_glob = timeit([&] { regrid_global<<<grid, block>>>(dsrc, H, W, K, ddst); });
    CK(cudaMemcpy(gpu.data(), ddst, nt * sizeof(float4), cudaMemcpyDeviceToHost));
    auto err4 = [&](const std::vector<float4>& p) {
        double m = 0;
        for (size_t i = 0; i < nt; ++i) {
            m = std::max(m, (double)std::fabs(p[i].x - ref[i].x)); m = std::max(m, (double)std::fabs(p[i].y - ref[i].y));
            m = std::max(m, (double)std::fabs(p[i].z - ref[i].z)); m = std::max(m, (double)std::fabs(p[i].w - ref[i].w));
        }
        return m;
    };
    double e_glob = err4(gpu);
    float t_tex = timeit([&] { regrid_texture<<<grid, block>>>(tex, Ht, Wt, (float)K, ddst); });
    CK(cudaMemcpy(gpu.data(), ddst, nt * sizeof(float4), cudaMemcpyDeviceToHost));
    double e_tex = err4(gpu);  // texture weights use 8-bit fixed-point fractions

    std::fprintf(fo, "%d,%d,%d,cpu_sequential,%.4f,1.0,0\n", H, W, K, t_seq);
    std::fprintf(fo, "%d,%d,%d,cpu_openmp,%.4f,%.3f,%g\n", H, W, K, t_omp, t_seq / t_omp, err4(out));
    std::fprintf(fo, "%d,%d,%d,cuda_global,%.4f,%.3f,%g\n", H, W, K, t_glob, t_seq / t_glob, e_glob);
    std::fprintf(fo, "%d,%d,%d,cuda_texture,%.4f,%.3f,%g\n", H, W, K, t_tex, t_seq / t_tex, e_tex);
    std::printf("  regrid %dx%d -> %dx%d float4: cpu_seq %.2f ms | omp %.2f ms | cuda_global %.3f ms | "
                "cuda_texture %.3f ms (max err %.2g, 8-bit hw interpolation)\n",
                H, W, Ht, Wt, t_seq, t_omp, t_glob, t_tex, e_tex);
    cudaDestroyTextureObject(tex); cudaFreeArray(arr); cudaFree(dsrc); cudaFree(ddst);
    cudaEventDestroy(a); cudaEventDestroy(b);
}

int main(int argc, char** argv) {
    std::string mode = "all", outdir = ".", csr_path;
    bool quick = false;
    for (int a = 1; a < argc; ++a) {
        std::string k = argv[a];
        if (k == "--mode" && a + 1 < argc) mode = argv[++a];
        else if (k == "--outdir" && a + 1 < argc) outdir = argv[++a];
        else if (k == "--csr" && a + 1 < argc) csr_path = argv[++a];
        else if (k == "--quick") quick = true;
        else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; }
    }
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    std::printf("GPU: %s | %d SMs | %.1f GB | copy engines: %d | CPU threads: %d\n", p.name,
                p.multiProcessorCount, p.totalGlobalMem / 1e9, p.asyncEngineCount, omp_get_max_threads());
    { FILE* fi = std::fopen((outdir + "/gpu_info.txt").c_str(), "w");
      if (fi) { std::fprintf(fi, "%s\nSMs %d\nmemory_GB %.1f\ncopy_engines %d\ncpu_threads %d\n", p.name,
                             p.multiProcessorCount, p.totalGlobalMem / 1e9, p.asyncEngineCount, omp_get_max_threads());
                std::fclose(fi); } }

    if (mode == "all" || mode == "spmm") {
        FILE* fo = std::fopen((outdir + "/cuda_spmm.csv").c_str(), "w");
        std::fprintf(fo, "graph,nodes,edges,features,impl,time_ms,gflops,max_err,speedup_vs_seq\n");
        std::vector<int> Fs = {4, 32, 64};
        if (!csr_path.empty()) {
            CSR g;
            if (load_csr(csr_path, g)) {
                std::printf("[spmm] real ocean graph from %s\n", csr_path.c_str());
                bench_spmm(fo, g, "ocean_real", Fs, quick);
            } else std::printf("could not read %s, skipping real graph\n", csr_path.c_str());
        }
        std::vector<int> sizes = quick ? std::vector<int>{10000, 250000}
                                       : std::vector<int>{10000, 100000, 1000000, 4000000};
        for (int n : sizes) {
            CSR g = make_grid_graph(n, 7);
            std::printf("[spmm] synthetic ocean grid graph\n");
            bench_spmm(fo, g, "synthetic_grid", Fs, quick);
        }
        std::fclose(fo);
    }
    if (mode == "all" || mode == "streams") {
        FILE* fo = std::fopen((outdir + "/cuda_streams.csv").c_str(), "w");
        std::fprintf(fo, "method,streams,nodes,features,days,total_ms,speedup_vs_sync\n");
        CSR g = make_grid_graph(quick ? 250000 : 1000000, 11);
        std::printf("[streams]\n");
        bench_streams(fo, g, 16, quick ? 8 : 16);  // 64 MB per daily batch
        std::fclose(fo);
    }
    if (mode == "all" || mode == "regrid") {
        FILE* fo = std::fopen((outdir + "/cuda_regrid.csv").c_str(), "w");
        std::fprintf(fo, "src_h,src_w,upsample,impl,time_ms,speedup_vs_seq,max_err\n");
        std::printf("[regrid]\n");
        bench_regrid(fo, 256, 256, 6);
        bench_regrid(fo, quick ? 512 : 1024, quick ? 512 : 1024, 4);
        std::fclose(fo);
    }
    std::printf("done. CSVs in %s\n", outdir.c_str());
    return 0;
}
