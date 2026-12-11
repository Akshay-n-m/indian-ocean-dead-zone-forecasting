// =============================================================================
//  preprocess_omp.cpp  -  Multi-core CPU preprocessing with OpenMP
//
//  For every day of satellite/reanalysis data this runs the four host-side
//  stages of the pipeline (Stage 1 of the architecture):
//
//    S1 mask    : land + cloud masking (clouds are simulated - the reanalysis
//                 has none - to reproduce the irregular workload of optical
//                 satellite data during the monsoon)
//    S2 regrid  : bilinear upsampling x K of 6 fields, renormalising weights
//                 around masked pixels (branch-heavy, irregular cost per row)
//    S3 pack    : float4 packing [Chl, SST, Depth, O2] per ocean node, with
//                 temporal gap filling from the previous day
//    S4 csr     : directed, current-weighted graph in CSR (count -> scan -> fill)
//
//  Each stage is timed sequentially and with OpenMP using static, dynamic and
//  guided scheduling for a list of thread counts -> results/omp_scaling.csv.
//  Outputs of every parallel run are checksummed against the sequential run.
//
//  Usage:
//    ./preprocess_omp --input grid_raw.bin --upsample 6 --days 365
//                     --threads 1,2,4,8,16,24 --out omp_scaling.csv --csr-out graph.csr
//    ./preprocess_omp --synthetic 1024 1024 --upsample 2 --days 20 ...
// =============================================================================
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

struct Float4 { float x, y, z, w; };  // [Chl, SST, Depth, O2]  (matches CUDA float4)

struct Fields {
    int T = 0, H = 0, W = 0;
    std::vector<float> chl, sst, o2, u, v;  // T*H*W, NaN = land
    std::vector<float> depth;               // H*W,   NaN = land
    size_t idx(int t, int i, int j) const { return (size_t)t * H * W + (size_t)i * W + j; }
};

// ---------------------------------------------------------------- input ------
static bool load_raw(const std::string& path, Fields& f, int max_days) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); return false; }
    int32_t hdr[3];
    in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    int T = hdr[0], H = hdr[1], W = hdr[2];
    size_t plane = (size_t)H * W, cube = (size_t)T * plane;
    std::vector<float> chl(cube), sst(cube), o2(cube), dep(plane), u(cube), v(cube);
    in.read(reinterpret_cast<char*>(chl.data()), cube * 4);
    in.read(reinterpret_cast<char*>(sst.data()), cube * 4);
    in.read(reinterpret_cast<char*>(o2.data()), cube * 4);
    in.read(reinterpret_cast<char*>(dep.data()), plane * 4);
    in.read(reinterpret_cast<char*>(u.data()), cube * 4);
    in.read(reinterpret_cast<char*>(v.data()), cube * 4);
    if (!in) { std::fprintf(stderr, "file %s is truncated\n", path.c_str()); return false; }
    int D = std::min(T, max_days);
    size_t keep = (size_t)D * plane;
    f.T = D; f.H = H; f.W = W;
    f.chl.assign(chl.begin(), chl.begin() + keep);
    f.sst.assign(sst.begin(), sst.begin() + keep);
    f.o2.assign(o2.begin(), o2.begin() + keep);
    f.u.assign(u.begin(), u.begin() + keep);
    f.v.assign(v.begin(), v.begin() + keep);
    f.depth = dep;
    return true;
}

static void make_synthetic(Fields& f, int H, int W, int T) {
    f.T = T; f.H = H; f.W = W;
    size_t plane = (size_t)H * W, cube = (size_t)T * plane;
    f.depth.assign(plane, NAN);
    f.chl.assign(cube, NAN); f.sst.assign(cube, NAN); f.o2.assign(cube, NAN);
    f.u.assign(cube, NAN); f.v.assign(cube, NAN);
    for (int i = 0; i < H; ++i)
        for (int j = 0; j < W; ++j) {
            // diagonal coastline: land in the east, widening towards the north
            float coast = 0.85f * W - 0.3f * W * (float)i / H;
            float dist = (coast - j) / (float)W;
            if (dist > 0.0f) f.depth[(size_t)i * W + j] = 10.0f + 3000.0f * dist;
        }
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < H; ++i)
            for (int j = 0; j < W; ++j) {
                if (std::isnan(f.depth[(size_t)i * W + j])) continue;
                size_t k = f.idx(t, i, j);
                float s = std::sin(0.05f * i + 0.07f * j + 0.1f * t);
                f.chl[k] = 0.5f + 0.4f * s;
                f.sst[k] = 28.0f + s;
                f.o2[k] = 120.0f + 60.0f * s;
                f.u[k] = 0.1f * std::cos(0.03f * i + 0.02f * t);
                f.v[k] = -0.2f + 0.1f * std::sin(0.04f * j);
            }
}

// ----------------------------------------------------- simulated clouds ------
static inline float hash01(int x, int y, int t) {
    uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u + (uint32_t)t * 2147483647u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return (float)((h ^ (h >> 16)) & 0xFFFFFF) / (float)0xFFFFFF;
}
// smooth value noise -> clustered, irregular cloud fields
static inline float cloud_noise(float x, float y, int t) {
    int x0 = (int)std::floor(x), y0 = (int)std::floor(y);
    float fx = x - x0, fy = y - y0;
    fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy);
    float a = hash01(x0, y0, t), b = hash01(x0 + 1, y0, t);
    float c = hash01(x0, y0 + 1, t), d = hash01(x0 + 1, y0 + 1, t);
    return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy;
}

// ------------------------------------------------------------ pipeline -------
struct Work {
    int K = 1, Ht = 0, Wt = 0, N = 0;
    float cloud_frac = 0.3f;
    std::vector<uint8_t> valid;               // H*W source validity for current day
    std::vector<float> rg[6];                 // regridded fields (Ht*Wt)
    std::vector<int> node_of;                 // Ht*Wt -> node id or -1
    std::vector<int> node_y, node_x;
    std::vector<Float4> packed;               // N, persists across days (gap fill)
    std::vector<float> nu, nv;                // node currents, persist across days
    std::vector<int> row_ptr, col_ind;
    std::vector<float> val;
    std::vector<int> deg;
};

static const int NB = 256;  // nodes per scheduling block
static inline int nblk(const Work& w) { return (w.N + NB - 1) / NB; }

static void setup(const Fields& f, Work& w, int K) {
    w.K = K; w.Ht = f.H * K; w.Wt = f.W * K;
    for (auto& r : w.rg) r.assign((size_t)w.Ht * w.Wt, NAN);
    w.valid.assign((size_t)f.H * f.W, 0);
    w.node_of.assign((size_t)w.Ht * w.Wt, -1);
    w.node_y.clear(); w.node_x.clear();
    for (int y = 0; y < w.Ht; ++y)
        for (int x = 0; x < w.Wt; ++x) {
            int i = std::min(f.H - 1, y / K), j = std::min(f.W - 1, x / K);
            if (!std::isnan(f.depth[(size_t)i * f.W + j])) {
                w.node_of[(size_t)y * w.Wt + x] = (int)w.node_y.size();
                w.node_y.push_back(y); w.node_x.push_back(x);
            }
        }
    w.N = (int)w.node_y.size();
    w.packed.assign(w.N, Float4{NAN, NAN, NAN, NAN});
    w.nu.assign(w.N, 0.0f); w.nv.assign(w.N, 0.0f);
    w.deg.assign(w.N, 0);
    w.row_ptr.assign(w.N + 1, 0);
}

// S1: land + cloud mask (parallel over rows)
static void stage_mask(const Fields& f, Work& w, int t, bool par) {
    const float thr = 1.0f - w.cloud_frac;
#pragma omp parallel for schedule(runtime) if (par)
    for (int i = 0; i < f.H; ++i)
        for (int j = 0; j < f.W; ++j) {
            size_t p = (size_t)i * f.W + j;
            bool ocean = !std::isnan(f.depth[p]) && !std::isnan(f.chl[f.idx(t, i, j)]);
            bool cloud = w.cloud_frac > 0 &&
                         0.6f * cloud_noise(j / 6.0f, i / 6.0f, t) + 0.4f * cloud_noise(j / 2.0f, i / 2.0f, t + 999) > thr;
            w.valid[p] = (ocean && !cloud) ? 1 : 0;
        }
}

// S2: bilinear regrid x K with mask-aware weight renormalisation
static void stage_regrid(const Fields& f, Work& w, int t, bool par) {
    const float* src[6] = {&f.chl[f.idx(t, 0, 0)], &f.sst[f.idx(t, 0, 0)], &f.o2[f.idx(t, 0, 0)],
                           f.depth.data(), &f.u[f.idx(t, 0, 0)], &f.v[f.idx(t, 0, 0)]};
    const float invK = 1.0f / w.K;
#pragma omp parallel for schedule(runtime) if (par)
    for (int y = 0; y < w.Ht; ++y) {
        float sy = std::min(std::max((y + 0.5f) * invK - 0.5f, 0.0f), (float)(f.H - 1));
        int i0 = (int)sy, i1 = std::min(i0 + 1, f.H - 1);
        float fy = sy - i0;
        for (int x = 0; x < w.Wt; ++x) {
            size_t q = (size_t)y * w.Wt + x;
            if (w.node_of[q] < 0) continue;                      // land: no work
            float sx = std::min(std::max((x + 0.5f) * invK - 0.5f, 0.0f), (float)(f.W - 1));
            int j0 = (int)sx, j1 = std::min(j0 + 1, f.W - 1);
            float fx = sx - j0;
            int   pi[4] = {i0, i0, i1, i1}, pj[4] = {j0, j1, j0, j1};
            float wt[4] = {(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx};
            float acc[6] = {0, 0, 0, 0, 0, 0}, wsum = 0;
            for (int k = 0; k < 4; ++k) {
                size_t p = (size_t)pi[k] * f.W + pj[k];
                if (!w.valid[p]) continue;                       // masked neighbour
                wsum += wt[k];
                for (int c = 0; c < 6; ++c) acc[c] += wt[k] * src[c][p];
            }
            if (wsum < 1e-6f) {
                for (int c = 0; c < 6; ++c) w.rg[c][q] = NAN;
            } else {
                float inv = 1.0f / wsum;
                for (int c = 0; c < 6; ++c) w.rg[c][q] = acc[c] * inv;
            }
        }
    }
}

// S3: float4 packing per node + temporal gap filling
static void stage_pack(Work& w, bool par) {
#pragma omp parallel for schedule(runtime) if (par)
    for (int b = 0; b < nblk(w); ++b)
    for (int n = b * NB; n < std::min(w.N, (b + 1) * NB); ++n) {
        size_t q = (size_t)w.node_y[n] * w.Wt + w.node_x[n];
        if (std::isnan(w.rg[0][q])) continue;                    // cloudy: keep yesterday
        w.packed[n] = Float4{w.rg[0][q], w.rg[1][q], w.rg[3][q], w.rg[2][q]};
        w.nu[n] = w.rg[4][q];
        w.nv[n] = w.rg[5][q];
    }
}

static const int DY[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
static const int DX[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
static const float SELF_W = 0.1f;

static inline float flow_to(const Work& w, int m, int dy, int dx) {
    // neighbour m sits at (+dy,+dx) from the node; direction m -> node is (-dx,-dy)
    float len = std::sqrt((float)(dy * dy + dx * dx));
    return w.nu[m] * (-dx / len) + w.nv[m] * (-dy / len);
}

// S4: directed current-weighted CSR (count -> exclusive scan -> fill + normalise)
static void stage_csr(Work& w, bool par) {
#pragma omp parallel for schedule(runtime) if (par)
    for (int b = 0; b < nblk(w); ++b)
    for (int n = b * NB; n < std::min(w.N, (b + 1) * NB); ++n) {
        int c = 1;  // self loop
        for (int k = 0; k < 8; ++k) {
            int y = w.node_y[n] + DY[k], x = w.node_x[n] + DX[k];
            if (y < 0 || y >= w.Ht || x < 0 || x >= w.Wt) continue;
            int m = w.node_of[(size_t)y * w.Wt + x];
            if (m >= 0 && flow_to(w, m, DY[k], DX[k]) > 0.0f) ++c;
        }
        w.deg[n] = c;
    }
    // exclusive scan: the serial fraction of this stage (Amdahl)
    w.row_ptr[0] = 0;
    for (int n = 0; n < w.N; ++n) w.row_ptr[n + 1] = w.row_ptr[n] + w.deg[n];
    size_t nnz = (size_t)w.row_ptr[w.N];
    if (w.col_ind.size() < nnz) { w.col_ind.resize(nnz); w.val.resize(nnz); }
#pragma omp parallel for schedule(runtime) if (par)
    for (int b = 0; b < nblk(w); ++b)
    for (int n = b * NB; n < std::min(w.N, (b + 1) * NB); ++n) {
        int p = w.row_ptr[n];
        float sum = SELF_W;
        // neighbours in increasing node order: rows above, own row, rows below
        for (int k = 0; k < 4; ++k) {
            int y = w.node_y[n] + DY[k], x = w.node_x[n] + DX[k];
            if (y < 0 || y >= w.Ht || x < 0 || x >= w.Wt) continue;
            int m = w.node_of[(size_t)y * w.Wt + x];
            float fl = m >= 0 ? flow_to(w, m, DY[k], DX[k]) : 0.0f;
            if (fl > 0.0f) { w.col_ind[p] = m; w.val[p] = fl; sum += fl; ++p; }
        }
        w.col_ind[p] = n; w.val[p] = SELF_W; ++p;
        for (int k = 4; k < 8; ++k) {
            int y = w.node_y[n] + DY[k], x = w.node_x[n] + DX[k];
            if (y < 0 || y >= w.Ht || x < 0 || x >= w.Wt) continue;
            int m = w.node_of[(size_t)y * w.Wt + x];
            float fl = m >= 0 ? flow_to(w, m, DY[k], DX[k]) : 0.0f;
            if (fl > 0.0f) { w.col_ind[p] = m; w.val[p] = fl; sum += fl; ++p; }
        }
        float inv = 1.0f / sum;
        for (int q = w.row_ptr[n]; q < p; ++q) w.val[q] *= inv;
    }
}

struct StageTimes { double t[4] = {0, 0, 0, 0}; };

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

static StageTimes run_pipeline(const Fields& f, Work& w, bool par) {
    StageTimes st;
    std::fill(w.packed.begin(), w.packed.end(), Float4{NAN, NAN, NAN, NAN});
    std::fill(w.nu.begin(), w.nu.end(), 0.0f);
    std::fill(w.nv.begin(), w.nv.end(), 0.0f);
    for (int t = 0; t < f.T; ++t) {
        double a = now_ms(); stage_mask(f, w, t, par);
        double b = now_ms(); stage_regrid(f, w, t, par);
        double c = now_ms(); stage_pack(w, par);
        double d = now_ms(); stage_csr(w, par);
        double e = now_ms();
        st.t[0] += b - a; st.t[1] += c - b; st.t[2] += d - c; st.t[3] += e - d;
    }
    return st;
}

static double checksum(const Work& w) {
    double s = 0;
    for (const auto& p : w.packed)
        if (!std::isnan(p.x)) s += p.x + 0.01 * p.y + 1e-4 * p.z + 1e-3 * p.w;
    for (int q = 0; q < w.row_ptr[w.N]; ++q) s += 1e-3 * w.val[q] * (1 + (w.col_ind[q] % 97));
    return s;
}

static void write_csr(const Work& w, const std::string& path) {
    std::ofstream o(path, std::ios::binary);
    int32_t N = w.N, nnz = w.row_ptr[w.N];
    o.write(reinterpret_cast<const char*>(&N), 4);
    o.write(reinterpret_cast<const char*>(&nnz), 4);
    o.write(reinterpret_cast<const char*>(w.row_ptr.data()), 4 * (size_t)(N + 1));
    o.write(reinterpret_cast<const char*>(w.col_ind.data()), 4 * (size_t)nnz);
    o.write(reinterpret_cast<const char*>(w.val.data()), 4 * (size_t)nnz);
    std::printf("wrote CSR graph: %d nodes, %d edges -> %s\n", N, nnz, path.c_str());
}

static std::vector<int> parse_list(const std::string& s) {
    std::vector<int> v; std::stringstream ss(s); std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) v.push_back(std::atoi(tok.c_str()));
    return v;
}

int main(int argc, char** argv) {
    std::string input, out = "omp_scaling.csv", csr_out, label = "real";
    int K = 6, days = 365, sH = 0, sW = 0;
    float cloud = 0.3f;
    std::vector<int> threads = {1, 2, 4, 8, 16, 24};
    for (int a = 1; a < argc; ++a) {
        std::string k = argv[a];
        auto next = [&]() { return std::string(a + 1 < argc ? argv[++a] : ""); };
        if (k == "--input") input = next();
        else if (k == "--synthetic") { sH = std::atoi(next().c_str()); sW = std::atoi(next().c_str()); }
        else if (k == "--upsample") K = std::atoi(next().c_str());
        else if (k == "--days") days = std::atoi(next().c_str());
        else if (k == "--threads") threads = parse_list(next());
        else if (k == "--cloud") cloud = std::atof(next().c_str());
        else if (k == "--out") out = next();
        else if (k == "--csr-out") csr_out = next();
        else if (k == "--label") label = next();
        else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; }
    }
    Fields f;
    if (sH > 0) { make_synthetic(f, sH, sW, days); if (label == "real") label = "synthetic"; }
    else if (input.empty() || !load_raw(input, f, days)) {
        std::fprintf(stderr, "need --input grid_raw.bin or --synthetic H W\n"); return 1;
    }
    Work w; w.cloud_frac = cloud;
    setup(f, w, K);
    std::printf("grid %dx%d x%d days, upsample x%d -> %dx%d, %d ocean nodes, max threads %d\n",
                f.H, f.W, f.T, K, w.Ht, w.Wt, w.N, omp_get_max_threads());

    const char* names[4] = {"mask", "regrid", "pack", "csr"};
    FILE* fo = std::fopen(out.c_str(), "w");
    std::fprintf(fo, "dataset,stage,schedule,threads,time_ms,speedup,efficiency\n");

    run_pipeline(f, w, false);  // warm-up: page faults + caches, not timed
    StageTimes seq = run_pipeline(f, w, false);
    double ref = checksum(w);
    if (!csr_out.empty()) write_csr(w, csr_out);
    double seq_total = seq.t[0] + seq.t[1] + seq.t[2] + seq.t[3];
    for (int s = 0; s < 4; ++s)
        std::fprintf(fo, "%s,%s,sequential,1,%.3f,1.0,1.0\n", label.c_str(), names[s], seq.t[s]);
    std::fprintf(fo, "%s,total,sequential,1,%.3f,1.0,1.0\n", label.c_str(), seq_total);
    std::printf("%-10s %3s threads: total %9.1f ms  (mask %.0f, regrid %.0f, pack %.0f, csr %.0f)\n",
                "sequential", "1", seq_total, seq.t[0], seq.t[1], seq.t[2], seq.t[3]);

    struct Sch { const char* name; omp_sched_t kind; int chunk; };
    Sch schedules[3] = {{"static", omp_sched_static, 0}, {"dynamic", omp_sched_dynamic, 4},
                        {"guided", omp_sched_guided, 1}};
    bool all_ok = true;
    for (int th : threads) {
        omp_set_num_threads(th);
        for (auto& sc : schedules) {
            omp_set_schedule(sc.kind, sc.chunk);
            StageTimes st = run_pipeline(f, w, true);
            double cs = checksum(w);
            bool ok = std::fabs(cs - ref) <= 1e-6 * std::max(1.0, std::fabs(ref));
            all_ok &= ok;
            double tot = st.t[0] + st.t[1] + st.t[2] + st.t[3];
            for (int s = 0; s < 4; ++s)
                std::fprintf(fo, "%s,%s,%s,%d,%.3f,%.4f,%.4f\n", label.c_str(), names[s], sc.name, th,
                             st.t[s], seq.t[s] / st.t[s], seq.t[s] / st.t[s] / th);
            std::fprintf(fo, "%s,total,%s,%d,%.3f,%.4f,%.4f\n", label.c_str(), sc.name, th, tot,
                         seq_total / tot, seq_total / tot / th);
            std::printf("%-10s %3d threads: total %9.1f ms  speedup %5.2fx  %s\n", sc.name, th, tot,
                        seq_total / tot, ok ? "[output matches sequential]" : "[MISMATCH]");
        }
    }
    std::fclose(fo);
    std::printf("results -> %s  (%s)\n", out.c_str(), all_ok ? "all outputs verified" : "SOME OUTPUTS DIFFER");
    return all_ok ? 0 : 2;
}
