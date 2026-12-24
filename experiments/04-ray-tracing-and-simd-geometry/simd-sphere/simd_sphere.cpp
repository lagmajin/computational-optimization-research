// Sphere intersection micro-benchmark: data layout vs SIMD lane use.
//
// Isolated from the renderer: R rays against S spheres, all pairs tested.
// Layouts:
//   AoS    : Sphere { x, y, z, r } per sphere
//   SoA    : one array per component
//   AoSoA_W: blocks of W spheres, each block [x[W] y[W] z[W] r[W]]
// Loops:
//   scalar         : 1 ray x 1 sphere, AoS
//   simd4_<layout> : AVX2, 1 ray x 4 spheres (4 doubles)
//
// Ray-sphere test (no t needed): oc = o - c
//   b = dot(oc, d);  disc = b*b - (dot(oc, oc) - r*r);  hit = disc >= 0 && b <= 0
// (Any hit with t >= 0; b <= 0 means the centre is in front of the ray.)
//
// Build (MSVC, x64):
//   cl /O2 /arch:AVX2 /EHsc simd_sphere.cpp
// Run:
//   simd_sphere.exe [rays] [spheres] [repeats]

#include <immintrin.h>
#include <intrin.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

struct Sphere {
    double x, y, z, r;
};

struct SpheresSoA {
    std::vector<double> x, y, z, r;
};

constexpr int AW = 8;
template <int W>
struct SpheresAoSoA {
    // blocks: each block is [x[W] y[W] z[W] r[W]]
    std::vector<double> data;
    int blocks;
    double* base(int b) { return data.data() + size_t(b) * 4 * W; }
};

static inline bool hitScalar(const Sphere& s, double ox, double oy, double oz,
                             double dx, double dy, double dz) {
    double cx = ox - s.x, cy = oy - s.y, cz = oz - s.z;
    double b = cx * dx + cy * dy + cz * dz;
    double disc = b * b - (cx * cx + cy * cy + cz * cz - s.r * s.r);
    return disc >= 0.0 && b <= 0.0;
}

static inline __m256d hit4(__m256d ox, __m256d oy, __m256d oz,
                          __m256d dx, __m256d dy, __m256d dz,
                          __m256d cx, __m256d cy, __m256d cz, __m256d rr) {
    __m256d px = _mm256_sub_pd(ox, cx);
    __m256d py = _mm256_sub_pd(oy, cy);
    __m256d pz = _mm256_sub_pd(oz, cz);
    __m256d b = _mm256_add_pd(_mm256_mul_pd(px, dx),
                             _mm256_add_pd(_mm256_mul_pd(py, dy), _mm256_mul_pd(pz, dz)));
    __m256d d2 = _mm256_add_pd(_mm256_mul_pd(px, px),
                              _mm256_add_pd(_mm256_mul_pd(py, py), _mm256_mul_pd(pz, pz)));
    __m256d disc = _mm256_sub_pd(_mm256_mul_pd(b, b), _mm256_sub_pd(d2, rr));
    // disc >= 0 && b <= 0
    __m256d ok = _mm256_and_pd(_mm256_cmp_pd(disc, _mm256_setzero_pd(), _CMP_GE_OQ),
                              _mm256_cmp_pd(b, _mm256_setzero_pd(), _CMP_LE_OQ));
    return ok;
}

template <int W>
int countAoSoA(SpheresAoSoA<W>& s, double ox, double oy, double oz,
               double dx, double dy, double dz) {
    __m256d vox = _mm256_set1_pd(ox), voy = _mm256_set1_pd(oy), voz = _mm256_set1_pd(oz);
    __m256d vdx = _mm256_set1_pd(dx), vdy = _mm256_set1_pd(dy), vdz = _mm256_set1_pd(dz);
    int hits = 0;
    for (int b = 0; b < s.blocks; b++) {
        const double* p = s.base(b);
        for (int q = 0; q < W; q += 4) {
            __m256d cx = _mm256_loadu_pd(p + q);
            __m256d cy = _mm256_loadu_pd(p + W + q);
            __m256d cz = _mm256_loadu_pd(p + 2 * W + q);
            __m256d rr = _mm256_mul_pd(_mm256_loadu_pd(p + 3 * W + q), _mm256_loadu_pd(p + 3 * W + q));
            __m256d ok = hit4(vox, voy, voz, vdx, vdy, vdz, cx, cy, cz, rr);
            hits += _mm_popcnt_u32((unsigned)_mm256_movemask_pd(ok));
        }
    }
    return hits;
}

int countSoA(SpheresSoA& s, double ox, double oy, double oz,
             double dx, double dy, double dz) {
    __m256d vox = _mm256_set1_pd(ox), voy = _mm256_set1_pd(oy), voz = _mm256_set1_pd(oz);
    __m256d vdx = _mm256_set1_pd(dx), vdy = _mm256_set1_pd(dy), vdz = _mm256_set1_pd(dz);
    int hits = 0;
    int n = int(s.x.size());
    for (int i = 0; i + 4 <= n; i += 4) {
        __m256d cx = _mm256_loadu_pd(&s.x[i]);
        __m256d cy = _mm256_loadu_pd(&s.y[i]);
        __m256d cz = _mm256_loadu_pd(&s.z[i]);
        __m256d rr = _mm256_mul_pd(_mm256_loadu_pd(&s.r[i]), _mm256_loadu_pd(&s.r[i]));
        __m256d ok = hit4(vox, voy, voz, vdx, vdy, vdz, cx, cy, cz, rr);
        hits += _mm_popcnt_u32((unsigned)_mm256_movemask_pd(ok));
    }
    return hits;
}

// Leaf-access mode: one contiguous leaf of L spheres at a random base index.
int countSoARange(SpheresSoA& s, int base, int len, double ox, double oy, double oz,
                  double dx, double dy, double dz) {
    __m256d vox = _mm256_set1_pd(ox), voy = _mm256_set1_pd(oy), voz = _mm256_set1_pd(oz);
    __m256d vdx = _mm256_set1_pd(dx), vdy = _mm256_set1_pd(dy), vdz = _mm256_set1_pd(dz);
    int hits = 0;
    for (int i = base; i < base + len; i += 4) {
        __m256d cx = _mm256_loadu_pd(&s.x[i]);
        __m256d cy = _mm256_loadu_pd(&s.y[i]);
        __m256d cz = _mm256_loadu_pd(&s.z[i]);
        __m256d rr = _mm256_mul_pd(_mm256_loadu_pd(&s.r[i]), _mm256_loadu_pd(&s.r[i]));
        hits += _mm_popcnt_u32((unsigned)_mm256_movemask_pd(hit4(vox, voy, voz, vdx, vdy, vdz, cx, cy, cz, rr)));
    }
    return hits;
}

template <int W>
int countAoSoARange(SpheresAoSoA<W>& s, int base, int len, double ox, double oy, double oz,
                    double dx, double dy, double dz) {
    __m256d vox = _mm256_set1_pd(ox), voy = _mm256_set1_pd(oy), voz = _mm256_set1_pd(oz);
    __m256d vdx = _mm256_set1_pd(dx), vdy = _mm256_set1_pd(dy), vdz = _mm256_set1_pd(dz);
    int hits = 0;
    int q0 = base % W;
    const double* p = s.base(base / W);
    for (int q = q0; q < q0 + len; q += 4) {
        __m256d cx = _mm256_loadu_pd(p + q);
        __m256d cy = _mm256_loadu_pd(p + W + q);
        __m256d cz = _mm256_loadu_pd(p + 2 * W + q);
        __m256d rr = _mm256_mul_pd(_mm256_loadu_pd(p + 3 * W + q), _mm256_loadu_pd(p + 3 * W + q));
        hits += _mm_popcnt_u32((unsigned)_mm256_movemask_pd(hit4(vox, voy, voz, vdx, vdy, vdz, cx, cy, cz, rr)));
    }
    return hits;
}

// Ray packet: 4 rays x 1 sphere, rays in SoA.
int countRays4(const double* ox, const double* oy, const double* oz,
               const double* dx, const double* dy, const double* dz,
               const Sphere& s) {
    __m256d vox = _mm256_loadu_pd(ox), voy = _mm256_loadu_pd(oy), voz = _mm256_loadu_pd(oz);
    __m256d vdx = _mm256_loadu_pd(dx), vdy = _mm256_loadu_pd(dy), vdz = _mm256_loadu_pd(dz);
    __m256d cx = _mm256_set1_pd(s.x), cy = _mm256_set1_pd(s.y), cz = _mm256_set1_pd(s.z);
    __m256d rr = _mm256_set1_pd(s.r * s.r);
    __m256d ok = hit4(vox, voy, voz, vdx, vdy, vdz, cx, cy, cz, rr);
    return _mm_popcnt_u32((unsigned)_mm256_movemask_pd(ok));
}

int main(int argc, char** argv) {    int R = argc > 1 ? atoi(argv[1]) : 20000;
    int S = argc > 2 ? atoi(argv[2]) : 512;
    int reps = argc > 3 ? atoi(argv[3]) : 5;

    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> pos(-10.0, 10.0);
    std::uniform_real_distribution<double> rad(0.05, 1.0);
    std::uniform_real_distribution<double> dir(-1.0, 1.0);

    std::vector<Sphere> aos(S);
    SpheresSoA soa;
    soa.x.resize(S); soa.y.resize(S); soa.z.resize(S); soa.r.resize(S);
    SpheresAoSoA<AW> aosoa;
    aosoa.blocks = (S + AW - 1) / AW;
    aosoa.data.assign(size_t(aosoa.blocks) * 4 * AW, 0.0);

    for (int i = 0; i < S; i++) {
        Sphere s{pos(rng), pos(rng), pos(rng), rad(rng)};
        aos[i] = s;
        soa.x[i] = s.x; soa.y[i] = s.y; soa.z[i] = s.z; soa.r[i] = s.r;
        int b = i / AW, q = i % AW;
        double* p = aosoa.base(b);
        p[q] = s.x; p[AW + q] = s.y; p[2 * AW + q] = s.z; p[3 * AW + q] = s.r;
    }
    // pad the last block by repeating the last sphere
    for (int i = S; i < aosoa.blocks * AW; i++) {
        int b = i / AW, q = i % AW;
        double* p = aosoa.base(b);
        p[q] = aos[S - 1].x; p[AW + q] = aos[S - 1].y;
        p[2 * AW + q] = aos[S - 1].z; p[3 * AW + q] = aos[S - 1].r;
    }

    std::vector<double> oxs(R), oys(R), ozs(R), dxs(R), dys(R), dzs(R);
    for (int i = 0; i < R; i++) {
        oxs[i] = pos(rng); oys[i] = pos(rng); ozs[i] = pos(rng);
        double dx = dir(rng), dy = dir(rng), dz = dir(rng);
        double inv = 1.0 / std::sqrt(dx * dx + dy * dy + dz * dz);
        dxs[i] = dx * inv; dys[i] = dy * inv; dzs[i] = dz * inv;
    }

    auto run = [&](auto fn) {
        double best = 1e300;
        long long hits = 0;
        for (int rep = 0; rep < reps; rep++) {
            auto t0 = std::chrono::steady_clock::now();
            hits = 0;
            for (int i = 0; i < R; i++) hits += fn(i);
            double dt = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
            if (dt < best) best = dt;
        }
        return std::pair<double, long long>(best, hits);
    };

    auto scalar = run([&](int i) {
        int h = 0;
        for (int j = 0; j < S; j++) h += hitScalar(aos[j], oxs[i], oys[i], ozs[i], dxs[i], dys[i], dzs[i]);
        return h;
    });
    auto simdSoA = run([&](int i) { return countSoA(soa, oxs[i], oys[i], ozs[i], dxs[i], dys[i], dzs[i]); });
    auto simdAoSoA = run([&](int i) { return countAoSoA<AW>(aosoa, oxs[i], oys[i], ozs[i], dxs[i], dys[i], dzs[i]); });
    auto packet = [&]() {
        double best = 1e300;
        long long hits = 0;
        for (int rep = 0; rep < reps; rep++) {
            auto t0 = std::chrono::steady_clock::now();
            hits = 0;
            for (int i = 0; i + 4 <= R; i += 4)
                for (int j = 0; j < S; j++)
                    hits += countRays4(&oxs[i], &oys[i], &ozs[i], &dxs[i], &dys[i], &dzs[i], aos[j]);
            double dt = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
            if (dt < best) best = dt;
        }
        return std::pair<double, long long>(best, hits);
    }();

    double pairs = double(R) * S;
    printf("rays=%d spheres=%d repeats=%d\n", R, S, reps);
    printf("| variant | ms | ns/pair | hits |\n");
    printf("|---|---:|---:|---:|\n");
    printf("| scalar AoS | %.3f | %.3f | %lld |\n", scalar.first, scalar.first * 1e6 / pairs, scalar.second);
    printf("| AVX2 SoA (4 spheres) | %.3f | %.3f | %lld |\n", simdSoA.first, simdSoA.first * 1e6 / pairs, simdSoA.second);
    printf("| AVX2 AoSoA%d (4 spheres) | %.3f | %.3f | %lld |\n", AW, simdAoSoA.first, simdAoSoA.first * 1e6 / pairs, simdAoSoA.second);
    printf("| AVX2 4 rays x 1 sphere (ray SoA) | %.3f | %.3f | %lld |\n", packet.first, packet.first * 1e6 / pairs, packet.second);
    bool same = scalar.second == simdSoA.second && scalar.second == simdAoSoA.second;
    printf("hit counts agree: %s\n", same ? "yes" : "NO");
    if (!same) return 1;

    if (argc > 4 && std::string(argv[4]) == "leaf") {
        const int L = 8;
        int leaves = S / L;
        std::vector<int> bases(R);
        for (int i = 0; i < R; i++) bases[i] = int(rng() % leaves) * L;
        auto runLeaf = [&](auto fn) {
            double best = 1e300;
            long long hits = 0;
            for (int rep = 0; rep < reps; rep++) {
                auto t0 = std::chrono::steady_clock::now();
                hits = 0;
                for (int i = 0; i < R; i++) hits += fn(bases[i], i);
                double dt = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0).count();
                if (dt < best) best = dt;
            }
            return std::pair<double, long long>(best, hits);
        };
        auto ls = runLeaf([&](int b, int i) {
            int h = 0;
            for (int q = 0; q < L; q++)
                h += hitScalar(aos[b + q], oxs[i], oys[i], ozs[i], dxs[i], dys[i], dzs[i]);
            return h;
        });
        auto lv = runLeaf([&](int b, int i) {
            return countSoARange(soa, b, L, oxs[i], oys[i], ozs[i], dxs[i], dys[i], dzs[i]);
        });
        auto la = runLeaf([&](int b, int i) {
            return countAoSoARange<AW>(aosoa, b, L, oxs[i], oys[i], ozs[i], dxs[i], dys[i], dzs[i]);
        });
        double leafPairs = double(R) * L;
        printf("\nleaf mode: L=%d rays=%d spheres=%d repeats=%d\n", L, R, S, reps);
        printf("| variant | ms | ns/pair | hits |\n");
        printf("|---|---:|---:|---:|\n");
        printf("| scalar AoS | %.3f | %.3f | %lld |\n", ls.first, ls.first * 1e6 / leafPairs, ls.second);
        printf("| AVX2 SoA | %.3f | %.3f | %lld |\n", lv.first, lv.first * 1e6 / leafPairs, lv.second);
        printf("| AVX2 AoSoA%d | %.3f | %.3f | %lld |\n", AW, la.first, la.first * 1e6 / leafPairs, la.second);
        bool leafSame = ls.second == lv.second && ls.second == la.second;
        printf("leaf hit counts agree: %s\n", leafSame ? "yes" : "NO");
        if (!leafSame) return 1;
    }
    return 0;
}
