/*
 * Copyright (c) 2026      NVIDIA Corporation. All rights reserved.
 * $COPYRIGHT$
 * $HEADER$
 * SPDX-License-Identifier: BSD-3-Clause-Open-MPI
 */
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <vector>

/* Keep numerical checks active in release builds too. */
#define CHECK(condition) do { \
    if (!(condition)) { \
        std::fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #condition); \
        std::abort(); \
    } \
} while (0)

/* Execute the real kernel bodies sequentially to check numerical indexing on a
 * CPU. This is not a GPU, memory-ordering, barrier or CUDA-stream simulation. */
#define __global__
#define __device__
#define __shared__ static
struct index3 { unsigned int x; };
static index3 blockIdx, threadIdx, blockDim;
static void __syncthreads() {} /* Threads visit each block in increasing index order. */
#include "../examples/jacobi_cuda_kernels.cu"

typedef void (*kernel_fn)(const double *, double *, int, int, double *, double *, double *, double *, const int *);

/* Include the rounded-up threads of the last block so bounds guards are tested. */
static void launch(kernel_fn function, unsigned int work, const double *in, double *out,
                    int nx, int ny, double *n, double *s, double *w, double *e, const int *error)
{
    blockDim.x = 256;
    for (blockIdx.x = 0; blockIdx.x < (work + 255) / 256; ++blockIdx.x) {
        for (threadIdx.x = 0; threadIdx.x < blockDim.x; ++threadIdx.x) {
            function(in, out, nx, ny, n, s, w, e, error);
        }
    }
}

/* Compare every updated cell with an independent full-grid serial stencil.
 * Nonuniform halo values distinguish faces and corners, including thin tiles. */
static void check_tile(int nx, int ny)
{
    const double guard = -9999.0;
    std::vector<double> a((size_t) nx * ny), b(a.size(), guard), expected(a.size());
    std::vector<double> n(nx + 2, guard), s(nx + 2, guard), w(ny + 2, guard), e(ny + 2, guard);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = 1.0 + 0.01 * (i % 101);
    }
    int error = 0;
    launch(jacobi_pack, std::max(nx, ny), a.data(), b.data(), nx, ny,
           n.data() + 1, s.data() + 1, w.data() + 1, e.data() + 1, &error);
    for (int x = 0; x < nx; ++x) {
        CHECK(n[x + 1] == a[x]);
        CHECK(s[x + 1] == a[(size_t) (ny - 1) * nx + x]);
        n[x + 1] = 3.0 + 0.1 * x;
        s[x + 1] = 7.0 + 0.2 * x;
    }
    for (int y = 0; y < ny; ++y) {
        CHECK(w[y + 1] == a[(size_t) y * nx]);
        CHECK(e[y + 1] == a[(size_t) y * nx + nx - 1]);
        w[y + 1] = 11.0 + 0.3 * y;
        e[y + 1] = 17.0 + 0.4 * y;
    }
    CHECK(guard == n.front() && guard == n.back() && guard == s.front() && guard == s.back());
    CHECK(guard == w.front() && guard == w.back() && guard == e.front() && guard == e.back());
    const unsigned int interior = nx > 2 && ny > 2 ? (nx - 2) * (ny - 2) : 0;
    const unsigned int boundary = (unsigned int) a.size() - interior;
    for (int step = 0; step < 5; ++step) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                size_t i = (size_t) y * nx + x;
                double sum = 0 == y ? n[x + 1] : a[i - nx];
                sum += y + 1 == ny ? s[x + 1] : a[i + nx];
                sum += 0 == x ? w[y + 1] : a[i - 1];
                sum += x + 1 == nx ? e[y + 1] : a[i + 1];
                expected[i] = sum / 4.0;
            }
        }
        launch(jacobi_interior, interior, a.data(), b.data(), nx, ny,
               n.data() + 1, s.data() + 1, w.data() + 1, e.data() + 1, &error);
        /* Interior work must not write a boundary before its halo wait. */
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                if (0 == x || 0 == y || nx - 1 == x || ny - 1 == y) {
                    CHECK(guard == b[(size_t) y * nx + x]);
                }
            }
        }
        launch(jacobi_boundary, boundary, a.data(), b.data(), nx, ny,
               n.data() + 1, s.data() + 1, w.data() + 1, e.data() + 1, &error);
        for (size_t i = 0; i < b.size(); ++i) {
            CHECK(std::isfinite(b[i]) && std::fabs(b[i] - expected[i]) <= 1.e-12);
        }
        a.swap(b);
        std::fill(b.begin(), b.end(), guard);
    }
    error = 1;
    launch(jacobi_interior, interior, a.data(), b.data(), nx, ny,
           n.data() + 1, s.data() + 1, w.data() + 1, e.data() + 1, &error);
    launch(jacobi_boundary, boundary, a.data(), b.data(), nx, ny,
           n.data() + 1, s.data() + 1, w.data() + 1, e.data() + 1, &error);
    CHECK(std::all_of(b.begin(), b.end(), [guard](double value) { return guard == value; }));
}

/* Exercise empty interiors, thin tiles, corners and partial CUDA blocks. */
int main()
{
    const int sizes[] = {1, 2, 3, 7, 17, 255, 257};
    for (int nx : sizes) {
        for (int ny : sizes) {
            check_tile(nx, ny);
        }
    }
    puts("CUDA kernel arithmetic/indexing on CPU: 49 shapes PASS (not GPU execution)");
    return 0;
}
