/*
 * Copyright (c) 2026      NVIDIA Corporation. All rights reserved.
 * $COPYRIGHT$
 * $HEADER$
 * SPDX-License-Identifier: BSD-3-Clause-Open-MPI
 */

/* Every schedule passes a device error word, including an immutable zero for
 * Traditional. MPI publishes an error before opening the gate a kernel waits
 * behind, so a plain load at kernel start observes it. Each thread issues that
 * load with its stencil operands and tests it only before storing: the check
 * never delays the work, and all threads of a warp share one cached access. */
static __device__ bool jacobi_failed(const int *error)
{
    return 0 != *error;
}

/* Pack all four faces into independent send buffers; never send from a grid
 * that a later iteration can overwrite while its communication is outstanding. */
extern "C" __global__ void jacobi_pack(const double *in, double *out, int nx, int ny,
                                      double *north, double *south, double *west,
                                      double *east, const int *error)
{
    (void) out;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (unsigned int) nx) {
        double n = in[i], s = in[(unsigned long long) (ny - 1) * nx + i];
        if (jacobi_failed(error)) {
            return;
        }
        north[i] = n;
        south[i] = s;
    }
    if (i < (unsigned int) ny) {
        double w = in[(unsigned long long) i * nx], e = in[(unsigned long long) i * nx + nx - 1];
        if (jacobi_failed(error)) {
            return;
        }
        west[i] = w;
        east[i] = e;
    }
}

/* Interior cells read only the local tile. The host omits this launch when
 * either dimension is at most two, identically for every schedule. */
extern "C" __global__ void jacobi_interior(const double *in, double *out, int nx, int ny,
                                          double *north, double *south, double *west,
                                          double *east, const int *error)
{
    (void) north; (void) south; (void) west; (void) east;
    unsigned int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= (unsigned int) (nx - 2) * (ny - 2)) {
        return;
    }
    int x = 1 + cell % (nx - 2), y = 1 + cell / (nx - 2);
    unsigned long long i = (unsigned long long) y * nx + x;
    double value = 0.25 * (in[i - nx] + in[i + nx] + in[i - 1] + in[i + 1]);
    if (jacobi_failed(error)) {
        return;
    }
    out[i] = value;
}

/* Enumerate only boundary cells, without duplicating corners or scanning the
 * interior. Width/height-one tiles still consume all four appropriate halos. */
extern "C" __global__ void jacobi_boundary(const double *in, double *out, int nx, int ny,
                                          double *north, double *south, double *west,
                                          double *east, const int *error)
{
    unsigned int cell = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int rows = (unsigned int) nx * (1 < ny ? 2 : 1);
    unsigned int sides = 1 < nx ? 2 : 1;
    unsigned int count = rows + (2 < ny ? (unsigned int) (ny - 2) * sides : 0);
    if (cell >= count) {
        return;
    }
    int x, y;
    if (cell < rows) {
        x = cell % nx;
        y = cell < (unsigned int) nx ? 0 : ny - 1;
    } else {
        unsigned int edge = cell - rows;
        x = 0 == edge % sides ? 0 : nx - 1;
        y = 1 + edge / sides;
    }
    unsigned long long i = (unsigned long long) y * nx + x;
    double n = 0 == y ? north[x] : in[i - nx];
    double s = ny - 1 == y ? south[x] : in[i + nx];
    double w = 0 == x ? west[y] : in[i - 1];
    double e = nx - 1 == x ? east[y] : in[i + 1];
    double value = 0.25 * (n + s + w + e);
    if (jacobi_failed(error)) {
        return;
    }
    out[i] = value;
}
