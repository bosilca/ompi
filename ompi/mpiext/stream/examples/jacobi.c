/*
 * Copyright (c) 2026      NVIDIA Corporation. All rights reserved.
 * $COPYRIGHT$
 * $HEADER$
 * SPDX-License-Identifier: BSD-3-Clause-Open-MPI
 */

#include <mpi.h>
#include <mpi-ext.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Allow direct compilation against the prototype's standalone library. */
#if !defined(OMPI_HAVE_MPI_EXT_STREAM) || !OMPI_HAVE_MPI_EXT_STREAM
#include "ompi/mpiext/stream/c/mpiext_stream_c.h"
#endif

#ifndef JACOBI_HAVE_CUDA
#define JACOBI_HAVE_CUDA 0
#endif

enum { NORTH, SOUTH, WEST, EAST, DIRECTIONS };
enum { PACK, INTERIOR, BOUNDARY };
enum { REQUESTS, IFENCE, TRADITIONAL, ALL_CASES };
static const int opposite[DIRECTIONS] = {SOUTH, NORTH, EAST, WEST};
/* Each step submits its receives, then its sends, back to back with nothing
 * else on the stream in between: all but the first of each share its stream
 * position. --no-contiguous gives every operation its own marker. */
static uint64_t contiguous = MPIX_STREAM_OPS_CONTIGUOUS;

struct phase {
    MPIX_Stream stream;
#if JACOBI_HAVE_CUDA
    struct jacobi_cuda *cuda;
#endif
    int nx, ny;
    const double *in;
    double *out;
    double *send[DIRECTIONS], *recv[DIRECTIONS];
};

#define CHECK(call) do { \
    int check_error = (call); \
    if (MPI_SUCCESS != check_error) { \
        fprintf(stderr, "%s:%d: %s returned %d\n", __FILE__, __LINE__, #call, check_error); \
        MPI_Abort(MPI_COMM_WORLD, check_error); \
        abort(); \
    } \
} while (0)

#if JACOBI_HAVE_CUDA
#include "jacobi_cuda.h"
#endif

/* Reject malformed sizes before allocating buffers or submitting work. */
static int parse_size(const char *text, int minimum)
{
    char *end;
    errno = 0;
    long value = strtol(text, &end, 10);
    if (0 != errno || '\0' == *text || '\0' != *end || minimum > value || INT_MAX < value) {
        fprintf(stderr, "Invalid dimension/iteration count: %s\n", text);
        MPI_Abort(MPI_COMM_WORLD, MPI_ERR_ARG);
        abort();
    }
    return (int) value;
}

/* Zero-filled halos also supply the fixed exterior values at PROC_NULL peers. */
static double *allocate_field(size_t count)
{
    double *buffer = count <= SIZE_MAX / sizeof(double) ? calloc(count, sizeof(double)) : NULL;
    if (NULL == buffer) {
        fputs("Cannot allocate Jacobi buffers\n", stderr);
        MPI_Abort(MPI_COMM_WORLD, MPI_ERR_NO_MEM);
        abort();
    }
    return buffer;
}

/* Global-coordinate initialization makes verification sensitive to halo routing. */
static double initial_value(int x, int y)
{
    return 1.0 + 0.01 * ((17 * (uint64_t) x + 31 * (uint64_t) y) % 101);
}

/* Reset between warmup and measurement, and between schedules, after all work
 * has completed. PROC_NULL receives leave their zero exterior halos untouched. */
static void initialize_fields(double *grid[2], struct phase phase[2], const int coord[2])
{
    int nx = phase[0].nx, ny = phase[0].ny;
    memset(grid[1], 0, (size_t) nx * ny * sizeof(double));
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            grid[0][(size_t) y * nx + x] = initial_value(coord[1] * nx + x, coord[0] * ny + y);
        }
    }
#if JACOBI_HAVE_CUDA
    if (NULL != phase[0].cuda) {
        struct jacobi_cuda *cuda = phase[0].cuda;
        CUDA_CHECK(cuMemcpyHtoD(cuda->grid[0], grid[0], (size_t) nx * ny * sizeof(double)));
        CUDA_CHECK(cuMemsetD8(cuda->grid[1], 0, (size_t) nx * ny * sizeof(double)));
        for (int parity = 0; parity < 2; ++parity) {
            for (int d = 0; d < DIRECTIONS; ++d) {
                size_t bytes = (d < WEST ? nx : ny) * sizeof(double);
                CUDA_CHECK(cuMemsetD8((CUdeviceptr) (uintptr_t) phase[parity].send[d], 0, bytes));
                CUDA_CHECK(cuMemsetD8((CUdeviceptr) (uintptr_t) phase[parity].recv[d], 0, bytes));
            }
        }
        /* These initialization calls use the legacy stream. The benchmark's
         * nonblocking stream does not inherit its ordering; finish reset here. */
        CUDA_CHECK(cuStreamSynchronize(NULL));
        return;
    }
#endif
    for (int parity = 0; parity < 2; ++parity) {
        for (int d = 0; d < DIRECTIONS; ++d) {
            size_t count = d < WEST ? nx : ny;
            memset(phase[parity].send[d], 0, count * sizeof(double));
            memset(phase[parity].recv[d], 0, count * sizeof(double));
        }
    }
}

/* Record boundary-update completion without a host wait. Each queued callback
 * owns a distinct timestamp slot until the batch has synchronized. */
static int record_step(void *context)
{
    *(double *) context = MPI_Wtime();
    return MPI_SUCCESS;
}

/* Copy every outgoing face so MPI never reads a grid that a later step rewrites.
 * Each schedule completes sends before reusing their alternating halo slots. */
static int pack_faces(void *context)
{
    const struct phase *p = context;
    if (MPIX_STREAM_NULL != p->stream) {
        int error;
        int rc = MPIX_Stream_get_error(p->stream, &error);
        if (MPI_SUCCESS != rc || MPI_SUCCESS != error) {
            return rc; /* Skip computation while a failed stream drains. */
        }
    }
    memcpy(p->send[NORTH], p->in, p->nx * sizeof(double));
    memcpy(p->send[SOUTH], p->in + (size_t) (p->ny - 1) * p->nx, p->nx * sizeof(double));
    for (int y = 0; y < p->ny; ++y) {
        p->send[WEST][y] = p->in[(size_t) y * p->nx];
        p->send[EAST][y] = p->in[(size_t) y * p->nx + p->nx - 1];
    }
    return MPI_SUCCESS;
}

/* Interior work uses only local input and overlaps all eight halo transfers. */
static int update_interior(void *context)
{
    const struct phase *p = context;
    if (MPIX_STREAM_NULL != p->stream) {
        int error;
        int rc = MPIX_Stream_get_error(p->stream, &error);
        if (MPI_SUCCESS != rc || MPI_SUCCESS != error) {
            return rc; /* Skip computation while a failed stream drains. */
        }
    }
    for (int y = 1; y < p->ny - 1; ++y) {
        for (int x = 1; x < p->nx - 1; ++x) {
            size_t i = (size_t) y * p->nx + x;
            p->out[i] = 0.25 * (p->in[i - p->nx] + p->in[i + p->nx]
                               + p->in[i - 1] + p->in[i + 1]);
        }
    }
    return MPI_SUCCESS;
}

/* A boundary cell reads received faces only where its neighbor is off-tile. */
static void update_edge(const struct phase *p, int x, int y)
{
    size_t i = (size_t) y * p->nx + x;
    double north = 0 == y ? p->recv[NORTH][x] : p->in[i - p->nx];
    double south = p->ny - 1 == y ? p->recv[SOUTH][x] : p->in[i + p->nx];
    double west = 0 == x ? p->recv[WEST][y] : p->in[i - 1];
    double east = p->nx - 1 == x ? p->recv[EAST][y] : p->in[i + 1];
    p->out[i] = 0.25 * (north + south + west + east);
}

/* The preceding completion gate makes received faces valid. Handle thin tiles without
 * computing corners twice or assuming the existence of an interior. */
static int update_boundary(void *context)
{
    const struct phase *p = context;
    if (MPIX_STREAM_NULL != p->stream) {
        int error;
        int rc = MPIX_Stream_get_error(p->stream, &error);
        if (MPI_SUCCESS != rc || MPI_SUCCESS != error) {
            return rc; /* Skip computation while a failed stream drains. */
        }
    }
    for (int x = 0; x < p->nx; ++x) {
        update_edge(p, x, 0);
        if (1 < p->ny) {
            update_edge(p, x, p->ny - 1);
        }
    }
    for (int y = 1; y < p->ny - 1; ++y) {
        update_edge(p, 0, y);
        if (1 < p->nx) {
            update_edge(p, p->nx - 1, y);
        }
    }
    return MPI_SUCCESS;
}

/* Dispatch the same numerical work through the chosen executor. CUDA launches
 * use the borrowed native stream directly; Traditional has no MPIX wrapper. */
static void submit_compute(struct phase *p, int work)
{
#if JACOBI_HAVE_CUDA
    if (NULL != p->cuda) {
        jacobi_cuda_launch(p, work);
        return;
    }
#endif
    MPIX_Stream_callback_fn *callbacks[] = {pack_faces, update_interior, update_boundary};
    if (MPIX_STREAM_NULL == p->stream) {
        CHECK(callbacks[work](p));
    } else {
        CHECK(MPIX_Stream_enqueue(p->stream, callbacks[work], p));
    }
}

/* CUDA events timestamp completion without CPU callbacks or per-step waits.
 * CPU timing retains its existing callback/direct-call clock. */
static void submit_timestamp(struct phase *p, double finished[], int step)
{
#if JACOBI_HAVE_CUDA
    if (NULL != p->cuda) {
        CUDA_CHECK(cuEventRecord(p->cuda->finished[step + 1], p->cuda->native));
        return;
    }
#endif
    if (MPIX_STREAM_NULL == p->stream) {
        CHECK(record_step(&finished[step]));
    } else {
        CHECK(MPIX_Stream_enqueue(p->stream, record_step, &finished[step]));
    }
}

/* Requests schedule: the host enqueues every step up front and never waits;
 * the stream executes them in order. Each step enqueues
 *
 *   Irecv x4 -> pack -> Isend x4 -> interior -> Waitall -> boundary -> timestamp
 *
 * MPIX_STREAM_OPS_STREAM places each communication at its position in the
 * stream: an Isend starts only after pack has run, an Irecv only after the
 * previous step's boundary update has run. MPIX_STREAM_OPS_COMPLETION returns
 * a request for each one. MPIX_Waitall on the stream holds back the stream,
 * not the host: boundary runs only after those requests complete.
 *
 * Steps alternate between two phases (grids and halo buffers), so step n
 * reuses the buffers of step n - 2:
 * - The receive buffers were last read by boundary(n - 2), which precedes
 *   this step's receives in the stream.
 * - The send buffers are overwritten by pack(n), but sends(n - 2) may still
 *   be reading them. That is why step n - 1 waits for sends(n - 2): its
 *   Waitall precedes pack(n) in the stream.
 * This step's sends are therefore not waited on until the next step, which
 * lets them overlap the boundary update.
 *
 * Both phase descriptors remain immutable until execution finishes: changing
 * a queued callback's context on the host would change an earlier iteration. */
static void enqueue_steps(struct phase phase[2], int steps, const int peer[DIRECTIONS],
                          MPI_Comm comm, double finished[])
{
    MPIX_Stream stream = phase[0].stream;
    /* Sends of the previous step, waited on by this step's Waitall. */
    MPIX_Stream_request previous_sends[DIRECTIONS] = {MPIX_STREAM_REQUEST_NULL};
    for (int step = 0; step < steps; ++step) {
        struct phase *p = &phase[step & 1];
        /* Everything boundary depends on: ready[0..3] are this step's
         * receives, ready[4..7] the previous step's sends (null on step 0,
         * which Waitall ignores). */
        MPIX_Stream_request ready[2 * DIRECTIONS], sends[DIRECTIONS];
        MPI_Stream_ops_args_t args = {
            .flags = MPIX_STREAM_OPS_STREAM | MPIX_STREAM_OPS_COMPLETION,
            .stream = stream,
        };
        /* Post the halo receives. Nothing else is enqueued between them, so
         * all but the first are marked contiguous and share its readiness. */
        for (int d = 0; d < DIRECTIONS; ++d) {
            int count = d < WEST ? p->nx : p->ny;
            args.flags = MPIX_STREAM_OPS_STREAM | MPIX_STREAM_OPS_COMPLETION | (0 < d ? contiguous : 0);
            args.completion = &ready[d];
            CHECK(MPIX_Irecv_stream(p->recv[d], count, MPI_DOUBLE, peer[d], opposite[d],
                                    comm, MPIX_STREAM_STATUS_IGNORE, &args));
        }
        /* Copy the edge cells into the send buffers. */
        submit_compute(p, PACK);
        /* Send the packed faces; they start once pack has run. The sends are
         * contiguous like the receives. */
        for (int d = 0; d < DIRECTIONS; ++d) {
            int count = d < WEST ? p->nx : p->ny;
            args.flags = MPIX_STREAM_OPS_STREAM | MPIX_STREAM_OPS_COMPLETION | (0 < d ? contiguous : 0);
            args.completion = &sends[d];
            CHECK(MPIX_Isend_stream(p->send[d], count, MPI_DOUBLE, peer[d], d, comm, &args));
            ready[DIRECTIONS + d] = previous_sends[d];
        }
        /* The interior needs no halo, so it overlaps the communication. */
        submit_compute(p, INTERIOR);

        /* The only stream completion gate per iteration: receive halos for this
         * boundary update, and release the OTHER send slot for the next step.
         * This step's sends remain independent of boundary computation. */
        CHECK(MPIX_Waitall(2 * DIRECTIONS, ready, stream, NULL));
        submit_compute(p, BOUNDARY);
        submit_timestamp(p, finished, step);
        /* The stream keeps its own references; freeing the handles only means
         * the host no longer needs them. This step's sends become the
         * previous sends that the next step waits on. */
        for (int d = 0; d < DIRECTIONS; ++d) {
            CHECK(MPIX_Stream_request_free(&ready[d]));
            CHECK(MPIX_Stream_request_free(&previous_sends[d]));
            previous_sends[d] = sends[d];
        }
    }
    /* Dropping tokens does not cancel sends; final host synchronization drains
     * the last iteration before any grid, halo or context storage is freed. */
    for (int d = 0; d < DIRECTIONS; ++d) {
        CHECK(MPIX_Stream_request_free(&previous_sends[d]));
    }
}

/* Track only a prefix-completion token, with no per-communication requests.
 * Ifence lets interior work proceed; waiting on it orders the boundary update
 * and makes all halo buffers reusable before the next iteration. */
static void enqueue_steps_ifence(struct phase phase[2], int steps,
                                 const int peer[DIRECTIONS], MPI_Comm comm, double finished[])
{
    MPIX_Stream stream = phase[0].stream;
    MPI_Stream_ops_args_t args = {
        .stream = stream,
    };
    for (int step = 0; step < steps; ++step) {
        struct phase *p = &phase[step & 1];
        MPIX_Stream_request halos_done;
        for (int d = 0; d < DIRECTIONS; ++d) {
            int count = d < WEST ? p->nx : p->ny;
            args.flags = MPIX_STREAM_OPS_STREAM | (0 < d ? contiguous : 0);
            CHECK(MPIX_Irecv_stream(p->recv[d], count, MPI_DOUBLE, peer[d], opposite[d],
                                    comm, MPIX_STREAM_STATUS_IGNORE, &args));
        }
        submit_compute(p, PACK);
        for (int d = 0; d < DIRECTIONS; ++d) {
            int count = d < WEST ? p->nx : p->ny;
            args.flags = MPIX_STREAM_OPS_STREAM | (0 < d ? contiguous : 0);
            CHECK(MPIX_Isend_stream(p->send[d], count, MPI_DOUBLE, peer[d], d, comm, &args));
        }
        CHECK(MPIX_Ifence_stream(stream, &halos_done));
        submit_compute(p, INTERIOR);
        /* This stream-side wait covers both receives and sends in the snapshot;
         * it leaves the submitting CPU free to enqueue the remaining steps. */
        CHECK(MPIX_Wait(halos_done, stream));
        submit_compute(p, BOUNDARY);
        submit_timestamp(p, finished, step);
        CHECK(MPIX_Stream_request_free(&halos_done));
    }
}

/* UCX initializes its CUDA support lazily, on the first communication with a
 * peer, and that initialization can wait for the whole device. Run there, from
 * the progress thread, it waits forever on a stream held by an MPIX gate.
 * Exchange every halo buffer once with regular MPI before any stream exists. */
static void exchange_halos(struct phase phase[2], const int peer[DIRECTIONS], MPI_Comm comm)
{
    for (int parity = 0; parity < 2; ++parity) {
        struct phase *p = &phase[parity];
        MPI_Request requests[2 * DIRECTIONS];
        for (int d = 0; d < DIRECTIONS; ++d) {
            int count = d < WEST ? p->nx : p->ny;
            CHECK(MPI_Irecv(p->recv[d], count, MPI_DOUBLE, peer[d], opposite[d],
                            comm, &requests[d]));
            CHECK(MPI_Isend(p->send[d], count, MPI_DOUBLE, peer[d], d, comm,
                            &requests[DIRECTIONS + d]));
        }
        CHECK(MPI_Waitall(2 * DIRECTIONS, requests, MPI_STATUSES_IGNORE));
    }
}

/* Sequential host baseline: ordinary MPI completes before computation.
 * CUDA needs its native stream, but this schedule never creates an MPIX stream. */
static void enqueue_steps_traditional(struct phase phase[2], int steps,
                                      const int peer[DIRECTIONS], MPI_Comm comm,
                                      double finished[])
{
    for (int step = 0; step < steps; ++step) {
        struct phase *p = &phase[step & 1];
        MPI_Request requests[2 * DIRECTIONS];
        for (int d = 0; d < DIRECTIONS; ++d) {
            int count = d < WEST ? p->nx : p->ny;
            CHECK(MPI_Irecv(p->recv[d], count, MPI_DOUBLE, peer[d], opposite[d],
                            comm, &requests[d]));
        }
        submit_compute(p, PACK);
#if JACOBI_HAVE_CUDA
        if (NULL != p->cuda) {
            /* Ordinary MPI cannot observe CUDA stream order. Finish packing
             * before it reads send buffers. This also finishes the previous
             * boundary update before its receive slot is reused NEXT step. */
            CUDA_CHECK(cuStreamSynchronize(p->cuda->native));
        }
#endif
        for (int d = 0; d < DIRECTIONS; ++d) {
            int count = d < WEST ? p->nx : p->ny;
            CHECK(MPI_Isend(p->send[d], count, MPI_DOUBLE, peer[d], d, comm,
                            &requests[DIRECTIONS + d]));
        }
        CHECK(MPI_Waitall(2 * DIRECTIONS, requests, MPI_STATUSES_IGNORE));
        submit_compute(p, INTERIOR);
        submit_compute(p, BOUNDARY);
        submit_timestamp(p, finished, step);
    }
}

/* Reduce local intervals after execution, without synchronizing ranks between
 * steps. Welford's recurrence gives the population deviation of these samples.
 * The separate batch average includes submission, final sends and host wakeup. */
static void report_times(const char *name, double finished[], int steps,
                         double start, double elapsed, int intervals, MPI_Comm comm)
{
    int rank;
    CHECK(MPI_Comm_rank(comm, &rank));
    if (!intervals) {
        for (int step = steps - 1; 0 < step; --step) {
            finished[step] -= finished[step - 1];
        }
        if (0 < steps) {
            finished[0] -= start;
        }
    }
    CHECK(MPI_Reduce(0 == rank ? MPI_IN_PLACE : finished, finished, steps,
                     MPI_DOUBLE, MPI_MAX, 0, comm));
    double maximum_elapsed;
    CHECK(MPI_Reduce(&elapsed, &maximum_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, comm));
    if (0 == rank) {
        if (0 == steps) {
            printf("%-12s %14s %14s %14s\n", name, "n/a", "n/a", "n/a");
            return;
        }
        double mean = 0.0, m2 = 0.0;
        for (int step = 0; step < steps; ++step) {
            double delta = finished[step] - mean;
            mean += delta / (step + 1);
            m2 += delta * (finished[step] - mean);
        }
        printf("%-12s %14.3f %14.3f %14.3f\n", name, 1.e6 * mean,
               1.e6 * sqrt(fmax(0.0, m2 / steps)), 1.e6 * maximum_elapsed / steps);
    }
}

/* Optional validation is outside the streamed loop. Compare gathered tiles
 * with a serial global-grid Jacobi calculation, including physical boundaries. */
static int verify_result(const double *local, int nx, int ny, int steps,
                         const int dims[2], MPI_Comm comm)
{
    int rank, size;
    CHECK(MPI_Comm_rank(comm, &rank));
    CHECK(MPI_Comm_size(comm, &size));
    size_t cells = (size_t) nx * ny;
    int width = nx * dims[1], height = ny * dims[0];
    if ((size_t) width > SIZE_MAX / (size_t) height) {
        MPI_Abort(MPI_COMM_WORLD, MPI_ERR_COUNT);
        return 1;
    }
    size_t total = (size_t) width * height;
    double *tiles = 0 == rank ? allocate_field(total) : NULL;
    CHECK(MPI_Gather(local, (int) cells, MPI_DOUBLE, tiles, (int) cells, MPI_DOUBLE, 0, comm));
    if (0 != rank) {
        return 0;
    }
    double *a = allocate_field(total), *b = allocate_field(total);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            a[(size_t) y * width + x] = initial_value(x, y);
        }
    }
    for (int step = 0; step < steps; ++step) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                size_t i = (size_t) y * width + x;
                double north = 0 == y ? 0.0 : a[i - width];
                double south = height - 1 == y ? 0.0 : a[i + width];
                double west = 0 == x ? 0.0 : a[i - 1];
                double east = width - 1 == x ? 0.0 : a[i + 1];
                b[i] = 0.25 * (north + south + west + east);
            }
        }
        double *swap = a;
        a = b;
        b = swap;
    }
    double maximum_error = 0.0;
    for (int r = 0; r < size; ++r) {
        int coord[2];
        CHECK(MPI_Cart_coords(comm, r, 2, coord));
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                double actual = tiles[(size_t) r * cells + (size_t) y * nx + x];
                double expected = a[(size_t) (coord[0] * ny + y) * width + coord[1] * nx + x];
                double error = isfinite(actual) ? fabs(actual - expected) : INFINITY;
                if (error > maximum_error) {
                    maximum_error = error;
                }
            }
        }
    }
    printf("Serial reference: %s (max error %.3g)\n", 1.e-12 >= maximum_error ? "PASS" : "FAIL",
           maximum_error);
    free(tiles);
    free(a);
    free(b);
    return 1.e-12 < maximum_error;
}

/* Benchmark each selected schedule after its own warmup. Reset identical inputs
 * and synchronize ranks before timing; reductions and checking happen afterward. */
int main(int argc, char **argv)
{
    int provided, rank, size;
    CHECK(MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided));
    CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));
    CHECK(MPI_Comm_set_errhandler(MPI_COMM_SELF, MPI_ERRORS_RETURN));
    int nx = 64, ny = 64, steps = 100, warmup = 10, arg = 1;
    int check = 0, selected = ALL_CASES, use_cuda = 0, device = -1;
    if (4 <= argc && 0 != strncmp(argv[1], "--", 2)) {
        nx = parse_size(argv[1], 1);
        ny = parse_size(argv[2], 1);
        steps = parse_size(argv[3], 0);
        arg = 4;
    }
    for (; arg < argc; ++arg) {
        if (0 == strcmp(argv[arg], "--check")) {
            check = 1;
        } else if (0 == strcmp(argv[arg], "--requests")) {
            selected = REQUESTS;
        } else if (0 == strcmp(argv[arg], "--ifence")) {
            selected = IFENCE;
        } else if (0 == strcmp(argv[arg], "--traditional")) {
            selected = TRADITIONAL;
        } else if (0 == strcmp(argv[arg], "--compare")) {
            selected = ALL_CASES;
        } else if (0 == strcmp(argv[arg], "--cuda")) {
            use_cuda = 1;
        } else if (0 == strcmp(argv[arg], "--no-contiguous")) {
            contiguous = 0;
        } else if (0 == strcmp(argv[arg], "--device") && arg + 1 < argc) {
            device = parse_size(argv[++arg], 0);
        } else if (0 == strcmp(argv[arg], "--warmup") && arg + 1 < argc) {
            warmup = parse_size(argv[++arg], 0);
        } else {
            break;
        }
    }
    if (MPI_THREAD_MULTIPLE != provided || arg != argc || (!use_cuda && 0 <= device)) {
        if (0 == rank) {
            fprintf(stderr, "Usage: %s [local_nx local_ny steps] [--warmup N] [--check]\n"
                            "       [--compare | --requests | --ifence | --traditional]\n"
                            "       [--cuda [--device N]] [--no-contiguous]\n"
                            "Requires MPI_THREAD_MULTIPLE.\n", argv[0]);
        }
        MPI_Abort(MPI_COMM_WORLD, MPI_ERR_ARG);
        return EXIT_FAILURE;
    }
#if !JACOBI_HAVE_CUDA
    if (use_cuda) {
        if (0 == rank) {
            fputs("This executable was built without CUDA support; use jacobi_stream_cuda --cuda\n", stderr);
        }
        MPI_Abort(MPI_COMM_WORLD, MPI_ERR_UNSUPPORTED_OPERATION);
        return EXIT_FAILURE;
    }
#endif
    const struct {
        const char *name;
        size_t operations_per_step;
        void (*enqueue)(struct phase [2], int, const int [DIRECTIONS], MPI_Comm, double []);
    } cases[] = {
        {"requests", 13, enqueue_steps},
        {"ifence", 14, enqueue_steps_ifence},
        {"traditional", 0, enqueue_steps_traditional},
    };
    size_t batch_steps = steps > warmup ? steps : warmup;
    if (0 == batch_steps) {
        batch_steps = 1;
    }
    int dims[2] = {0, 0}, periods[2] = {0, 0}, coord[2], peer[DIRECTIONS];
    CHECK(MPI_Dims_create(size, 2, dims));
    if (nx > INT_MAX / ny || nx > INT_MAX / dims[1] || ny > INT_MAX / dims[0]
        || batch_steps > SIZE_MAX / 14) {
        fputs("Grid or operation count is too large\n", stderr);
        MPI_Abort(MPI_COMM_WORLD, MPI_ERR_COUNT);
        return EXIT_FAILURE;
    }
    MPI_Comm cart;
    CHECK(MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart));
    CHECK(MPI_Comm_set_errhandler(cart, MPI_ERRORS_RETURN));
    CHECK(MPI_Cart_coords(cart, rank, 2, coord));
    CHECK(MPI_Cart_shift(cart, 0, 1, &peer[NORTH], &peer[SOUTH]));
    CHECK(MPI_Cart_shift(cart, 1, 1, &peer[WEST], &peer[EAST]));

    size_t cells = (size_t) nx * ny;
    double *grid[2] = {allocate_field(cells), allocate_field(cells)};
    double *finished = allocate_field(batch_steps);
    struct phase phase[2];
    for (int parity = 0; parity < 2; ++parity) {
        phase[parity] = (struct phase) {
            .nx = nx, .ny = ny, .in = grid[parity], .out = grid[1 - parity],
        };
        for (int d = 0; d < DIRECTIONS; ++d) {
            size_t count = d < WEST ? nx : ny;
            if (!use_cuda) {
                phase[parity].send[d] = allocate_field(count);
                phase[parity].recv[d] = allocate_field(count);
            }
        }
    }
#if JACOBI_HAVE_CUDA
    struct jacobi_cuda cuda = {0};
    if (use_cuda) {
        jacobi_cuda_setup(&cuda, phase, batch_steps, device);
        exchange_halos(phase, peer, cart);
    }
#endif
    if (0 == rank) {
        printf("Jacobi: %dx%d ranks, %dx%d cells/rank; %d warmup, %d measured steps\n",
               dims[0], dims[1], nx, ny, warmup, steps);
        puts(use_cuda ? "CUDA event step intervals; maximum across ranks; population stddev."
                      : "Step statistics: maximum rank-local interval per step; population stddev.");
        printf("%-12s %14s %14s %14s\n", "Schedule", "Mean step (us)",
               "Stddev (us)", "Batch/step (us)");
    }
    int failed = 0;
    for (int test = REQUESTS; test < ALL_CASES; ++test) {
        if (ALL_CASES != selected && test != selected) {
            continue;
        }
        MPIX_Stream stream = MPIX_STREAM_NULL;
        /* Only the asynchronous schedules need a stream and a batch capacity.
         * Keeping Traditional stream-free removes all extension bookkeeping. */
        if (TRADITIONAL != test) {
            size_t capacity = cases[test].operations_per_step * batch_steps;
#if JACOBI_HAVE_CUDA
            if (use_cuda) {
                capacity = (IFENCE == test ? 10 : 9) * batch_steps;
                CHECK(MPIX_Stream_create_cuda(cuda.native, capacity, &stream));
            } else
#endif
            {
                CHECK(MPIX_Stream_create(capacity, 0, &stream));
            }
        }
#if JACOBI_HAVE_CUDA
        if (use_cuda) {
            cuda.error = cuda.zero_device;
            if (MPIX_STREAM_NULL != stream) {
                CHECK(MPIX_Stream_get_cuda_error(stream, &cuda.error));
            }
        }
#endif
        phase[0].stream = phase[1].stream = stream;
        initialize_fields(grid, phase, coord);
        CHECK(MPI_Barrier(cart));
#if JACOBI_HAVE_CUDA
        if (use_cuda) {
            CUDA_CHECK(cuEventRecord(cuda.finished[0], cuda.native));
        }
#endif
        cases[test].enqueue(phase, warmup, peer, cart, finished);
        if (MPIX_STREAM_NULL != stream) {
            CHECK(MPIX_Stream_synchronize(stream));
        }
#if JACOBI_HAVE_CUDA
        else if (use_cuda) {
            CUDA_CHECK(cuStreamSynchronize(cuda.native));
        }
#endif

        initialize_fields(grid, phase, coord);
        CHECK(MPI_Barrier(cart));
        double start = MPI_Wtime();
#if JACOBI_HAVE_CUDA
        if (use_cuda) {
            CUDA_CHECK(cuEventRecord(cuda.finished[0], cuda.native));
        }
#endif
        cases[test].enqueue(phase, steps, peer, cart, finished);
        if (MPIX_STREAM_NULL != stream) {
            CHECK(MPIX_Stream_synchronize(stream));
        }
#if JACOBI_HAVE_CUDA
        else if (use_cuda) {
            CUDA_CHECK(cuStreamSynchronize(cuda.native));
        }
#endif
        double elapsed = MPI_Wtime() - start;
#if JACOBI_HAVE_CUDA
        if (use_cuda) {
            for (int step = 0; step < steps; ++step) {
                float milliseconds;
                CUDA_CHECK(cuEventElapsedTime(&milliseconds, cuda.finished[step], cuda.finished[step + 1]));
                finished[step] = 1.e-3 * milliseconds;
            }
            if (check) {
                CUDA_CHECK(cuMemcpyDtoH(grid[steps & 1], cuda.grid[steps & 1], cells * sizeof(double)));
            }
        }
#endif
        report_times(cases[test].name, finished, steps, start, elapsed, use_cuda, cart);
        if (check) {
            failed |= verify_result(grid[steps & 1], nx, ny, steps, dims, cart);
        }
        if (MPIX_STREAM_NULL != stream) {
            CHECK(MPIX_Stream_destroy(&stream));
        }
    }
#if JACOBI_HAVE_CUDA
    if (use_cuda) {
        jacobi_cuda_cleanup(&cuda, phase);
    }
#endif
    free(finished);
    for (int parity = 0; parity < 2; ++parity) {
        for (int d = 0; d < DIRECTIONS; ++d) {
            if (!use_cuda) {
                free(phase[parity].send[d]);
                free(phase[parity].recv[d]);
            }
        }
        free(grid[parity]);
    }
    CHECK(MPI_Comm_free(&cart));
    CHECK(MPI_Finalize());
#if JACOBI_HAVE_CUDA
    if (use_cuda && CUDA_SUCCESS != cuDevicePrimaryCtxRelease(cuda.device)) {
        fputs("Cannot release CUDA primary context after MPI_Finalize\n", stderr);
        return EXIT_FAILURE;
    }
#endif
    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
