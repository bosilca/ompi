/*
 * Copyright (c) 2026      NVIDIA Corporation. All rights reserved.
 * $COPYRIGHT$
 * $HEADER$
 * SPDX-License-Identifier: BSD-3-Clause-Open-MPI
 */
#ifndef OMPI_JACOBI_CUDA_H
#define OMPI_JACOBI_CUDA_H
#include <cuda.h>
#include "jacobi_cuda_ptx.h"

#define CUDA_CHECK(call) do { \
    CUresult cuda_error = (call); \
    if (CUDA_SUCCESS != cuda_error) { \
        const char *description = "unknown CUDA error"; \
        (void) cuGetErrorString(cuda_error, &description); \
        fprintf(stderr, "%s:%d: %s: %s (%d)\n", __FILE__, __LINE__, \
                #call, description, (int) cuda_error); \
        MPI_Abort(MPI_COMM_WORLD, MPI_ERR_OTHER); \
        abort(); \
    } \
} while (0)

struct jacobi_cuda {
    CUdevice device;
    CUcontext context;
    CUstream native;
    CUmodule module;
    CUfunction compute[3];
    CUdeviceptr grid[2];
    CUevent *finished;
    size_t event_count;
    int *zero_host;
    const int *error, *zero_device;
};

/* Create one native stream for all schedules. Traditional never wraps it in an
 * MPIX stream. Compile/JIT, allocation and device selection are outside timing. */
static void jacobi_cuda_setup(struct jacobi_cuda *cuda, struct phase phase[2],
                              size_t batch_steps, int requested_device)
{
#if defined(OMPI_HAVE_MPI_EXT_CUDA) && OMPI_HAVE_MPI_EXT_CUDA
    if (!MPIX_Query_cuda_support()) {
        fputs("--cuda requires CUDA-aware Open MPI; device buffers cannot use this MPI build\n", stderr);
        MPI_Abort(MPI_COMM_WORLD, MPI_ERR_UNSUPPORTED_OPERATION);
        abort();
    }
#else
    fputs("--cuda requires the cuda query extension: enable MPI extensions stream,cuda\n", stderr);
    MPI_Abort(MPI_COMM_WORLD, MPI_ERR_UNSUPPORTED_OPERATION);
    abort();
#endif
    MPI_Comm local;
    int local_rank, devices, rank;
    CHECK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local));
    CHECK(MPI_Comm_rank(local, &local_rank));
    CHECK(MPI_Comm_free(&local));
    CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    CUDA_CHECK(cuInit(0));
    CUDA_CHECK(cuDeviceGetCount(&devices));
    if (0 == devices || requested_device >= devices) {
        fputs("No CUDA device is available, or --device is outside the visible device list\n", stderr);
        MPI_Abort(MPI_COMM_WORLD, MPI_ERR_ARG);
        abort();
    }
    int selected = 0 <= requested_device ? requested_device : local_rank % devices;
    CUDA_CHECK(cuDeviceGet(&cuda->device, selected));
    int major, minor;
    CUDA_CHECK(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cuda->device));
    CUDA_CHECK(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cuda->device));
    if (10 * major + minor < JACOBI_CUDA_MIN_ARCH) {
        fputs("CUDA device is older than this executable's PTX target\n", stderr);
        MPI_Abort(MPI_COMM_WORLD, MPI_ERR_UNSUPPORTED_OPERATION);
        abort();
    }
    CUDA_CHECK(cuDevicePrimaryCtxRetain(&cuda->context, cuda->device));
    CUDA_CHECK(cuCtxSetCurrent(cuda->context));
    CUDA_CHECK(cuStreamCreate(&cuda->native, CU_STREAM_NON_BLOCKING));
    CUDA_CHECK(cuModuleLoadData(&cuda->module, jacobi_cuda_ptx));
    const char *names[] = {"jacobi_pack", "jacobi_interior", "jacobi_boundary"};
    for (int work = PACK; work <= BOUNDARY; ++work) {
        CUDA_CHECK(cuModuleGetFunction(&cuda->compute[work], cuda->module, names[work]));
    }
    size_t bytes = (size_t) phase[0].nx * phase[0].ny * sizeof(double);
    CUDA_CHECK(cuMemAlloc(&cuda->grid[0], bytes));
    CUDA_CHECK(cuMemAlloc(&cuda->grid[1], bytes));
    for (int parity = 0; parity < 2; ++parity) {
        phase[parity].cuda = cuda;
        phase[parity].in = (const double *) (uintptr_t) cuda->grid[parity];
        phase[parity].out = (double *) (uintptr_t) cuda->grid[1 - parity];
        for (int d = 0; d < DIRECTIONS; ++d) {
            size_t count = d < WEST ? phase[parity].nx : phase[parity].ny;
            CUdeviceptr send, recv;
            CUDA_CHECK(cuMemAlloc(&send, count * sizeof(double)));
            CUDA_CHECK(cuMemAlloc(&recv, count * sizeof(double)));
            phase[parity].send[d] = (double *) (uintptr_t) send;
            phase[parity].recv[d] = (double *) (uintptr_t) recv;
        }
    }
    CUDA_CHECK(cuMemHostAlloc((void **) &cuda->zero_host, sizeof(int), CU_MEMHOSTALLOC_DEVICEMAP));
    *cuda->zero_host = MPI_SUCCESS;
    CUdeviceptr zero;
    CUDA_CHECK(cuMemHostGetDevicePointer(&zero, cuda->zero_host, 0));
    cuda->zero_device = (const int *) (uintptr_t) zero;
    cuda->event_count = batch_steps + 1;
    cuda->finished = calloc(cuda->event_count, sizeof(*cuda->finished));
    if (NULL == cuda->finished) {
        MPI_Abort(MPI_COMM_WORLD, MPI_ERR_NO_MEM);
        abort();
    }
    for (size_t i = 0; i < cuda->event_count; ++i) {
        CUDA_CHECK(cuEventCreate(&cuda->finished[i], CU_EVENT_DEFAULT));
    }
    if (0 == rank) {
        char name[128];
        CUDA_CHECK(cuDeviceGetName(name, sizeof(name), cuda->device));
        printf("CUDA: rank 0 uses device %d (%s); selection: %s\n", selected, name,
               0 <= requested_device ? "explicit --device on each rank" : "local_rank % visible_devices");
    }
}

/* Each numerical operation uses the same kernel and block size in all cases.
 * The host passes only immutable tile pointers/dimensions and a live error word. */
static void jacobi_cuda_launch(struct phase *p, int work)
{
    size_t items;
    if (PACK == work) {
        items = p->nx > p->ny ? p->nx : p->ny;
    } else if (INTERIOR == work) {
        items = 2 < p->nx && 2 < p->ny ? (size_t) (p->nx - 2) * (p->ny - 2) : 0;
    } else {
        items = (size_t) p->nx * (1 < p->ny ? 2 : 1)
                + (2 < p->ny ? (size_t) (p->ny - 2) * (1 < p->nx ? 2 : 1) : 0);
    }
    if (0 == items) {
        return;
    }
    double **faces = PACK == work ? p->send : p->recv;
    void *arguments[] = {&p->in, &p->out, &p->nx, &p->ny, &faces[NORTH], &faces[SOUTH],
                         &faces[WEST], &faces[EAST], &p->cuda->error};
    CUDA_CHECK(cuLaunchKernel(p->cuda->compute[work], (unsigned int) ((items + 255) / 256),
                             1, 1, 256, 1, 1, 0, p->cuda->native, arguments, NULL));
}

/* Free application-owned CUDA resources only after all wrappers and kernels
 * have drained. Keep the primary context retained until MPI_Finalize finishes. */
static void jacobi_cuda_cleanup(struct jacobi_cuda *cuda, struct phase phase[2])
{
    for (size_t i = 0; i < cuda->event_count; ++i) {
        CUDA_CHECK(cuEventDestroy(cuda->finished[i]));
    }
    free(cuda->finished);
    for (int parity = 0; parity < 2; ++parity) {
        for (int d = 0; d < DIRECTIONS; ++d) {
            CUDA_CHECK(cuMemFree((CUdeviceptr) (uintptr_t) phase[parity].send[d]));
            CUDA_CHECK(cuMemFree((CUdeviceptr) (uintptr_t) phase[parity].recv[d]));
        }
        CUDA_CHECK(cuMemFree(cuda->grid[parity]));
    }
    CUDA_CHECK(cuMemFreeHost(cuda->zero_host));
    CUDA_CHECK(cuModuleUnload(cuda->module));
    CUDA_CHECK(cuStreamDestroy(cuda->native));
}
#endif
