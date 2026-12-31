/*
 * Copyright (c) 2026      NVIDIA Corporation. All rights reserved.
 * $COPYRIGHT$
 * $HEADER$
 * SPDX-License-Identifier: BSD-3-Clause-Open-MPI
 */
#include <mpi.h>
#include <mpi-ext.h>
#include <cuda.h>
/* Keep the operations under test and their result checks in release builds. */
#undef NDEBUG
#include <assert.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <sched.h>
#include <string.h>
#include "ompi/mpiext/stream/c/mpiext_stream_c.h"

#define MPI_CHECK(call) do { \
    int rc_ = (call); \
    if (MPI_SUCCESS != rc_) { \
        fprintf(stderr, "%s:%d: %s: MPI error %d\n", __FILE__, __LINE__, #call, rc_); \
        MPI_Abort(MPI_COMM_WORLD, rc_); \
    } \
} while (0)
#define CUDA_CHECK(call) do { \
    CUresult rc_ = (call); \
    if (CUDA_SUCCESS != rc_) { \
        fprintf(stderr, "%s:%d: %s: CUDA error %d\n", __FILE__, __LINE__, #call, (int) rc_); \
        MPI_Abort(MPI_COMM_WORLD, 1); \
    } \
} while (0)

/* A kernel copies the communicated value and reads the live MPI error state.
 * Embedded PTX keeps this driver-API test buildable without nvcc. */
static const char kernel_ptx[] =
    ".version 7.0\n.target sm_50\n.address_size 64\n"
    ".visible .entry observe(.param .u64 src, .param .u64 dst, .param .u64 err) {\n"
    " .reg .u64 %rd<4>; .reg .u32 %r<3>;\n"
    " ld.param.u64 %rd1, [src]; ld.param.u64 %rd2, [dst]; ld.param.u64 %rd3, [err];\n"
    " ld.global.u32 %r1, [%rd1]; ld.volatile.global.u32 %r2, [%rd3];\n"
    " st.global.u32 [%rd2], %r1; st.global.u32 [%rd2+4], %r2; ret; }\n"
    ".visible .entry wait_error(.param .u64 err, .param .u64 started) {\n"
    " .reg .u64 %rd<3>; .reg .u32 %r<2>; .reg .pred %p;\n"
    " ld.param.u64 %rd1, [err]; ld.param.u64 %rd2, [started];\n"
    " mov.u32 %r1, 1; st.volatile.global.u32 [%rd2], %r1; membar.sys;\n"
    " again: ld.volatile.global.u32 %r1, [%rd1]; setp.eq.u32 %p, %r1, 0;\n"
    " @%p bra again; ret; }\n";

/* CPU callbacks are deliberately rejected on a CUDA-backed stream. */
static int forbidden_callback(void *context)
{
    (void) context;
    abort();
    return MPI_SUCCESS;
}

/* Launch ordinary CUDA work after MPIX waits, with no intervening host wait. */
static void observe(CUfunction kernel, CUstream native, CUdeviceptr src,
                     CUdeviceptr dst, const int *error)
{
    CUdeviceptr error_address = (CUdeviceptr) (uintptr_t) error;
    void *arguments[] = {&src, &dst, &error_address};
    CUDA_CHECK(cuLaunchKernel(kernel, 1, 1, 1, 1, 1, 1, 0, native, arguments, NULL));
}

/* Run only on a CUDA host, with two ranks. --host-buffers tests stream ordering
 * without requiring CUDA-aware MPI; default mode communicates device buffers.
 * --test-ulfm additionally checks error no-ops and kernel-visible error state. */
int main(int argc, char **argv)
{
    int provided, rank, size;
    MPI_CHECK(MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided));
    assert(MPI_THREAD_MULTIPLE == provided);
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));
    assert(2 == size);
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
    MPI_CHECK(MPI_Comm_set_errhandler(MPI_COMM_SELF, MPI_ERRORS_RETURN));
    bool host_buffers = false, ulfm = false;
    for (int i = 1; i < argc; ++i) {
        if (0 == strcmp(argv[i], "--host-buffers")) {
            host_buffers = true;
        } else if (0 == strcmp(argv[i], "--test-ulfm")) {
            ulfm = true;
        } else {
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    CUDA_CHECK(cuInit(0));
    int devices;
    CUDA_CHECK(cuDeviceGetCount(&devices));
    assert(0 < devices);
    CUdevice device;
    CUcontext context;
    CUstream native;
    CUDA_CHECK(cuDeviceGet(&device, rank % devices));
    CUDA_CHECK(cuDevicePrimaryCtxRetain(&context, device));
    CUDA_CHECK(cuCtxSetCurrent(context));
    CUDA_CHECK(cuStreamCreate(&native, CU_STREAM_NON_BLOCKING));
    CUmodule module;
    CUfunction kernel;
    CUDA_CHECK(cuModuleLoadData(&module, kernel_ptx));
    CUDA_CHECK(cuModuleGetFunction(&kernel, module, "observe"));

    int *host, *observed;
    MPIX_Stream_status *status;
    CUDA_CHECK(cuMemHostAlloc((void **) &host, 2 * sizeof(int), CU_MEMHOSTALLOC_DEVICEMAP));
    CUDA_CHECK(cuMemHostAlloc((void **) &observed, 2 * sizeof(int), CU_MEMHOSTALLOC_DEVICEMAP));
    CUDA_CHECK(cuMemHostAlloc((void **) &status, sizeof(*status), CU_MEMHOSTALLOC_DEVICEMAP));
    CUdeviceptr send, recv, result;
    if (host_buffers) {
        CUDA_CHECK(cuMemHostGetDevicePointer(&send, host, 0));
        recv = send + sizeof(int);
    } else {
        CUDA_CHECK(cuMemAlloc(&send, sizeof(int)));
        CUDA_CHECK(cuMemAlloc(&recv, sizeof(int)));
    }
    CUDA_CHECK(cuMemAlloc(&result, 2 * sizeof(int)));
    void *send_buffer = host_buffers ? (void *) host : (void *) (uintptr_t) send;
    void *recv_buffer = host_buffers ? (void *) (host + 1) : (void *) (uintptr_t) recv;
    /* UCX initializes its CUDA support lazily, on the first communication with
     * a peer, and that initialization can wait for the whole device. Run there,
     * from the progress thread, it waits forever on a stream held by an MPIX
     * gate. Exchange a regular message before any CUDA stream exists. */
    MPI_CHECK(MPI_Sendrecv(send_buffer, 1, MPI_INT, 1 - rank, 1, recv_buffer, 1, MPI_INT,
                           1 - rank, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
    MPIX_Stream stream;
    MPI_CHECK(MPIX_Stream_create_cuda(native, 16, &stream));
    const int *device_error;
    MPI_CHECK(MPIX_Stream_get_cuda_error(stream, &device_error));
    assert(MPI_ERR_UNSUPPORTED_OPERATION == MPIX_Stream_enqueue(stream, forbidden_callback, NULL));

    /* Repeated drains exercise flag/event reuse while exported tokens survive
     * the drain. Both Ifence and an asynchronous multi-input join are consumed.
     * Odd iterations submit the send contiguous with the receive: sharing its
     * marker, it must still start after the preceding memset. */
    for (int iteration = 0; iteration < 64; ++iteration) {
        MPIX_Stream_request received, sent, fence, joined;
        CUDA_CHECK(cuMemsetD32Async(send, (unsigned int) (100 * rank + iteration), 1, native));
        MPI_Stream_ops_args_t args = {
            .flags = MPIX_STREAM_OPS_STREAM | MPIX_STREAM_OPS_COMPLETION,
            .stream = stream, .completion = &received,
        };
        MPI_CHECK(MPIX_Irecv_stream(recv_buffer, 1, MPI_INT, 1 - rank, 10,
                                    MPI_COMM_WORLD, status, &args));
        args.completion = &sent;
        if (iteration & 1) {
            args.flags |= MPIX_STREAM_OPS_CONTIGUOUS;
        }
        MPI_CHECK(MPIX_Isend_stream(send_buffer, 1, MPI_INT, 1 - rank, 10, MPI_COMM_WORLD, &args));
        MPI_CHECK(MPIX_Ifence_stream(stream, &fence));
        MPIX_Stream_request inputs[] = {received, sent, received};
        MPI_Stream_ops_args_t join_args = {.flags = MPIX_STREAM_OPS_COMPLETION, .completion = &joined};
        MPI_CHECK(MPIX_Waitall(3, inputs, stream, &join_args));
        MPI_CHECK(MPIX_Wait(fence, stream));
        MPI_CHECK(MPIX_Wait(joined, stream));
        observe(kernel, native, recv, result, device_error);
        CUDA_CHECK(cuMemcpyDtoHAsync(observed, result, 2 * sizeof(int), native));
        MPI_CHECK(MPIX_Stream_synchronize(stream));
        assert(100 * (1 - rank) + iteration == observed[0]);
        assert(MPI_SUCCESS == observed[1]);
        assert(1 - rank == status->source && 10 == status->tag && sizeof(int) == status->length);
        MPI_CHECK(MPIX_Stream_request_free(&received));
        MPI_CHECK(MPIX_Stream_request_free(&sent));
        MPI_CHECK(MPIX_Stream_request_free(&fence));
        MPI_CHECK(MPIX_Stream_request_free(&joined));
    }

    /* Forward a receive buffer with an explicit start dependency. */
    MPI_Stream_ops_args_t args = {.flags = MPIX_STREAM_OPS_STREAM, .stream = stream};
    if (0 == rank) {
        MPI_CHECK(MPIX_Send_stream(send_buffer, 1, MPI_INT, 1, 20, MPI_COMM_WORLD, &args));
        MPI_CHECK(MPIX_Recv_stream(recv_buffer, 1, MPI_INT, 1, 21, MPI_COMM_WORLD, status, &args));
    } else {
        MPIX_Stream_request received;
        args.flags |= MPIX_STREAM_OPS_COMPLETION;
        args.completion = &received;
        MPI_CHECK(MPIX_Irecv_stream(recv_buffer, 1, MPI_INT, 0, 20, MPI_COMM_WORLD, status, &args));
        args.flags = MPIX_STREAM_OPS_STREAM | MPIX_STREAM_OPS_DEPENDENCY;
        args.dependency = received;
        MPI_CHECK(MPIX_Isend_stream(recv_buffer, 1, MPI_INT, 0, 21, MPI_COMM_WORLD, &args));
        MPI_CHECK(MPIX_Stream_request_free(&received));
        MPI_CHECK(MPIX_Fence_stream(stream));
    }
    observe(kernel, native, recv, result, device_error);
    CUDA_CHECK(cuMemcpyDtoHAsync(observed, result, 2 * sizeof(int), native));
    MPI_CHECK(MPIX_Stream_synchronize(stream));
    assert(63 == observed[0]);

    /* A blocking send must not join an earlier, unrelated receive. Rank one
     * sends that receive only after rank zero passes the blocking send gate. */
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    args.flags = MPIX_STREAM_OPS_STREAM;
    int value = 9;
    if (0 == rank) {
        MPI_CHECK(MPIX_Irecv_stream(recv_buffer, 1, MPI_INT, 1, 30, MPI_COMM_WORLD, status, &args));
        MPI_CHECK(MPIX_Send_stream(send_buffer, 1, MPI_INT, 1, 31, MPI_COMM_WORLD, &args));
        CUevent passed;
        CUDA_CHECK(cuEventCreate(&passed, CU_EVENT_DISABLE_TIMING));
        CUDA_CHECK(cuEventRecord(passed, native));
        CUDA_CHECK(cuEventSynchronize(passed));
        MPI_CHECK(MPI_Send(&value, 1, MPI_INT, 1, 32, MPI_COMM_WORLD));
        MPI_CHECK(MPIX_Fence_stream(stream));
        MPI_CHECK(MPIX_Stream_synchronize(stream));
        CUDA_CHECK(cuEventDestroy(passed));
    } else {
        MPI_CHECK(MPI_Recv(&value, 1, MPI_INT, 0, 31, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
        MPI_CHECK(MPI_Recv(&value, 1, MPI_INT, 0, 32, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
        MPI_CHECK(MPI_Send(&value, 1, MPI_INT, 0, 30, MPI_COMM_WORLD));
    }

    /* Neither Ifence nor a token-producing Waitall may hold the GPU for
     * completion. The peer withholds data until both joins have been passed. */
    MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
    if (0 == rank) {
        MPIX_Stream_request received, fence, joined;
        args.flags = MPIX_STREAM_OPS_STREAM | MPIX_STREAM_OPS_COMPLETION;
        args.completion = &received;
        MPI_CHECK(MPIX_Irecv_stream(recv_buffer, 1, MPI_INT, 1, 50, MPI_COMM_WORLD, status, &args));
        MPI_CHECK(MPIX_Ifence_stream(stream, &fence));
        MPIX_Stream_request inputs[] = {received, received};
        MPI_Stream_ops_args_t join_args = {.flags = MPIX_STREAM_OPS_COMPLETION, .completion = &joined};
        MPI_CHECK(MPIX_Waitall(2, inputs, stream, &join_args));
        CUevent activated;
        CUDA_CHECK(cuEventCreate(&activated, CU_EVENT_DISABLE_TIMING));
        CUDA_CHECK(cuEventRecord(activated, native));
        CUDA_CHECK(cuEventSynchronize(activated));
        MPI_CHECK(MPI_Send(&value, 1, MPI_INT, 1, 51, MPI_COMM_WORLD));
        MPIX_Stream_request completions[] = {fence, joined};
        MPI_CHECK(MPIX_Waitall(2, completions, stream, NULL));
        MPI_CHECK(MPIX_Stream_synchronize(stream));
        MPI_CHECK(MPIX_Stream_request_free(&received));
        MPI_CHECK(MPIX_Stream_request_free(&fence));
        MPI_CHECK(MPIX_Stream_request_free(&joined));
        CUDA_CHECK(cuEventDestroy(activated));
    } else {
        MPI_CHECK(MPI_Recv(&value, 1, MPI_INT, 0, 51, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
        MPI_CHECK(MPI_Send(&value, 1, MPI_INT, 0, 50, MPI_COMM_WORLD));
    }

    /* Capture rejects MPIX submission before it can record a payload operation. */
    CUgraph graph;
    MPIX_Stream_request unchanged = MPIX_STREAM_REQUEST_NULL;
    CUDA_CHECK(cuStreamBeginCapture(native, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
    assert(MPI_ERR_UNSUPPORTED_OPERATION == MPIX_Ifence_stream(stream, &unchanged));
    assert(MPIX_STREAM_REQUEST_NULL == unchanged);
    CUDA_CHECK(cuStreamEndCapture(native, &graph));
    CUDA_CHECK(cuGraphDestroy(graph));
    MPI_CHECK(MPIX_Stream_destroy(&stream));

    /* Capacity one recycles gates only after a successful native drain. */
    MPI_CHECK(MPIX_Stream_create_cuda(native, 1, &stream));
    for (int i = 0; i < 64; ++i) {
        MPI_CHECK(MPIX_Ifence_stream(stream, &unchanged));
        MPIX_Stream_request second = MPIX_STREAM_REQUEST_NULL;
        assert(MPI_ERR_NO_MEM == MPIX_Ifence_stream(stream, &second));
        assert(MPIX_STREAM_REQUEST_NULL == second);
        MPI_CHECK(MPIX_Stream_synchronize(stream));
        MPI_CHECK(MPIX_Stream_request_free(&unchanged));
    }
    MPI_CHECK(MPIX_Stream_destroy(&stream));

    if (ulfm) {
#if defined(OMPI_HAVE_MPI_EXT_FTMPI) && OMPI_HAVE_MPI_EXT_FTMPI
        MPI_Comm comm;
        MPI_CHECK(MPI_Comm_dup(MPI_COMM_WORLD, &comm));
        MPI_CHECK(MPIX_Stream_create_cuda(native, 4, &stream));
        MPI_CHECK(MPIX_Stream_get_cuda_error(stream, &device_error));
        args.stream = stream;
        args.flags = MPIX_STREAM_OPS_STREAM;
        MPI_CHECK(MPIX_Irecv_stream(recv_buffer, 1, MPI_INT, 1 - rank, 40, comm, status, &args));
        CUfunction wait_error;
        CUdeviceptr started, error_address = (CUdeviceptr) (uintptr_t) device_error;
        CUDA_CHECK(cuModuleGetFunction(&wait_error, module, "wait_error"));
        CUDA_CHECK(cuMemHostGetDevicePointer(&started, observed, 0));
        observed[0] = 0;
        void *wait_args[] = {&error_address, &started};
        CUDA_CHECK(cuLaunchKernel(wait_error, 1, 1, 1, 1, 1, 1, 0, native, wait_args, NULL));
        MPI_CHECK(MPIX_Fence_stream(stream));
        MPI_CHECK(MPIX_Send_stream(send_buffer, 1, MPI_INT, 1 - rank, 41, comm, &args));
        observe(kernel, native, send, result, device_error);
        CUDA_CHECK(cuMemcpyDtoHAsync(observed, result, 2 * sizeof(int), native));
        /* The kernel runs while MPI is pending, then learns revocation from
         * the shared worker without any MPI calls inside the polling loop. */
        while (0 == *(volatile int *) observed) {
            sched_yield();
        }
        MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
        if (1 == rank) {
            MPI_CHECK(MPIX_Comm_revoke(comm));
        }
        assert(MPI_SUCCESS != MPIX_Stream_synchronize(stream));
        assert(MPI_SUCCESS != observed[1]);
        assert(MPI_SUCCESS != MPIX_Stream_destroy(&stream));
        assert(MPIX_STREAM_NULL == stream);
        MPI_CHECK(MPI_Comm_free(&comm));
#else
        fputs("--test-ulfm requires the ftmpi extension\n", stderr);
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
    }

    /* Destroy never owns the CUDA stream: it remains usable afterwards. */
    CUDA_CHECK(cuMemsetD32Async(result, 0, 2, native));
    CUDA_CHECK(cuStreamSynchronize(native));
    CUDA_CHECK(cuMemFree(result));
    if (!host_buffers) {
        CUDA_CHECK(cuMemFree(send));
        CUDA_CHECK(cuMemFree(recv));
    }
    CUDA_CHECK(cuMemFreeHost(status));
    CUDA_CHECK(cuMemFreeHost(observed));
    CUDA_CHECK(cuMemFreeHost(host));
    CUDA_CHECK(cuModuleUnload(module));
    CUDA_CHECK(cuStreamDestroy(native));
    if (0 == rank) {
        puts("MPIX CUDA stream tests passed");
    }
    MPI_CHECK(MPI_Finalize());
    assert(CUDA_SUCCESS == cuDevicePrimaryCtxRelease(device));
    return 0;
}
