/*
 * Copyright (c) 2026      NVIDIA Corporation. All rights reserved.
 * $COPYRIGHT$
 * $HEADER$
 * SPDX-License-Identifier: BSD-3-Clause-Open-MPI
 */
#include "ompi_config.h"
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include "ompi/mpiext/stream/c/stream_cuda.h"

/* A direct validation build can enable this backend against installed headers
 * without falsely advertising CUDA awareness in the underlying MPI library. */
#ifndef OMPI_MPIEXT_STREAM_CUDA
#define OMPI_MPIEXT_STREAM_CUDA OPAL_CUDA_SUPPORT
#endif
#if OMPI_MPIEXT_STREAM_CUDA
#include <cuda.h>
#endif
#if OMPI_MPIEXT_STREAM_CUDA && CUDA_VERSION >= 12000
#include "opal/mca/accelerator/base/base.h"

struct ompi_stream_cuda_op {
    struct ompi_stream_cuda_op *next;
    CUevent ready_event, passed_event;
    _Atomic uint32_t *gate;
    CUdeviceptr device_gate;
    bool blocking, ready, device_buffer, orphan;
};
struct ompi_stream_cuda {
    CUstream native;
    CUcontext context;
    struct ompi_stream_cuda_op *slots, *free;
    size_t capacity;
    /* words[0] is the host copy of the sticky error, the others are gates. */
    _Atomic uint32_t *words;
    CUdeviceptr device_words;
    /* Kernels poll this device word. It is written only when an error is
     * published, through error_stream, so error-free execution costs no DMA. */
    CUdeviceptr device_error;
    CUstream error_stream;
    atomic_bool failed;
    bool flush;
};
_Static_assert(sizeof(_Atomic uint32_t) == sizeof(uint32_t), "CUDA gates require 32-bit storage");
_Static_assert(sizeof(int) == sizeof(uint32_t), "CUDA error state requires 32-bit int");

/* Copy the host error word to the device word, and wait for the copy so the
 * error is visible before the caller opens any gate. The private stream does
 * not depend on the gated native stream, so this wait cannot block on a gate.
 * Callers may run on the progress worker with no context, or a different one. */
static void stream_cuda_publish_error(struct ompi_stream_cuda *backend)
{
    CUcontext previous;
    if (CUDA_SUCCESS != cuCtxPushCurrent(backend->context)) {
        atomic_store_explicit(&backend->failed, true, memory_order_release);
        return;
    }
    if (CUDA_SUCCESS != cuMemcpyHtoDAsync(backend->device_error, (const void *) &backend->words[0],
                                          sizeof(uint32_t), backend->error_stream)
        || CUDA_SUCCESS != cuStreamSynchronize(backend->error_stream)) {
        atomic_store_explicit(&backend->failed, true, memory_order_release);
    }
    (void) cuCtxPopCurrent(&previous);
}

/* Borrow a nondefault, nonblocking stream in the caller's current context.
 * Allocate bounded, reusable events/gates before any MPI work can be accepted. */
int ompi_stream_cuda_create(CUstream native, size_t capacity, struct ompi_stream_cuda **output)
{
    CUcontext context, current;
    CUdevice device;
    unsigned int flags;
    int supported, ordering, options;
    CUstreamCaptureStatus capture;
    if (NULL == native || CU_STREAM_LEGACY == native || CU_STREAM_PER_THREAD == native
        || CUDA_SUCCESS != cuCtxGetCurrent(&current) || NULL == current
        || CUDA_SUCCESS != cuStreamGetCtx(native, &context) || context != current
        || CUDA_SUCCESS != cuStreamGetFlags(native, &flags)
        || !(flags & CU_STREAM_NON_BLOCKING)) {
        return MPI_ERR_ARG;
    }
    if (CUDA_SUCCESS != cuStreamIsCapturing(native, &capture)
        || CU_STREAM_CAPTURE_STATUS_NONE != capture) {
        return MPI_ERR_UNSUPPORTED_OPERATION;
    }
    if (CUDA_SUCCESS != cuCtxGetDevice(&device)
        || CUDA_SUCCESS != cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY, device)
        || !supported) {
        return MPI_ERR_UNSUPPORTED_OPERATION;
    }
    bool flush = false;
    if (CUDA_SUCCESS != cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED, device)) {
        return MPI_ERR_UNSUPPORTED_OPERATION;
    }
    if (supported) {
        if (CUDA_SUCCESS != cuDeviceGetAttribute(&ordering, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING, device)
            || CUDA_SUCCESS != cuDeviceGetAttribute(&options, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS, device)) {
            return MPI_ERR_UNSUPPORTED_OPERATION;
        }
        flush = ordering < CU_GPU_DIRECT_RDMA_WRITES_ORDERING_OWNER;
        if (flush && !(options & CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_HOST)) {
            return MPI_ERR_UNSUPPORTED_OPERATION;
        }
    }
    if (capacity >= SIZE_MAX / sizeof(uint32_t)
        || capacity > SIZE_MAX / sizeof(struct ompi_stream_cuda_op)) {
        return MPI_ERR_NO_MEM;
    }
    struct ompi_stream_cuda *backend = calloc(1, sizeof(*backend));
    if (NULL == backend) {
        return MPI_ERR_NO_MEM;
    }
    backend->native = native;
    backend->context = context;
    backend->capacity = capacity;
    backend->flush = flush;
    atomic_init(&backend->failed, false);
    backend->slots = calloc(capacity, sizeof(*backend->slots));
    int error = MPI_ERR_NO_MEM;
    if (NULL == backend->slots
        || CUDA_SUCCESS != cuMemHostAlloc((void **) &backend->words, (capacity + 1) * sizeof(uint32_t),
                                         CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE)) {
        goto fail;
    }
    error = MPI_ERR_UNSUPPORTED_OPERATION;
    if (CUDA_SUCCESS != cuMemHostGetDevicePointer(&backend->device_words, (void *) backend->words, 0)) {
        goto fail;
    }
    for (size_t i = 0; i <= capacity; ++i) {
        atomic_init(&backend->words[i], 0);
    }
    if (!atomic_is_lock_free(&backend->words[0])) {
        goto fail;
    }
    if (CUDA_SUCCESS != cuMemAlloc(&backend->device_error, sizeof(uint32_t))
        || CUDA_SUCCESS != cuMemsetD32(backend->device_error, MPI_SUCCESS, 1)
        || CUDA_SUCCESS != cuStreamCreate(&backend->error_stream, CU_STREAM_NON_BLOCKING)) {
        goto fail;
    }
    for (size_t i = 0; i < capacity; ++i) {
        struct ompi_stream_cuda_op *op = &backend->slots[i];
        op->gate = &backend->words[i + 1];
        op->device_gate = backend->device_words + (i + 1) * sizeof(uint32_t);
        if (CUDA_SUCCESS != cuEventCreate(&op->ready_event, CU_EVENT_DISABLE_TIMING)
            || CUDA_SUCCESS != cuEventCreate(&op->passed_event, CU_EVENT_DISABLE_TIMING)) {
            error = MPI_ERR_NO_MEM;
            goto fail;
        }
        op->next = backend->free;
        backend->free = op;
    }
    *output = backend;
    return MPI_SUCCESS;
fail:
    ompi_stream_cuda_destroy(backend);
    return error;
}

/* Only the wrapper's allocations are owned here; the native stream/context
 * remain the application's. The caller has drained all submitted GPU gates. */
void ompi_stream_cuda_destroy(struct ompi_stream_cuda *backend)
{
    if (NULL != backend->slots) {
        for (size_t i = 0; i < backend->capacity; ++i) {
            if (NULL != backend->slots[i].ready_event) {
                (void) cuEventDestroy(backend->slots[i].ready_event);
            }
            if (NULL != backend->slots[i].passed_event) {
                (void) cuEventDestroy(backend->slots[i].passed_event);
            }
        }
    }
    if (NULL != backend->error_stream) {
        (void) cuStreamDestroy(backend->error_stream);
    }
    if (0 != backend->device_error) {
        (void) cuMemFree(backend->device_error);
    }
    if (NULL != backend->words) {
        (void) cuMemFreeHost((void *) backend->words);
    }
    free(backend->slots);
    free(backend);
}

/* Reject capture before recording anything: replay needs fresh MPI state and
 * gate generations, which this first CUDA backend deliberately does not claim. */
int ompi_stream_cuda_check(struct ompi_stream_cuda *backend)
{
    CUcontext current;
    CUstreamCaptureStatus capture;
    if (CUDA_SUCCESS != cuCtxGetCurrent(&current) || current != backend->context) {
        return MPI_ERR_ARG;
    }
    if (CUDA_SUCCESS != cuStreamIsCapturing(backend->native, &capture)
        || CU_STREAM_CAPTURE_STATUS_NONE != capture) {
        return MPI_ERR_UNSUPPORTED_OPERATION;
    }
    return MPI_SUCCESS;
}

/* Enqueue the readiness marker, and for a blocking operation the gate, before
 * host return. Never recycle a gate merely because its CPU publisher has
 * signalled it: the GPU must have passed its trailing event. Partially recorded
 * failures quarantine the slot until host synchronization and open any gate
 * already submitted. */
int ompi_stream_cuda_prepare(struct ompi_stream_cuda *backend, bool blocking,
                             const void *buffer, MPIX_Stream_status *status,
                             struct ompi_stream_cuda_op **output)
{
    int error = ompi_stream_cuda_check(backend);
    if (MPI_SUCCESS != error) {
        return error;
    }
    if (atomic_load_explicit(&backend->failed, memory_order_acquire)) {
        return MPI_ERR_OTHER;
    }
    bool device_buffer = false;
    if (NULL != buffer) {
        CUmemorytype type;
        CUresult rc = cuPointerGetAttribute(&type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                                            (CUdeviceptr) (uintptr_t) buffer);
        if (CUDA_SUCCESS == rc && CU_MEMORYTYPE_DEVICE == type) {
            CUcontext context;
            unsigned int managed;
            if (CUDA_SUCCESS != cuPointerGetAttribute(&context, CU_POINTER_ATTRIBUTE_CONTEXT,
                                                      (CUdeviceptr) (uintptr_t) buffer)
                || context != backend->context
                || CUDA_SUCCESS != cuPointerGetAttribute(&managed, CU_POINTER_ATTRIBUTE_IS_MANAGED,
                                                          (CUdeviceptr) (uintptr_t) buffer)
                || managed) {
                return MPI_ERR_BUFFER;
            }
            if (0 != strcmp(opal_accelerator_base_selected_component.base_version.mca_component_name, "cuda")) {
                return MPI_ERR_UNSUPPORTED_OPERATION;
            }
            device_buffer = true;
        } else if (CUDA_SUCCESS != rc && CUDA_ERROR_INVALID_VALUE != rc) {
            return MPI_ERR_BUFFER;
        }
    }
    if (NULL != status) {
        CUdeviceptr device_status;
        /* Status is written by MPI's host worker; kernels use its device alias. */
        if (CUDA_SUCCESS != cuMemHostGetDevicePointer(&device_status, status, 0)) {
            return MPI_ERR_BUFFER;
        }
    }
    struct ompi_stream_cuda_op *op = backend->free;
    if (NULL == op) {
        return MPI_ERR_NO_MEM;
    }
    backend->free = op->next;
    op->blocking = blocking;
    op->device_buffer = device_buffer;
    op->ready = false;
    atomic_store_explicit(op->gate, 0, memory_order_release);
    /* Only a blocking operation holds later GPU work. A nonblocking one records
     * its readiness, so the worker starts it after earlier GPU work, and lets
     * later GPU work run: as with MPI, that work must not touch its buffers
     * until a wait, and the wait is the operation that holds the stream. */
    if (CUDA_SUCCESS != cuEventRecord(op->ready_event, backend->native)
        || (blocking
            && (CUDA_SUCCESS != cuStreamWaitValue32(backend->native, op->device_gate, 1, CU_STREAM_WAIT_VALUE_EQ)
                || CUDA_SUCCESS != cuEventRecord(op->passed_event, backend->native)))) {
        uint32_t expected = MPI_SUCCESS;
        if (atomic_compare_exchange_strong_explicit(&backend->words[0], &expected, MPI_ERR_OTHER,
                                                    memory_order_release, memory_order_relaxed)) {
            stream_cuda_publish_error(backend);
        }
        atomic_store_explicit(op->gate, 1, memory_order_release);
        op->orphan = true;
        atomic_store_explicit(&backend->failed, true, memory_order_release);
        return MPI_ERR_OTHER;
    }
    *output = op;
    return MPI_SUCCESS;
}

/* MPI progress may visit streams belonging to different CUDA contexts. Push
 * only while servicing a stream and restore the worker's prior context. */
int ompi_stream_cuda_enter(struct ompi_stream_cuda *backend)
{
    if (CUDA_SUCCESS != cuCtxPushCurrent(backend->context)) {
        atomic_store_explicit(&backend->failed, true, memory_order_release);
        return MPI_ERR_OTHER;
    }
    return MPI_SUCCESS;
}

/* Pair a successful worker context push without changing the submitter. */
void ompi_stream_cuda_leave(struct ompi_stream_cuda *backend)
{
    CUcontext previous;
    if (CUDA_SUCCESS != cuCtxPopCurrent(&previous)) {
        atomic_store_explicit(&backend->failed, true, memory_order_release);
    }
}

/* Event queries never wait on the worker. A broken CUDA context drains MPI
 * bookkeeping in error mode, without promising that remaining kernels run. */
int ompi_stream_cuda_ready(struct ompi_stream_cuda *backend,
                           struct ompi_stream_cuda_op *op, bool *ready)
{
    if (atomic_load_explicit(&backend->failed, memory_order_acquire)) {
        *ready = true;
        return MPI_ERR_OTHER;
    }
    CUresult rc = op->ready ? CUDA_SUCCESS : cuEventQuery(op->ready_event);
    *ready = CUDA_ERROR_NOT_READY != rc;
    if (CUDA_SUCCESS == rc) {
        op->ready = true;
        return MPI_SUCCESS;
    }
    if (CUDA_ERROR_NOT_READY == rc) {
        return MPI_SUCCESS;
    }
    atomic_store_explicit(&backend->failed, true, memory_order_release);
    return MPI_ERR_OTHER;
}

/* CPU publication opens a blocking operation's gate at terminal completion,
 * including communication errors. Nonblocking operations enqueue no gate, so
 * their publication at initiation/activation has no GPU waiter. */
void ompi_stream_cuda_publish(struct ompi_stream_cuda_op *op, bool terminal)
{
    if (op->blocking == terminal) {
        atomic_store_explicit(op->gate, 1, memory_order_release);
    }
}

/* Native receive completion alone is insufficient for already-queued kernels
 * on platforms requiring an explicit GPUDirect remote-write visibility flush. */
int ompi_stream_cuda_flush(struct ompi_stream_cuda *backend, struct ompi_stream_cuda_op *op)
{
    if (op->device_buffer && backend->flush
        && CUDA_SUCCESS != cuFlushGPUDirectRDMAWrites(CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX,
                                                     CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER)) {
        atomic_store_explicit(&backend->failed, true, memory_order_release);
        return MPI_ERR_OTHER;
    }
    return MPI_SUCCESS;
}

/* Called under the history lock only after MPI completion and queue passage.
 * Reuse follows GPU passage of the gate, or of the readiness event for an
 * ungated nonblocking operation, preventing a flag-reset/old-wait race. */
bool ompi_stream_cuda_retire(struct ompi_stream_cuda *backend, struct ompi_stream_cuda_op *op, bool drained)
{
    if (!drained
        && CUDA_SUCCESS != cuEventQuery(op->blocking ? op->passed_event : op->ready_event)) {
        return false;
    }
    op->next = backend->free;
    backend->free = op;
    return true;
}

/* Host drain includes ordinary kernels following the last MPIX operation.
 * On CUDA failure retain the allocations: their GPU lifetime is unproven. */
int ompi_stream_cuda_synchronize(struct ompi_stream_cuda *backend)
{
    int error = ompi_stream_cuda_check(backend);
    if (MPI_SUCCESS != error) {
        return error;
    }
    if (CUDA_SUCCESS != cuStreamSynchronize(backend->native)) {
        return MPI_ERR_OTHER;
    }
    for (size_t i = 0; i < backend->capacity; ++i) {
        struct ompi_stream_cuda_op *op = &backend->slots[i];
        if (op->orphan) {
            op->orphan = false;
            op->next = backend->free;
            backend->free = op;
        }
    }
    return MPI_SUCCESS;
}

/* Best-effort live error publication precedes release of completion gates. */
void ompi_stream_cuda_error(struct ompi_stream_cuda *backend, int error)
{
    atomic_store_explicit(&backend->words[0], (uint32_t) error, memory_order_release);
    stream_cuda_publish_error(backend);
}

/* Device word is borrowed with the stream's lifetime, and is read-only to kernels. */
const int *ompi_stream_cuda_error_pointer(struct ompi_stream_cuda *backend)
{
    return (const int *) (uintptr_t) backend->device_error;
}
#else
/* Keep the public API linkable in CPU-only and older-toolkit builds. No CUDA
 * object can be constructed, so all remaining backend hooks are unreachable. */
int ompi_stream_cuda_create(struct CUstream_st *native, size_t capacity,
                            struct ompi_stream_cuda **backend)
{
    (void) native; (void) capacity; (void) backend;
    return MPI_ERR_UNSUPPORTED_OPERATION;
}
#define OMPI_STREAM_CUDA_UNUSED __opal_attribute_unused__
void ompi_stream_cuda_destroy(struct ompi_stream_cuda *b OMPI_STREAM_CUDA_UNUSED) {}
int ompi_stream_cuda_check(struct ompi_stream_cuda *b OMPI_STREAM_CUDA_UNUSED) { return MPI_ERR_UNSUPPORTED_OPERATION; }
int ompi_stream_cuda_prepare(struct ompi_stream_cuda *b OMPI_STREAM_CUDA_UNUSED, bool blocking OMPI_STREAM_CUDA_UNUSED,
                             const void *buffer OMPI_STREAM_CUDA_UNUSED, MPIX_Stream_status *status OMPI_STREAM_CUDA_UNUSED,
                             struct ompi_stream_cuda_op **op OMPI_STREAM_CUDA_UNUSED) { return MPI_ERR_UNSUPPORTED_OPERATION; }
int ompi_stream_cuda_enter(struct ompi_stream_cuda *b OMPI_STREAM_CUDA_UNUSED) { return MPI_ERR_UNSUPPORTED_OPERATION; }
void ompi_stream_cuda_leave(struct ompi_stream_cuda *b OMPI_STREAM_CUDA_UNUSED) {}
int ompi_stream_cuda_ready(struct ompi_stream_cuda *b OMPI_STREAM_CUDA_UNUSED,
                           struct ompi_stream_cuda_op *op OMPI_STREAM_CUDA_UNUSED, bool *ready OMPI_STREAM_CUDA_UNUSED) { return MPI_ERR_UNSUPPORTED_OPERATION; }
void ompi_stream_cuda_publish(struct ompi_stream_cuda_op *op OMPI_STREAM_CUDA_UNUSED, bool terminal OMPI_STREAM_CUDA_UNUSED) {}
int ompi_stream_cuda_flush(struct ompi_stream_cuda *b OMPI_STREAM_CUDA_UNUSED,
                           struct ompi_stream_cuda_op *op OMPI_STREAM_CUDA_UNUSED) { return MPI_ERR_UNSUPPORTED_OPERATION; }
bool ompi_stream_cuda_retire(struct ompi_stream_cuda *b OMPI_STREAM_CUDA_UNUSED,
                             struct ompi_stream_cuda_op *op OMPI_STREAM_CUDA_UNUSED, bool drained OMPI_STREAM_CUDA_UNUSED) { return false; }
int ompi_stream_cuda_synchronize(struct ompi_stream_cuda *b OMPI_STREAM_CUDA_UNUSED) { return MPI_ERR_UNSUPPORTED_OPERATION; }
void ompi_stream_cuda_error(struct ompi_stream_cuda *b OMPI_STREAM_CUDA_UNUSED, int error OMPI_STREAM_CUDA_UNUSED) {}
const int *ompi_stream_cuda_error_pointer(struct ompi_stream_cuda *b OMPI_STREAM_CUDA_UNUSED) { return NULL; }
#endif
