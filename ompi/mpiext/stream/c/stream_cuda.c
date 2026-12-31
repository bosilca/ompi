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
#include <pthread.h>
#include "opal/mca/accelerator/base/base.h"
#include "opal/mca/base/mca_base_var.h"

/* How the worker learns that the GPU reached an operation's stream position.
 * A query of a completed event costs about a microsecond; a pending one, or a
 * load of a counter the GPU wrote, costs far less. Writing that counter costs
 * the submitting thread about a microsecond more than recording an event. */
enum {
    STREAM_CUDA_READY_EVENT,   /* query each operation's event */
    STREAM_CUDA_READY_SCAN,    /* one completed query marks a run of operations */
    STREAM_CUDA_READY_COUNTER, /* the GPU writes each operation's ticket */
};
static const mca_base_var_enum_value_t stream_cuda_readiness_values[] = {
    {STREAM_CUDA_READY_EVENT, "event"},
    {STREAM_CUDA_READY_SCAN, "scan"},
    {STREAM_CUDA_READY_COUNTER, "counter"},
    {0, NULL},
};
static pthread_once_t stream_cuda_parameters_once = PTHREAD_ONCE_INIT;
static int stream_cuda_readiness = STREAM_CUDA_READY_EVENT, stream_cuda_scan_window = 16;
static int stream_cuda_parameters_error = MPI_SUCCESS;

static void stream_cuda_register_parameters(void)
{
    mca_base_var_enum_t *enumerator = NULL;
    if (OPAL_SUCCESS != mca_base_var_enum_create("mpix_stream_cuda_readiness",
                                                 stream_cuda_readiness_values, &enumerator)
        || 0 > mca_base_var_register("ompi", "mpix", "stream", "cuda_readiness",
                                     "How the progress worker detects that a CUDA stream reached an "
                                     "operation: event (query each operation's event), scan (one "
                                     "completed event query marks every earlier operation ready), or "
                                     "counter (the GPU writes a sequence number the worker loads)",
                                     MCA_BASE_VAR_TYPE_INT, enumerator, 0, 0, OPAL_INFO_LVL_5,
                                     MCA_BASE_VAR_SCOPE_READONLY, &stream_cuda_readiness)
        || 0 > mca_base_var_register("ompi", "mpix", "stream", "cuda_scan_window",
                                     "Number of queued operations, starting with the oldest pending one, "
                                     "that a scan readiness check may query (must be positive)",
                                     MCA_BASE_VAR_TYPE_INT, NULL, 0, 0, OPAL_INFO_LVL_5,
                                     MCA_BASE_VAR_SCOPE_READONLY, &stream_cuda_scan_window)) {
        stream_cuda_parameters_error = MPI_ERR_OTHER;
    } else if (0 >= stream_cuda_scan_window) {
        stream_cuda_parameters_error = MPI_ERR_ARG;
    }
    if (NULL != enumerator) {
        OBJ_RELEASE(enumerator);
    }
}

/* An operation's readiness is the stream position of its mark: its own ticket
 * and event, or those of the operation it is contiguous with. The worker
 * advances ready_ticket past a mark before the marking operation can execute,
 * hence before its slot can be recycled, and tests ready_ticket before any
 * query: a contiguous operation never queries a re-recorded event. */
struct ompi_stream_cuda_op {
    struct ompi_stream_cuda_op *next;
    CUevent ready_event, passed_event, mark_event;
    _Atomic uint32_t *gate;
    CUdeviceptr device_gate;
    uint32_t ticket, mark;
    bool blocking, ready, device_buffer, orphan;
};
struct ompi_stream_cuda {
    CUstream native;
    CUcontext context;
    struct ompi_stream_cuda_op *slots, *free;
    size_t capacity;
    int readiness, scan_window;
    /* Tickets number operations in stream order and wrap. The submitter owns
     * submitted and the latest mark; published is read by the worker, which
     * owns ready_ticket, the newest position it knows the GPU has reached. */
    uint32_t submitted, mark;
    CUevent mark_event;
    bool marked;
    _Atomic uint32_t published, ready_ticket;
    /* Scan: the operation holding each in-flight ticket, indexed modulo the
     * capacity. Slots retire in ticket order, so an entry is not reused while
     * its ticket can still be scanned. */
    struct ompi_stream_cuda_op **tickets;
    /* words[0] is the host copy of the sticky error, words[1..capacity] are
     * gates, and words[capacity + 1] is the GPU-written ticket counter. */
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

/* Wrap-safe ordering: fewer than 2^31 tickets are ever in flight. */
static inline bool stream_cuda_ticket_reached(uint32_t reached, uint32_t ticket)
{
    return 0 <= (int32_t) (reached - ticket);
}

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
    if (capacity >= INT32_MAX || capacity > SIZE_MAX / sizeof(struct ompi_stream_cuda_op)) {
        return MPI_ERR_NO_MEM;
    }
    pthread_once(&stream_cuda_parameters_once, stream_cuda_register_parameters);
    if (MPI_SUCCESS != stream_cuda_parameters_error) {
        return stream_cuda_parameters_error;
    }
    struct ompi_stream_cuda *backend = calloc(1, sizeof(*backend));
    if (NULL == backend) {
        return MPI_ERR_NO_MEM;
    }
    backend->native = native;
    backend->context = context;
    backend->capacity = capacity;
    backend->readiness = stream_cuda_readiness;
    backend->scan_window = stream_cuda_scan_window;
    backend->flush = flush;
    atomic_init(&backend->failed, false);
    atomic_init(&backend->published, 0);
    atomic_init(&backend->ready_ticket, 0);
    backend->slots = calloc(capacity, sizeof(*backend->slots));
    int error = MPI_ERR_NO_MEM;
    if (NULL == backend->slots
        || (STREAM_CUDA_READY_SCAN == backend->readiness
            && NULL == (backend->tickets = calloc(capacity, sizeof(*backend->tickets))))
        || CUDA_SUCCESS != cuMemHostAlloc((void **) &backend->words, (capacity + 2) * sizeof(uint32_t),
                                         CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE)) {
        goto fail;
    }
    error = MPI_ERR_UNSUPPORTED_OPERATION;
    if (CUDA_SUCCESS != cuMemHostGetDevicePointer(&backend->device_words, (void *) backend->words, 0)) {
        goto fail;
    }
    for (size_t i = 0; i <= capacity + 1; ++i) {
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
    free(backend->tickets);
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
int ompi_stream_cuda_prepare(struct ompi_stream_cuda *backend, bool blocking, bool contiguous,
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
    op->ticket = backend->submitted + 1;
    atomic_store_explicit(op->gate, 0, memory_order_release);
    /* Only a blocking operation holds later GPU work. A nonblocking one marks
     * its readiness, so the worker starts it after earlier GPU work, and lets
     * later GPU work run: as with MPI, that work must not touch its buffers
     * until a wait, and the wait is the operation that holds the stream.
     * A contiguous operation reuses the previous mark. A gate is work on the
     * stream, so an operation following a blocking one always records. */
    bool share = contiguous && backend->marked;
    op->mark = share ? backend->mark : op->ticket;
    op->mark_event = share ? backend->mark_event : op->ready_event;
    CUresult marked = CUDA_SUCCESS;
    if (!share) {
        marked = STREAM_CUDA_READY_COUNTER == backend->readiness
            ? cuStreamWriteValue32(backend->native,
                                   backend->device_words + (backend->capacity + 1) * sizeof(uint32_t),
                                   op->ticket, 0)
            : cuEventRecord(op->ready_event, backend->native);
    }
    if (CUDA_SUCCESS != marked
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
    backend->submitted = op->ticket;
    backend->mark = op->mark;
    backend->mark_event = op->mark_event;
    backend->marked = !blocking;
    if (STREAM_CUDA_READY_SCAN == backend->readiness) {
        backend->tickets[op->ticket % backend->capacity] = op;
    }
    atomic_store_explicit(&backend->published, op->ticket, memory_order_release);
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

/* Events complete in stream order: once the head operation is ready, find the
 * newest completed event in the window and mark every ticket up to it. Pending
 * queries are cheap, so scan downward from the newest candidate. */
static CUresult stream_cuda_scan(struct ompi_stream_cuda *backend, struct ompi_stream_cuda_op *op)
{
    CUresult rc = cuEventQuery(op->mark_event);
    if (CUDA_SUCCESS != rc) {
        return rc;
    }
    uint32_t ticket = op->ticket;
    uint32_t newest = atomic_load_explicit(&backend->published, memory_order_acquire);
    uint32_t horizon = ticket + (uint32_t) backend->scan_window - 1;
    if (stream_cuda_ticket_reached(horizon, newest)) {
        horizon = newest;
    }
    /* A candidate whose mark is already covered may name a recycled event; its
     * query can only answer late, and the downward scan then moves on. */
    for (uint32_t candidate = horizon; candidate != ticket; --candidate) {
        CUresult scanned = cuEventQuery(backend->tickets[candidate % backend->capacity]->mark_event);
        if (CUDA_SUCCESS == scanned) {
            ticket = candidate;
            break;
        }
        if (CUDA_ERROR_NOT_READY != scanned) {
            return scanned;
        }
    }
    atomic_store_explicit(&backend->ready_ticket, ticket, memory_order_relaxed);
    return CUDA_SUCCESS;
}

/* Readiness checks never wait on the worker. A broken CUDA context drains MPI
 * bookkeeping in error mode, without promising that remaining kernels run. */
int ompi_stream_cuda_ready(struct ompi_stream_cuda *backend,
                           struct ompi_stream_cuda_op *op, bool *ready)
{
    if (atomic_load_explicit(&backend->failed, memory_order_acquire)) {
        *ready = true;
        return MPI_ERR_OTHER;
    }
    CUresult rc = CUDA_SUCCESS;
    if (!op->ready
        && !stream_cuda_ticket_reached(atomic_load_explicit(&backend->ready_ticket, memory_order_relaxed),
                                       op->mark)) {
        uint32_t reached = op->mark;
        if (STREAM_CUDA_READY_COUNTER == backend->readiness) {
            reached = atomic_load_explicit(&backend->words[backend->capacity + 1], memory_order_acquire);
            rc = stream_cuda_ticket_reached(reached, op->mark) ? CUDA_SUCCESS : CUDA_ERROR_NOT_READY;
        } else if (STREAM_CUDA_READY_SCAN == backend->readiness) {
            rc = stream_cuda_scan(backend, op);
        } else {
            rc = cuEventQuery(op->mark_event);
        }
        if (CUDA_SUCCESS == rc && STREAM_CUDA_READY_SCAN != backend->readiness) {
            atomic_store_explicit(&backend->ready_ticket, reached, memory_order_relaxed);
        }
    }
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
 * Reuse follows GPU passage of the gate, or of the readiness mark for an
 * ungated nonblocking operation, preventing a flag-reset/old-wait race. The
 * worker observed that mark before executing the operation. */
bool ompi_stream_cuda_retire(struct ompi_stream_cuda *backend, struct ompi_stream_cuda_op *op, bool drained)
{
    if (!drained && (op->blocking ? CUDA_SUCCESS != cuEventQuery(op->passed_event) : !op->ready)) {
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
                             bool contiguous OMPI_STREAM_CUDA_UNUSED, const void *buffer OMPI_STREAM_CUDA_UNUSED, MPIX_Stream_status *status OMPI_STREAM_CUDA_UNUSED,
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
