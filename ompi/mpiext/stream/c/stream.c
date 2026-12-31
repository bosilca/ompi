/* -*- Mode: C; c-basic-offset:4 ; indent-tabs-mode:nil -*- */
/*
 * Copyright (c) 2026      NVIDIA Corporation. All rights reserved.
 * $COPYRIGHT$
 * $HEADER$
 * SPDX-License-Identifier: BSD-3-Clause-Open-MPI
 */
#include "ompi_config.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include "opal/mca/base/mca_base_var.h"
#include "opal/runtime/opal_progress.h"
#include "ompi/communicator/communicator.h"
#include "ompi/datatype/ompi_datatype.h"
#include "ompi/errhandler/errhandler.h"
#include "ompi/mca/pml/pml.h"
#include "ompi/request/request.h"
#include "ompi/mpiext/stream/c/mpiext_stream_c.h"
#include "ompi/mpiext/stream/c/stream_sync.h"
#include "ompi/mpiext/stream/c/stream_cuda.h"
#if defined(PLATFORM_OS_LINUX)
#include <sys/prctl.h>
#endif

enum stream_kind { STREAM_SEND, STREAM_RECV, STREAM_CALLBACK, STREAM_JOIN };

/* Build with -DOMPI_MPIX_STREAM_NVTX=1 to annotate the worker threads for
 * Nsight Systems: marks when an operation is found ready, started, passed or
 * completed, and ranges around CUDA readiness queries and OPAL progress.
 * Requires the NVTX v3 headers (shipped with the CUDA toolkit). */
#ifndef OMPI_MPIX_STREAM_NVTX
#define OMPI_MPIX_STREAM_NVTX 0
#endif
#if OMPI_MPIX_STREAM_NVTX
#include <stdio.h>
#include <nvtx3/nvToolsExt.h>
static void stream_nvtx_mark(const char *what, enum stream_kind kind, size_t sequence,
                             uint32_t color)
{
    static const char *names[] = {"send", "recv", "callback", "join"};
    char message[64];
    snprintf(message, sizeof(message), "%s %s #%zu", what, names[kind], sequence);
    nvtxEventAttributes_t attributes = {
        .version = NVTX_VERSION, .size = NVTX_EVENT_ATTRIB_STRUCT_SIZE,
        .colorType = NVTX_COLOR_ARGB, .color = color,
        .messageType = NVTX_MESSAGE_TYPE_ASCII, .message.ascii = message,
    };
    nvtxMarkEx(&attributes);
}
#define STREAM_NVTX_MARK(what, request, color) \
    stream_nvtx_mark(what, (request)->kind, (request)->sequence, color)
#define STREAM_NVTX_PUSH(name) nvtxRangePushA(name)
#define STREAM_NVTX_POP() nvtxRangePop()
#else
#define STREAM_NVTX_MARK(what, request, color) do { } while (0)
#define STREAM_NVTX_PUSH(name) do { } while (0)
#define STREAM_NVTX_POP() do { } while (0)
#endif

/* The producer installs immutable edges before publishing a dependent. Closing
 * a prerequisite's list atomically handles completion racing subscription. */
struct stream_dependency {
    MPIX_Stream_request request, dependent;
    struct stream_dependency *next;
};
static struct stream_dependency stream_closed;

struct MPIX_Stream_request_handle {
    struct MPIX_Stream_request_handle *next, *notify_next, *ordered_next;
    MPIX_Stream owner;
    size_t references, sequence, other_sequence, fence_target;
    atomic_size_t remaining;
    atomic_bool executed, complete;
    atomic_int error;
    bool exported, blocking, posted, reported, revoked, contiguous;
    enum stream_kind kind;
    struct stream_dependency *dependencies;
    _Atomic(struct stream_dependency *) dependents;
    struct stream_dependency inline_dependency;
    size_t dependency_count;
    ompi_request_t *mpi_request;
    struct ompi_stream_cuda_op *cuda;
    MPI_Comm comm;
    MPI_Datatype datatype;
    void *buffer;
    int count, peer, tag;
    MPIX_Stream_status *status;
    MPIX_Stream_callback_fn *callback;
    void *context;
};

/* Each ring has one producer (the submitting thread) and one consumer. Queue
 * storage is bounded by stream capacity; descriptors keep their history ref
 * until execution AND completion permit producer-side reclamation. */
struct stream_queue {
    MPIX_Stream_request *slots;
    atomic_size_t head, tail;
};

struct MPIX_Stream_handle {
    /* Only submission/reclamation and explicit capacity queries use this lock.
     * Neither worker takes it to execute, complete, or cross a queue gate. */
    pthread_mutex_t history_lock;
    pthread_t owner, executor;
    struct ompi_stream_cuda *cuda;
    atomic_bool cuda_drained;
    struct MPIX_Stream_handle *progress_next;
    struct stream_queue cpu, mpi, fences;
    struct stream_sync work, drained;
    MPIX_Stream_request head, tail, free_requests;
    MPIX_Stream_request cpu_current, mpi_current, active, ordered_head, ordered_tail;
    atomic_size_t cpu_passed, mpi_passed, completed_prefix, reclaim_sequence, pending, used;
    size_t submitted, last_cpu, last_mpi, capacity, exported;
    atomic_bool stop;
    atomic_int error;
    bool registered, detaching, synchronous, executing_inline;
};

/* This registry lock protects attachment, detachment and worker lifetime pins.
 * It does not protect queue execution or dependencies, or span MPI/callbacks.
 * The worker stays active until the last registered stream is destroyed. */
static struct {
    pthread_mutex_t mutex;
    pthread_cond_t changed;
    pthread_t thread;
    MPIX_Stream head, current;
    bool stopping;
} stream_progress_state = {
    .mutex = PTHREAD_MUTEX_INITIALIZER,
    .changed = PTHREAD_COND_INITIALIZER,
};
static struct MPIX_Stream_request_handle fence_selector;
const MPIX_Stream_request MPIX_STREAM_REQUEST_FENCE = &fence_selector;

static pthread_once_t stream_parameters_once = PTHREAD_ONCE_INIT;
/* Short gates usually resolve while polling; a longer fallback limits timer
 * syscall traffic when a stream remains idle or awaits remote communication. */
static int stream_spin_us = 10, stream_sleep_ns = 50000, stream_timer_slack_ns = 1;
static int stream_parameters_error = MPI_SUCCESS;

/* Register immutable process-wide executor tuning on first asynchronous create.
 * Host drains keep their event wait; OPAL still owns MPI-worker yielding. */
static void stream_register_parameters(void)
{
    if (0 > mca_base_var_register("ompi", "mpix", "stream", "spin_us",
                                  "Executor polling timeout in microseconds before timer sleeps (0 skips polling)",
                                  MCA_BASE_VAR_TYPE_INT, NULL, 0, 0, OPAL_INFO_LVL_5,
                                  MCA_BASE_VAR_SCOPE_READONLY, &stream_spin_us)
        || 0 > mca_base_var_register("ompi", "mpix", "stream", "sleep_ns",
                                     "Executor nanosleep interval in nanoseconds after polling expires (must be positive)",
                                     MCA_BASE_VAR_TYPE_INT, NULL, 0, 0, OPAL_INFO_LVL_5,
                                     MCA_BASE_VAR_SCOPE_READONLY, &stream_sleep_ns)
        || 0 > mca_base_var_register("ompi", "mpix", "stream", "timer_slack_ns",
                                     "Linux executor timer slack in nanoseconds (0 preserves inherited slack; ignored elsewhere)",
                                     MCA_BASE_VAR_TYPE_INT, NULL, 0, 0, OPAL_INFO_LVL_5,
                                     MCA_BASE_VAR_SCOPE_READONLY, &stream_timer_slack_ns)) {
        stream_parameters_error = MPI_ERR_OTHER;
    } else if (0 > stream_spin_us || 0 >= stream_sleep_ns || 0 > stream_timer_slack_ns) {
        stream_parameters_error = MPI_ERR_ARG;
    }
}

/* Submission errors use the existing MPI error-handler convention. */
static int stream_error(MPI_Comm comm, int error, const char *function)
{
    if (MPI_SUCCESS == error) {
        return MPI_SUCCESS;
    }
    if (NULL == comm || ompi_comm_invalid(comm)) {
        return OMPI_ERRHANDLER_NOHANDLE_INVOKE(error, function);
    }
    return OMPI_ERRHANDLER_INVOKE(comm, error, function);
}

/* All allocation, exported references and queue production belong to one host. */
static int stream_owned(MPIX_Stream stream)
{
    if (NULL == stream) {
        return MPI_ERR_ARG;
    }
    return pthread_equal(stream->owner, pthread_self()) ? MPI_SUCCESS : MPI_ERR_OTHER;
}

/* Release/acquire publication makes the descriptor and its ring slot visible
 * together. A reserved history slot guarantees room in every individual ring. */
static void stream_queue_push(struct stream_queue *queue, size_t capacity,
                              MPIX_Stream_request request)
{
    size_t tail = atomic_load_explicit(&queue->tail, memory_order_relaxed);
    assert(tail - atomic_load_explicit(&queue->head, memory_order_acquire) < capacity);
    queue->slots[tail % capacity] = request;
    atomic_store_explicit(&queue->tail, tail + 1, memory_order_release);
}

/* The consumer owns head; it does not remove a prefix subscription until ready. */
static MPIX_Stream_request stream_queue_peek(struct stream_queue *queue, size_t capacity)
{
    size_t head = atomic_load_explicit(&queue->head, memory_order_relaxed);
    if (head == atomic_load_explicit(&queue->tail, memory_order_acquire)) {
        return NULL;
    }
    return queue->slots[head % capacity];
}

/* Reuse descriptors under history_lock, after all worker accesses end. */
static void stream_release(MPIX_Stream_request request)
{
    if (0 != --request->references) {
        return;
    }
    assert(0 == request->dependency_count);
    if (NULL != request->comm) {
        OBJ_RELEASE(request->comm);
    }
    request->next = request->owner->free_requests;
    request->owner->free_requests = request;
}

/* A blocking join grants capacity reclamation; submission or a capacity query
 * carries it out under history_lock. Native-prefix publication also protects
 * descriptors still linked in the communication worker's ordered list. */
static void stream_reclaim(MPIX_Stream stream, size_t through)
{
    while (NULL != stream->head && stream->head->sequence <= through) {
        MPIX_Stream_request request = stream->head;
        if (!atomic_load_explicit(&request->executed, memory_order_acquire)
            || !atomic_load_explicit(&request->complete, memory_order_acquire)
            || ((STREAM_SEND == request->kind || STREAM_RECV == request->kind)
                && request->sequence > atomic_load_explicit(&stream->completed_prefix,
                                                            memory_order_acquire))) {
            break;
        }
        if (NULL != request->cuda) {
            if (!ompi_stream_cuda_retire(stream->cuda, request->cuda, stream->cuda_drained)) {
                break;
            }
            request->cuda = NULL;
        }
        stream->head = request->next;
        for (size_t i = 0; i < request->dependency_count; ++i) {
            stream_release(request->dependencies[i].request);
        }
        if (request->dependencies != &request->inline_dependency) {
            free(request->dependencies);
        }
        request->dependencies = NULL;
        request->dependency_count = 0;
        atomic_fetch_sub_explicit(&stream->used, 1, memory_order_relaxed);
        stream_release(request);
    }
    if (NULL == stream->head) {
        stream->tail = NULL;
    }
}

/* Inputs can finish on either worker. The last decrement releases a ready join
 * or a start dependency. An activation count prevents nonblocking joins from
 * completing before their position in the execution queue has been reached. */
static void stream_dependency_done(MPIX_Stream_request request, int error,
                                   MPIX_Stream_request *ready)
{
    if (MPI_SUCCESS != error) {
        int expected = MPI_SUCCESS;
        atomic_compare_exchange_strong_explicit(&request->error, &expected, error,
                                               memory_order_relaxed, memory_order_relaxed);
    }
    if (1 == atomic_fetch_sub_explicit(&request->remaining, 1, memory_order_acq_rel)) {
        if (STREAM_JOIN == request->kind && !request->blocking) {
            request->notify_next = *ready;
            *ready = request;
        } else if (STREAM_JOIN == request->kind) {
            stream_sync_signal(&request->owner->work);
        }
    }
}

/* Close subscriptions exactly once, then deliver counters iteratively so long
 * dependency DAGs do not recurse. All edge accesses precede complete publication.
 * Neither completion nor notification takes a queue/history mutex. */
static void stream_complete(MPIX_Stream_request ready)
{
    while (NULL != ready) {
        MPIX_Stream_request request = ready;
        ready = request->notify_next;
        MPIX_Stream stream = request->owner;
        int expected = MPI_SUCCESS;
        atomic_compare_exchange_strong_explicit(&request->error, &expected,
                                               atomic_load_explicit(&stream->error, memory_order_acquire),
                                               memory_order_relaxed, memory_order_relaxed);
        int error = atomic_load_explicit(&request->error, memory_order_relaxed);
        if (NULL != request->cuda) {
            ompi_stream_cuda_publish(request->cuda, true);
        }
        STREAM_NVTX_MARK(NULL != request->cuda && request->blocking ? "done+gate" : "done",
                         request, NULL != request->cuda && request->blocking ? 0xffd62728 : 0xff2ca02c);
        struct stream_dependency *edge = atomic_exchange_explicit(&request->dependents,
                                                                 &stream_closed, memory_order_acq_rel);
        assert(&stream_closed != edge);
        while (NULL != edge) {
            struct stream_dependency *next = edge->next;
            stream_dependency_done(edge->dependent, error, &ready);
            edge = next;
        }
        atomic_store_explicit(&request->complete, true, memory_order_release);
        /* Do not touch request after publication: the producer may retire it. */
        if (1 == atomic_fetch_sub_explicit(&stream->pending, 1, memory_order_acq_rel)) {
            stream_sync_signal(&stream->drained);
        }
    }
}

/* Publish sticky error state before invoking the handler. Failure still retires
 * operations and releases gates, allowing callbacks and host recovery to run. */
static void stream_execution_error(MPIX_Stream stream, MPI_Comm comm, int error)
{
    int expected = MPI_SUCCESS;
    atomic_compare_exchange_strong_explicit(&stream->error, &expected,
                                           ompi_errcode_get_mpi_code(error),
                                           memory_order_release, memory_order_relaxed);
    if (NULL != stream->cuda) {
        ompi_stream_cuda_error(stream->cuda, atomic_load_explicit(&stream->error, memory_order_acquire));
    }
#if OPAL_ENABLE_FT_MPI
    if (NULL != comm && ompi_ftmpi_enabled) {
        (void) ompi_comm_revoke_internal(comm);
    }
#endif
    (void) stream_error(NULL != comm ? comm : MPI_COMM_SELF, error, "MPIX stream execution");
}

/* Native initiation belongs only to the communication worker (or inline owner). */
static int stream_start(MPIX_Stream_request request)
{
    if (MPI_PROC_NULL == request->peer) {
        request->mpi_request = &ompi_request_empty;
        return MPI_SUCCESS;
    }
    if (STREAM_RECV == request->kind) {
        return MCA_PML_CALL(irecv(request->buffer, request->count, request->datatype,
                                  request->peer, request->tag, request->comm,
                                  &request->mpi_request));
    }
    return MCA_PML_CALL(isend(request->buffer, request->count, request->datatype,
                              request->peer, request->tag, MCA_PML_BASE_SEND_STANDARD,
                              request->comm, &request->mpi_request));
}

/* Poll only active native requests. List ownership is private to this worker;
 * completion closes dependencies after unlinking and publishing receive status. */
static void stream_poll(MPIX_Stream stream)
{
    MPIX_Stream_request *link = &stream->active;
    while (NULL != *link) {
        MPIX_Stream_request request = *link;
        bool revoke = MPI_SUCCESS != atomic_load_explicit(&stream->error, memory_order_acquire)
                      && !request->revoked;
        request->revoked |= revoke;
#if OPAL_ENABLE_FT_MPI
        if (revoke && ompi_ftmpi_enabled) {
            (void) ompi_comm_revoke_internal(request->comm);
        }
#endif
        /* Testing an unfinished request calls opal_progress; the worker already
         * progresses once per pass, so test only finished requests. Under ULFM
         * the failure check completes requests that can no longer finish. */
        bool finished = REQUEST_COMPLETE(request->mpi_request);
#if OPAL_ENABLE_FT_MPI
        finished = finished || ompi_request_is_failed(request->mpi_request);
#endif
        if (!finished) {
            link = &request->notify_next;
            continue;
        }
        int complete = 0;
        ompi_status_public_t status;
        int error = ompi_request_test(&request->mpi_request, &complete, &status);
        if (MPI_SUCCESS != error && !request->reported) {
            request->reported = true;
            stream_execution_error(stream, request->comm, error);
        }
        if (!complete) {
            link = &request->notify_next;
            continue;
        }
        if (MPI_REQUEST_NULL != request->mpi_request) {
            (void) ompi_request_free(&request->mpi_request);
        }
        *link = request->notify_next;
        request->notify_next = NULL;
        if (MPI_SUCCESS == error) {
            error = atomic_load_explicit(&stream->error, memory_order_acquire);
        }
        if (MPI_SUCCESS == error && STREAM_RECV == request->kind && NULL != request->cuda) {
            error = ompi_stream_cuda_flush(stream->cuda, request->cuda);
            if (MPI_SUCCESS != error) {
                stream_execution_error(stream, request->comm, error);
            }
        }
        if (MPI_SUCCESS == error && STREAM_RECV == request->kind && NULL != request->status) {
            *request->status = (MPIX_Stream_status) {
                .source = status.MPI_SOURCE, .tag = status.MPI_TAG,
                .type = request->datatype->d_f_to_c_index, .length = status._ucount,
            };
        }
        atomic_store_explicit(&request->error, error, memory_order_relaxed);
        stream_complete(request);
    }
}

/* Advance the ordered native prefix once per operation, without fence arrays.
 * Prefix subscribers form a producer/worker ring and are satisfied in order. */
static void stream_prefix(MPIX_Stream stream)
{
    size_t prefix = atomic_load_explicit(&stream->completed_prefix, memory_order_relaxed);
    while (NULL != stream->ordered_head
           && atomic_load_explicit(&stream->ordered_head->complete, memory_order_acquire)) {
        MPIX_Stream_request request = stream->ordered_head;
        prefix = request->sequence;
        stream->ordered_head = request->ordered_next;
    }
    if (NULL == stream->ordered_head) {
        stream->ordered_tail = NULL;
    }
    atomic_store_explicit(&stream->completed_prefix, prefix, memory_order_release);
    MPIX_Stream_request request;
    while (NULL != (request = stream_queue_peek(&stream->fences, stream->capacity))
           && request->fence_target <= prefix) {
        atomic_fetch_add_explicit(&stream->fences.head, 1, memory_order_release);
        MPIX_Stream_request ready = NULL;
        stream_dependency_done(request, atomic_load_explicit(&stream->error, memory_order_acquire),
                               &ready);
        stream_complete(ready);
    }
}

/* CUDA readiness is an event query, never a worker-side wait. Context failure
 * enters error mode once, then lets accepted MPI bookkeeping drain locally. */
static bool stream_cuda_ready(MPIX_Stream stream, MPIX_Stream_request request)
{
    bool ready = true;
    STREAM_NVTX_PUSH("query");
    int error = ompi_stream_cuda_ready(stream->cuda, request->cuda, &ready);
    STREAM_NVTX_POP();
    if (ready) {
        STREAM_NVTX_MARK("ready", request, 0xff8c564b);
    }
    if (MPI_SUCCESS != error && MPI_SUCCESS == atomic_load_explicit(&stream->error, memory_order_acquire)) {
        stream_execution_error(stream, request->comm, error);
    }
    return ready;
}

/* Consume CPU operations independently. A cross-queue gate waits for initiation
 * passage, while blocking joins additionally wait for completion counters. */
static bool stream_execute_one(MPIX_Stream stream)
{
    MPIX_Stream_request request = stream->cpu_current;
    if (NULL == request) {
        request = stream_queue_peek(&stream->cpu, stream->capacity);
        if (NULL == request) {
            return false;
        }
        atomic_fetch_add_explicit(&stream->cpu.head, 1, memory_order_release);
        stream->cpu_current = request;
    }
    if (request->other_sequence > atomic_load_explicit(&stream->mpi_passed, memory_order_acquire)
        || (STREAM_JOIN == request->kind && request->blocking
            && 0 != atomic_load_explicit(&request->remaining, memory_order_acquire))) {
        return false;
    }
    if (NULL != request->cuda && !stream_cuda_ready(stream, request)) {
        return false;
    }
    size_t sequence = request->sequence;
    bool reclaim = STREAM_JOIN == request->kind && request->blocking;
    STREAM_NVTX_MARK("pass", request, 0xffff7f0e);
    if (STREAM_CALLBACK == request->kind) {
        int error = request->callback(request->context);
        if (MPI_SUCCESS != error) {
            stream_execution_error(stream, NULL, error);
        }
        atomic_store_explicit(&request->error, error, memory_order_relaxed);
        stream_complete(request);
    } else if (request->blocking) {
        stream_complete(request);
    } else {
        MPIX_Stream_request ready = NULL;
        stream_dependency_done(request, MPI_SUCCESS, &ready);
        stream_complete(ready);
    }
    if (NULL != request->cuda) {
        ompi_stream_cuda_publish(request->cuda, false);
    }
    stream->cpu_current = NULL;
    atomic_store_explicit(&request->executed, true, memory_order_release);
    if (reclaim) {
        atomic_store_explicit(&stream->reclaim_sequence, sequence, memory_order_release);
    }
    atomic_store_explicit(&stream->cpu_passed, sequence, memory_order_release);
    if (NULL == stream_queue_peek(&stream->cpu, stream->capacity)) {
        stream_sync_signal(&stream->drained);
    }
    return true;
}

/* A stalled executor polls its notification for a bounded interval, then uses
 * nanosleep until notified. Arming before querying closes submission/completion
 * races without registering a condition waiter on the communication path. */
static void *stream_execute(void *context)
{
    MPIX_Stream stream = context;
#if defined(PLATFORM_OS_LINUX)
    /* Inherited timer coalescing can dwarf a short requested sleep. This hint
     * affects only this executor; if unsupported, retain the kernel policy. */
    if (0 < stream_timer_slack_ns) {
        (void) prctl(PR_SET_TIMERSLACK, (unsigned long) stream_timer_slack_ns, 0UL, 0UL, 0UL);
    }
#endif
    for (;;) {
        stream_sync_arm(&stream->work);
        while (stream_execute_one(stream)) {
        }
        if (atomic_load_explicit(&stream->stop, memory_order_acquire)) {
            return NULL;
        }
        stream_sync_wait_poll(&stream->work, stream_spin_us, stream_sleep_ns);
    }
}

/* Service one communication queue without ever waiting on its CPU gate. Later
 * streams and OPAL progress remain runnable while this queue is held. */
static void stream_progress_one(MPIX_Stream stream)
{
    stream_poll(stream);
    stream_prefix(stream);
    bool advanced = false;
    for (;;) {
        MPIX_Stream_request request = stream->mpi_current;
        if (NULL == request) {
            request = stream_queue_peek(&stream->mpi, stream->capacity);
            if (NULL == request) {
                break;
            }
            atomic_fetch_add_explicit(&stream->mpi.head, 1, memory_order_release);
            stream->mpi_current = request;
        }
        if (request->other_sequence > atomic_load_explicit(&stream->cpu_passed, memory_order_acquire)
            || 0 != atomic_load_explicit(&request->remaining, memory_order_acquire)) {
            break;
        }
        if (!request->posted && NULL != request->cuda && !stream_cuda_ready(stream, request)) {
            break;
        }
        if (!request->posted) {
            request->posted = true;
            if (NULL == stream->ordered_tail) {
                stream->ordered_head = request;
            } else {
                stream->ordered_tail->ordered_next = request;
            }
            stream->ordered_tail = request;
            int error = atomic_load_explicit(&stream->error, memory_order_acquire);
            if (MPI_SUCCESS == error) {
                STREAM_NVTX_MARK("start", request, 0xff1f77b4);
                error = stream_start(request);
                if (MPI_SUCCESS != error) {
                    stream_execution_error(stream, request->comm, error);
                }
            } else {
#if OPAL_ENABLE_FT_MPI
                if (ompi_ftmpi_enabled) {
                    (void) ompi_comm_revoke_internal(request->comm);
                }
#endif
            }
            if (MPI_SUCCESS == error) {
                request->notify_next = stream->active;
                stream->active = request;
            } else {
                atomic_store_explicit(&request->error, error, memory_order_relaxed);
                stream_complete(request);
            }
        }
        if (request->blocking && !atomic_load_explicit(&request->complete, memory_order_acquire)) {
            break;
        }
        if (NULL != request->cuda) {
            ompi_stream_cuda_publish(request->cuda, false);
        }
        size_t sequence = request->sequence;
        stream->mpi_current = NULL;
        atomic_store_explicit(&request->executed, true, memory_order_release);
        atomic_store_explicit(&stream->mpi_passed, sequence, memory_order_release);
        advanced = true;
    }
    stream_prefix(stream);
    if (advanced) {
        stream_sync_signal(&stream->work);
    }
    if (0 == atomic_load_explicit(&stream->pending, memory_order_acquire)) {
        stream_sync_signal(&stream->drained);
    }
}

/* One shared worker initiates/tests native MPI. Queue queries are atomic; only
 * registry lifetime pins require its existing process-wide mutex. Idle streams
 * are skipped, and OPAL remains the sole authority for progress yielding. */
static void *stream_progress(void *context)
{
    (void) context;
    pthread_mutex_lock(&stream_progress_state.mutex);
    while (NULL != stream_progress_state.head) {
        bool progressed = false;
        for (MPIX_Stream stream = stream_progress_state.head; NULL != stream;
             stream = stream->progress_next) {
            if (stream->detaching
                || (NULL == stream->active && NULL == stream->mpi_current
                    && NULL == stream_queue_peek(&stream->mpi, stream->capacity)
                    && NULL == stream_queue_peek(&stream->fences, stream->capacity)
                    && (NULL == stream->cuda || (NULL == stream->cpu_current
                        && NULL == stream_queue_peek(&stream->cpu, stream->capacity))))) {
                continue;
            }
            stream_progress_state.current = stream;
            pthread_mutex_unlock(&stream_progress_state.mutex);
            if (NULL == stream->cuda) {
                stream_progress_one(stream);
            } else {
                bool entered = MPI_SUCCESS == ompi_stream_cuda_enter(stream->cuda);
                if (!entered && MPI_SUCCESS == atomic_load_explicit(&stream->error, memory_order_acquire)) {
                    stream_execution_error(stream, NULL, MPI_ERR_OTHER);
                }
                /* CUDA executes kernels. The shared worker activates joins as
                 * their GPU positions become ready; no CPU executor is created. */
                while (stream_execute_one(stream)) {
                }
                stream_progress_one(stream);
                if (entered) {
                    /* CUDA-aware transports may need a current context during
                     * OPAL callbacks as well as during native initiation. */
                    STREAM_NVTX_PUSH("opal_progress");
                    (void) opal_progress();
                    STREAM_NVTX_POP();
                    progressed = true;
                    ompi_stream_cuda_leave(stream->cuda);
                }
            }
            pthread_mutex_lock(&stream_progress_state.mutex);
            stream_progress_state.current = NULL;
            if (stream->detaching) {
                pthread_cond_broadcast(&stream_progress_state.changed);
            }
        }
        pthread_mutex_unlock(&stream_progress_state.mutex);
        if (!progressed) {
            STREAM_NVTX_PUSH("opal_progress idle");
            (void) opal_progress();
            STREAM_NVTX_POP();
        }
        pthread_mutex_lock(&stream_progress_state.mutex);
    }
    pthread_mutex_unlock(&stream_progress_state.mutex);
    return NULL;
}

/* Compile ordering into per-lane sequence gates and copied input subscriptions.
 * Allocation/history use the control lock, independently of both workers.
 * A construction count prevents any
 * input completing during subscription from observing a half-built operation. */
static int stream_submit(MPIX_Stream stream, const struct MPIX_Stream_request_handle *operation,
                         size_t count, const MPIX_Stream_request dependencies[],
                         bool fence, MPIX_Stream_request *output, const char *function)
{
    MPI_Comm comm = NULL != operation->comm ? operation->comm : MPI_COMM_SELF;
    int error = stream_owned(stream);
    bool execution_failure = false;
    if (MPI_SUCCESS != error) {
        return stream_error(comm, error, function);
    }
    if (NULL != stream->cuda) {
        error = STREAM_CALLBACK == operation->kind ? MPI_ERR_UNSUPPORTED_OPERATION
                                                  : ompi_stream_cuda_check(stream->cuda);
        if (MPI_SUCCESS != error) {
            return stream_error(comm, error, function);
        }
    }
    pthread_mutex_lock(&stream->history_lock);
    if (stream->executing_inline) {
        pthread_mutex_unlock(&stream->history_lock);
        return stream_error(comm, MPI_ERR_OTHER, function);
    }
    stream_reclaim(stream, atomic_load_explicit(&stream->reclaim_sequence, memory_order_acquire));
    if (stream->capacity == atomic_load_explicit(&stream->used, memory_order_relaxed)
        || SIZE_MAX == stream->submitted) {
        pthread_mutex_unlock(&stream->history_lock);
        return stream_error(comm, MPI_ERR_NO_MEM, function);
    }
    MPIX_Stream_request request = stream->free_requests;
    if (NULL != request) {
        stream->free_requests = request->next;
    } else {
        request = malloc(sizeof(*request));
        if (NULL == request) {
            pthread_mutex_unlock(&stream->history_lock);
            return stream_error(comm, MPI_ERR_NO_MEM, function);
        }
    }
    *request = *operation;
    atomic_init(&request->remaining, 0);
    atomic_init(&request->error, MPI_SUCCESS);
    atomic_init(&request->executed, false);
    atomic_init(&request->complete, false);
    atomic_init(&request->dependents, NULL);
    bool mpi = STREAM_SEND == request->kind || STREAM_RECV == request->kind;
    if (fence) {
        count = 0;
    }
    for (size_t i = 0; i < count; ++i) {
        MPIX_Stream_request dependency = dependencies[i];
        if (MPIX_STREAM_REQUEST_NULL == dependency) {
            continue;
        }
        if (MPIX_STREAM_REQUEST_FENCE == dependency || stream != dependency->owner
            || !dependency->exported) {
            error = MPI_ERR_REQUEST;
            goto fail;
        }
        if (atomic_load_explicit(&dependency->complete, memory_order_acquire)) {
            if (MPI_SUCCESS == atomic_load_explicit(&request->error, memory_order_relaxed)) {
                atomic_store_explicit(&request->error,
                                      atomic_load_explicit(&dependency->error, memory_order_relaxed),
                                      memory_order_relaxed);
            }
            continue;
        }
        if (0 == request->dependency_count) {
            request->dependencies = &request->inline_dependency;
        } else if (1 == request->dependency_count) {
            struct stream_dependency *edges = calloc(count, sizeof(*edges));
            if (NULL == edges) {
                error = MPI_ERR_NO_MEM;
                goto fail;
            }
            edges[0] = request->inline_dependency;
            request->dependencies = edges;
        }
        request->dependencies[request->dependency_count++].request = dependency;
    }
    if (!stream->synchronous && !stream->registered && (mpi || NULL != stream->cuda)) {
        pthread_mutex_lock(&stream_progress_state.mutex);
        while (stream_progress_state.stopping) {
            pthread_cond_wait(&stream_progress_state.changed, &stream_progress_state.mutex);
        }
        stream->progress_next = stream_progress_state.head;
        stream_progress_state.head = stream;
        if (NULL == stream->progress_next
            && 0 != pthread_create(&stream_progress_state.thread, NULL, stream_progress, NULL)) {
            stream_progress_state.head = NULL;
            pthread_mutex_unlock(&stream_progress_state.mutex);
            error = MPI_ERR_OTHER;
            goto fail;
        }
        stream->registered = true;
        pthread_mutex_unlock(&stream_progress_state.mutex);
    }
    if (NULL != stream->cuda) {
        stream->cuda_drained = false;
        error = ompi_stream_cuda_prepare(stream->cuda, request->blocking, request->contiguous,
                                         mpi && MPI_PROC_NULL != request->peer && 0 < request->count
                                             ? request->buffer : NULL,
                                         request->status, &request->cuda);
        if (MPI_SUCCESS != error) {
            /* CUDA may already have recorded part of a gate. Its quarantined
             * storage survives until a successful native stream drain. */
            execution_failure = MPI_ERR_OTHER == error;
            goto fail;
        }
    }
    request->owner = stream;
    request->sequence = ++stream->submitted;
    request->other_sequence = mpi ? stream->last_cpu : stream->last_mpi;
    request->fence_target = fence ? stream->last_mpi : 0;
    bool subscribe_prefix = fence && request->fence_target
                           > atomic_load_explicit(&stream->completed_prefix, memory_order_acquire);
    request->references = 1;
    if (NULL != request->comm) {
        OBJ_RETAIN(request->comm);
    }
    if (NULL != output) {
        ++request->references;
        ++stream->exported;
        request->exported = true;
        *output = request;
    }
    if (NULL == stream->tail) {
        stream->head = request;
    } else {
        stream->tail->next = request;
    }
    stream->tail = request;
    atomic_fetch_add_explicit(&stream->used, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&stream->pending, 1, memory_order_relaxed);
    atomic_store_explicit(&request->remaining,
                          1 + request->dependency_count + subscribe_prefix
                          + (STREAM_JOIN == request->kind && !request->blocking), memory_order_relaxed);
    MPIX_Stream_request ready = NULL;
    for (size_t i = 0; i < request->dependency_count; ++i) {
        struct stream_dependency *edge = &request->dependencies[i];
        MPIX_Stream_request dependency = edge->request;
        ++dependency->references;
        edge->dependent = request;
        struct stream_dependency *head = atomic_load_explicit(&dependency->dependents, memory_order_acquire);
        do {
            if (&stream_closed == head) {
                stream_dependency_done(request, atomic_load_explicit(&dependency->error, memory_order_relaxed),
                                       &ready);
                break;
            }
            edge->next = head;
        } while (!atomic_compare_exchange_weak_explicit(&dependency->dependents, &head, edge,
                                                       memory_order_acq_rel, memory_order_acquire));
    }
    stream_dependency_done(request, MPI_SUCCESS, &ready); /* release construction count */
    assert(NULL == ready); /* nonblocking joins still hold their activation count */
    if (subscribe_prefix) {
        stream_queue_push(&stream->fences, stream->capacity, request);
    }
    if (mpi) {
        stream->last_mpi = request->sequence;
        stream_queue_push(&stream->mpi, stream->capacity, request);
    } else {
        stream->last_cpu = request->sequence;
        stream_queue_push(&stream->cpu, stream->capacity, request);
        stream_sync_signal(&stream->work);
    }
    pthread_mutex_unlock(&stream->history_lock);
    return stream->synchronous ? PMPIX_Stream_synchronize(stream) : MPI_SUCCESS;
fail:
    if (request->dependencies != &request->inline_dependency) {
        free(request->dependencies);
    }
    request->next = stream->free_requests;
    stream->free_requests = request;
    pthread_mutex_unlock(&stream->history_lock);
    if (execution_failure) {
        /* A returning handler may inspect capacity: never invoke it with the
         * control lock held, and do not report a worker-discovered error twice. */
        if (MPI_SUCCESS == atomic_load_explicit(&stream->error, memory_order_acquire)) {
            stream_execution_error(stream, operation->comm, error);
        }
        return error;
    }
    return stream_error(comm, error, function);
}

/* Reserve bounded pointer rings once, plus one parking latch for the executor
 * and one for host drains. Compute-only streams never start an MPI worker. */
static int stream_create(size_t capacity, uint64_t flags, struct CUstream_st *native,
                          MPIX_Stream *output)
{
    if (OMPI_MPI_STATE_INIT_COMPLETED != ompi_mpi_state) {
        return stream_error(NULL, MPI_ERR_OTHER, "MPIX_Stream_create");
    }
    if (NULL == output || 0 == capacity || (flags & ~MPIX_STREAM_CREATE_BLOCKING)) {
        return stream_error(MPI_COMM_SELF, MPI_ERR_ARG, "MPIX_Stream_create");
    }
    if (!(flags & MPIX_STREAM_CREATE_BLOCKING) && !ompi_mpi_thread_multiple) {
        return stream_error(MPI_COMM_SELF, MPI_ERR_OTHER, "MPIX_Stream_create");
    }
    if (SIZE_MAX / (3 * sizeof(MPIX_Stream_request)) < capacity) {
        return stream_error(MPI_COMM_SELF, MPI_ERR_NO_MEM, "MPIX_Stream_create");
    }
    if (NULL == native && !(flags & MPIX_STREAM_CREATE_BLOCKING)) {
        pthread_once(&stream_parameters_once, stream_register_parameters);
        if (MPI_SUCCESS != stream_parameters_error) {
            return stream_error(MPI_COMM_SELF, stream_parameters_error, "MPIX_Stream_create");
        }
    }
    MPIX_Stream stream = calloc(1, sizeof(*stream));
    if (NULL == stream) {
        return stream_error(MPI_COMM_SELF, MPI_ERR_NO_MEM, "MPIX_Stream_create");
    }
    stream->cpu.slots = calloc(capacity, 3 * sizeof(MPIX_Stream_request));
    if (NULL == stream->cpu.slots) {
        free(stream);
        return stream_error(MPI_COMM_SELF, MPI_ERR_NO_MEM, "MPIX_Stream_create");
    }
    stream->capacity = capacity;
    stream->mpi.slots = stream->cpu.slots + capacity;
    stream->fences.slots = stream->mpi.slots + capacity;
    atomic_init(&stream->cpu.head, 0);
    atomic_init(&stream->cpu.tail, 0);
    atomic_init(&stream->mpi.head, 0);
    atomic_init(&stream->mpi.tail, 0);
    atomic_init(&stream->fences.head, 0);
    atomic_init(&stream->fences.tail, 0);
    atomic_init(&stream->cpu_passed, 0);
    atomic_init(&stream->mpi_passed, 0);
    atomic_init(&stream->completed_prefix, 0);
    atomic_init(&stream->reclaim_sequence, 0);
    atomic_init(&stream->pending, 0);
    atomic_init(&stream->used, 0);
    atomic_init(&stream->stop, false);
    atomic_init(&stream->error, MPI_SUCCESS);
    atomic_init(&stream->cuda_drained, false);
    stream->synchronous = !!(flags & MPIX_STREAM_CREATE_BLOCKING);
    stream->owner = pthread_self();
    if (0 != pthread_mutex_init(&stream->history_lock, NULL)) {
        free(stream->cpu.slots);
        free(stream);
        return stream_error(MPI_COMM_SELF, MPI_ERR_OTHER, "MPIX_Stream_create");
    }
    int error = MPI_ERR_OTHER;
    if (0 != stream_sync_init(&stream->work)) {
        goto fail;
    }
    if (0 != stream_sync_init(&stream->drained)) {
        stream_sync_destroy(&stream->work);
        goto fail;
    }
    if (NULL != native) {
        error = ompi_stream_cuda_create(native, capacity, &stream->cuda);
        if (MPI_SUCCESS != error) {
            stream_sync_destroy(&stream->drained);
            stream_sync_destroy(&stream->work);
            goto fail;
        }
    }
    if (NULL == native && !stream->synchronous
        && 0 != pthread_create(&stream->executor, NULL, stream_execute, stream)) {
        stream_sync_destroy(&stream->drained);
        stream_sync_destroy(&stream->work);
        goto fail;
    }
    *output = stream;
    return MPI_SUCCESS;
fail:
    pthread_mutex_destroy(&stream->history_lock);
    free(stream->cpu.slots);
    free(stream);
    return stream_error(MPI_COMM_SELF, error, "MPIX_Stream_create");
}

/* Create the CPU executor (or caller-driven blocking stream). */
int PMPIX_Stream_create(size_t capacity, uint64_t flags, MPIX_Stream *output)
{
    return stream_create(capacity, flags, NULL, output);
}

/* Borrow an explicit CUDA stream; CUDA executes application work while the
 * same process-wide MPI worker manages communications and local joins. */
int PMPIX_Stream_create_cuda(struct CUstream_st *native, size_t capacity, MPIX_Stream *output)
{
    if (NULL == native) {
        return stream_error(NULL, MPI_ERR_ARG, "MPIX_Stream_create_cuda");
    }
    return stream_create(capacity, 0, native, output);
}

/* Expose the read-only device alias of sticky error state for kernel polling. */
int PMPIX_Stream_get_cuda_error(MPIX_Stream stream, const int **device_error)
{
    if (NULL == stream || NULL == device_error || NULL == stream->cuda) {
        return stream_error(MPI_COMM_SELF, MPI_ERR_ARG, "MPIX_Stream_get_cuda_error");
    }
    *device_error = ompi_stream_cuda_error_pointer(stream->cuda);
    return MPI_SUCCESS;
}

/* Queries, including callbacks, observe slots released by earlier sync points
 * even if the host has stopped submitting. Serialize only this control path. */
int PMPIX_Stream_get_capacity(MPIX_Stream stream, size_t *capacity, size_t *available)
{
    if (NULL == stream || NULL == capacity || NULL == available) {
        return stream_error(MPI_COMM_SELF, MPI_ERR_ARG, "MPIX_Stream_get_capacity");
    }
    if (NULL != stream->cuda) {
        int error = ompi_stream_cuda_check(stream->cuda);
        if (MPI_SUCCESS != error) {
            return stream_error(MPI_COMM_SELF, error, "MPIX_Stream_get_capacity");
        }
    }
    pthread_mutex_lock(&stream->history_lock);
    if (!stream->executing_inline) {
        stream_reclaim(stream, atomic_load_explicit(&stream->reclaim_sequence, memory_order_acquire));
    }
    *capacity = stream->capacity;
    *available = stream->capacity - atomic_load_explicit(&stream->used, memory_order_relaxed);
    pthread_mutex_unlock(&stream->history_lock);
    return MPI_SUCCESS;
}

/* Error queries need only acquire publication, including inside callbacks. */
int PMPIX_Stream_get_error(MPIX_Stream stream, int *error)
{
    if (NULL == stream || NULL == error) {
        return stream_error(MPI_COMM_SELF, MPI_ERR_ARG, "MPIX_Stream_get_error");
    }
    *error = atomic_load_explicit(&stream->error, memory_order_acquire);
    return MPI_SUCCESS;
}

/* Callbacks retain their completion boundary when compiling the two queues. */
int PMPIX_Stream_enqueue(MPIX_Stream stream, MPIX_Stream_callback_fn *callback, void *context)
{
    if (NULL == callback) {
        return stream_error(MPI_COMM_SELF, MPI_ERR_ARG, "MPIX_Stream_enqueue");
    }
    const struct MPIX_Stream_request_handle operation = {
        .kind = STREAM_CALLBACK, .callback = callback, .context = context,
    };
    return stream_submit(stream, &operation, 0, NULL, false, NULL, "MPIX_Stream_enqueue");
}

/* Drain terminal operations AND both lane passages. The host never participates
 * in MPI progress for asynchronous streams. Inline streams drive the same queues
 * on their owner instead, retaining MPI_THREAD_SINGLE support. */
int PMPIX_Stream_synchronize(MPIX_Stream stream)
{
    int error = stream_owned(stream);
    if (MPI_SUCCESS != error) {
        return stream_error(MPI_COMM_SELF, error, "MPIX_Stream_synchronize");
    }
    if (NULL != stream->cuda) {
        stream->cuda_drained = false;
        error = ompi_stream_cuda_check(stream->cuda);
        if (MPI_SUCCESS != error) {
            return stream_error(MPI_COMM_SELF, error, "MPIX_Stream_synchronize");
        }
    }
    pthread_mutex_lock(&stream->history_lock);
    if (stream->executing_inline) {
        pthread_mutex_unlock(&stream->history_lock);
        return stream_error(MPI_COMM_SELF, MPI_ERR_OTHER, "MPIX_Stream_synchronize");
    }
    stream->executing_inline = stream->synchronous;
    pthread_mutex_unlock(&stream->history_lock);
    for (;;) {
        stream_sync_arm(&stream->drained);
        if (atomic_load_explicit(&stream->cpu_passed, memory_order_acquire) == stream->last_cpu
            && atomic_load_explicit(&stream->mpi_passed, memory_order_acquire) == stream->last_mpi
            && atomic_load_explicit(&stream->completed_prefix, memory_order_acquire) == stream->last_mpi
            && 0 == atomic_load_explicit(&stream->pending, memory_order_acquire)) {
            break;
        }
        if (stream->synchronous) {
            while (stream_execute_one(stream)) {
            }
            stream_progress_one(stream);
            (void) opal_progress();
        } else {
            stream_sync_wait(&stream->drained);
        }
    }
    if (NULL != stream->cuda) {
        error = ompi_stream_cuda_synchronize(stream->cuda);
        if (MPI_SUCCESS != error) {
            if (MPI_SUCCESS == atomic_load_explicit(&stream->error, memory_order_acquire)) {
                stream_execution_error(stream, NULL, error);
            }
            return error;
        }
        stream->cuda_drained = true;
    }
    pthread_mutex_lock(&stream->history_lock);
    stream->executing_inline = false;
    stream_reclaim(stream, SIZE_MAX);
    assert(NULL == stream->head);
    pthread_mutex_unlock(&stream->history_lock);
    /* Keep sequence numbers monotonic across drains: a worker may still be
     * returning from its last notification. Retained tokens remain terminal. */
    return atomic_load_explicit(&stream->error, memory_order_acquire);
}

/* Drain, join the executor and detach the communication worker before destroying
 * either latch. A READY publication alone does not end a notifier's lifetime. */
int PMPIX_Stream_destroy(MPIX_Stream *handle)
{
    int error = NULL == handle ? MPI_ERR_ARG : stream_owned(*handle);
    if (MPI_SUCCESS != error) {
        return stream_error(MPI_COMM_SELF, error, "MPIX_Stream_destroy");
    }
    MPIX_Stream stream = *handle;
    pthread_mutex_lock(&stream->history_lock);
    if (stream->executing_inline || 0 != stream->exported) {
        error = stream->executing_inline ? MPI_ERR_OTHER : MPI_ERR_REQUEST;
        pthread_mutex_unlock(&stream->history_lock);
        return stream_error(MPI_COMM_SELF, error, "MPIX_Stream_destroy");
    }
    pthread_mutex_unlock(&stream->history_lock);
    error = PMPIX_Stream_synchronize(stream);
    if (NULL != stream->cuda && !stream->cuda_drained) {
        return error; /* GPU storage remains owned until a successful drain. */
    }
    if (NULL == stream->cuda && !stream->synchronous) {
        atomic_store_explicit(&stream->stop, true, memory_order_release);
        stream_sync_signal(&stream->work);
        pthread_join(stream->executor, NULL);
    }
    if (stream->registered) {
        pthread_mutex_lock(&stream_progress_state.mutex);
        stream->detaching = true;
        while (stream_progress_state.current == stream) {
            pthread_cond_wait(&stream_progress_state.changed, &stream_progress_state.mutex);
        }
        MPIX_Stream *link = &stream_progress_state.head;
        while (*link != stream) {
            link = &(*link)->progress_next;
        }
        *link = stream->progress_next;
        if (NULL == stream_progress_state.head) {
            stream_progress_state.stopping = true;
            pthread_mutex_unlock(&stream_progress_state.mutex);
            pthread_join(stream_progress_state.thread, NULL);
            pthread_mutex_lock(&stream_progress_state.mutex);
            stream_progress_state.stopping = false;
            pthread_cond_broadcast(&stream_progress_state.changed);
        }
        pthread_mutex_unlock(&stream_progress_state.mutex);
    }
    stream_sync_destroy(&stream->work);
    stream_sync_destroy(&stream->drained);
    pthread_mutex_destroy(&stream->history_lock);
    while (NULL != stream->free_requests) {
        MPIX_Stream_request request = stream->free_requests;
        stream->free_requests = request->next;
        free(request);
    }
    if (NULL != stream->cuda) {
        ompi_stream_cuda_destroy(stream->cuda);
    }
    free(stream->cpu.slots);
    free(stream);
    *handle = MPIX_STREAM_NULL;
    return error;
}

/* Token references belong to the single producer; dropping one never cancels
 * work. History and immutable input edges retain the descriptor as needed. */
int PMPIX_Stream_request_free(MPIX_Stream_request *handle)
{
    if (NULL == handle || MPIX_STREAM_REQUEST_FENCE == *handle) {
        return stream_error(MPI_COMM_SELF, MPI_ERR_REQUEST, "MPIX_Stream_request_free");
    }
    if (MPIX_STREAM_REQUEST_NULL == *handle) {
        return MPI_SUCCESS;
    }
    MPIX_Stream stream = (*handle)->owner;
    int error = stream_owned(stream);
    if (MPI_SUCCESS != error) {
        return stream_error(MPI_COMM_SELF, error, "MPIX_Stream_request_free");
    }
    pthread_mutex_lock(&stream->history_lock);
    if (stream->executing_inline) {
        pthread_mutex_unlock(&stream->history_lock);
        return stream_error(MPI_COMM_SELF, MPI_ERR_OTHER, "MPIX_Stream_request_free");
    }
    (*handle)->exported = false;
    --stream->exported;
    stream_release(*handle);
    *handle = MPIX_STREAM_REQUEST_NULL;
    pthread_mutex_unlock(&stream->history_lock);
    return MPI_SUCCESS;
}

/* Validate the static, predefined point-to-point subset and submit a template
 * for a pooled descriptor. Unselected argument fields are never examined. */
static int stream_p2p(void *buffer, int count, MPI_Datatype datatype, int peer, int tag,
                      MPI_Comm comm, MPIX_Stream_status *status,
                      const MPI_Stream_ops_args_t *args, bool receive, bool blocking,
                      const char *function)
{
    int error = MPI_SUCCESS;
    uint64_t allowed = MPIX_STREAM_OPS_STREAM | MPIX_STREAM_OPS_DEPENDENCY | MPIX_STREAM_OPS_CONTIGUOUS;
    if (!blocking) {
        allowed |= MPIX_STREAM_OPS_COMPLETION;
    }
    if (ompi_comm_invalid(comm)) {
        return stream_error(NULL, MPI_ERR_COMM, function);
    }
    if (NULL == args || !(args->flags & MPIX_STREAM_OPS_STREAM) || (args->flags & ~allowed)) {
        error = MPI_ERR_ARG;
    } else if ((args->flags & MPIX_STREAM_OPS_COMPLETION) && NULL == args->completion) {
        error = MPI_ERR_ARG;
    } else if (0 > count) {
        error = MPI_ERR_COUNT;
    } else if (NULL == datatype || MPI_DATATYPE_NULL == datatype
               || !ompi_datatype_is_predefined(datatype) || !ompi_datatype_is_valid(datatype)) {
        error = MPI_ERR_TYPE;
    } else if (MPI_PROC_NULL != peer && ompi_comm_peer_invalid(comm, peer)) {
        error = MPI_ERR_RANK;
    } else if (0 > tag || mca_pml.pml_max_tag < tag) {
        error = MPI_ERR_TAG;
    } else if (MPI_IN_PLACE == buffer || (0 < count && NULL == buffer && MPI_PROC_NULL != peer)) {
        error = MPI_ERR_BUFFER;
    }
    if (MPI_SUCCESS != error) {
        return stream_error(comm, error, function);
    }
    const struct MPIX_Stream_request_handle operation = {
        .kind = receive ? STREAM_RECV : STREAM_SEND, .blocking = blocking,
        .contiguous = 0 != (args->flags & MPIX_STREAM_OPS_CONTIGUOUS),
        .buffer = buffer, .count = count, .datatype = datatype, .peer = peer,
        .tag = tag, .comm = comm, .status = status,
    };
    MPIX_Stream_request dependency = args->flags & MPIX_STREAM_OPS_DEPENDENCY
                                        ? args->dependency : MPIX_STREAM_REQUEST_NULL;
    MPIX_Stream_request *output = args->flags & MPIX_STREAM_OPS_COMPLETION ? args->completion : NULL;
    return stream_submit(args->stream, &operation, 1, &dependency,
                         MPIX_STREAM_REQUEST_FENCE == dependency, output, function);
}

/* Standard send with an operation-local stream completion boundary. */
int PMPIX_Send_stream(const void *buf, int count, MPI_Datatype datatype, int dest, int tag,
                      MPI_Comm comm, const MPI_Stream_ops_args_t *args)
{
    return stream_p2p((void *) buf, count, datatype, dest, tag, comm, NULL, args,
                      false, true, "MPIX_Send_stream");
}

/* Standard send that advances the execution cursor after initiation. */
int PMPIX_Isend_stream(const void *buf, int count, MPI_Datatype datatype, int dest, int tag,
                       MPI_Comm comm, const MPI_Stream_ops_args_t *args)
{
    return stream_p2p((void *) buf, count, datatype, dest, tag, comm, NULL, args,
                      false, false, "MPIX_Isend_stream");
}

/* Receive with an operation-local stream completion boundary. */
int PMPIX_Recv_stream(void *buf, int count, MPI_Datatype datatype, int source, int tag,
                      MPI_Comm comm, MPIX_Stream_status *status, const MPI_Stream_ops_args_t *args)
{
    return stream_p2p(buf, count, datatype, source, tag, comm, status, args,
                      true, true, "MPIX_Recv_stream");
}

/* Receive that advances the execution cursor after initiation. */
int PMPIX_Irecv_stream(void *buf, int count, MPI_Datatype datatype, int source, int tag,
                       MPI_Comm comm, MPIX_Stream_status *status, const MPI_Stream_ops_args_t *args)
{
    return stream_p2p(buf, count, datatype, source, tag, comm, status, args,
                      true, false, "MPIX_Irecv_stream");
}

/* Submit a join template. Zero or one unfinished input uses no heap edge array;
 * the descriptor still enters the stream sequence even for already-ready joins. */
static int stream_join(MPIX_Stream stream, int count, const MPIX_Stream_request requests[],
                       bool fence, MPIX_Stream_request *output, const char *function)
{
    if (0 > count || (0 < count && NULL == requests)) {
        return stream_error(MPI_COMM_SELF, MPI_ERR_ARG, function);
    }
    const struct MPIX_Stream_request_handle operation = {
        .kind = STREAM_JOIN, .blocking = NULL == output,
    };
    return stream_submit(stream, &operation, count, requests, fence, output, function);
}

/* Wait for preceding communication while holding later execution. */
int PMPIX_Fence_stream(MPIX_Stream stream)
{
    return stream_join(stream, 0, NULL, true, NULL, "MPIX_Fence_stream");
}

/* Snapshot preceding communication without holding later independent work. */
int PMPIX_Ifence_stream(MPIX_Stream stream, MPIX_Stream_request *request)
{
    if (NULL == request) {
        return stream_error(MPI_COMM_SELF, MPI_ERR_ARG, "MPIX_Ifence_stream");
    }
    return stream_join(stream, 0, NULL, true, request, "MPIX_Ifence_stream");
}

/* Insert a deterministic single-request stream wait; never consume the token. */
int PMPIX_Wait(MPIX_Stream_request request, MPIX_Stream stream)
{
    return stream_join(stream, 1, &request, false, NULL, "MPIX_Wait");
}

/* A completion output turns Waitall into a join; the explicit stream argument
 * is authoritative and all other presence bits are invalid. */
int PMPIX_Waitall(int count, const MPIX_Stream_request requests[], MPIX_Stream stream,
                  const MPI_Stream_ops_args_t *args)
{
    MPIX_Stream_request *output = NULL;
    if (NULL != args) {
        if (args->flags & ~MPIX_STREAM_OPS_COMPLETION) {
            return stream_error(MPI_COMM_SELF, MPI_ERR_ARG, "MPIX_Waitall");
        }
        if (args->flags & MPIX_STREAM_OPS_COMPLETION) {
            if (NULL == args->completion) {
                return stream_error(MPI_COMM_SELF, MPI_ERR_ARG, "MPIX_Waitall");
            }
            output = args->completion;
        }
    }
    return stream_join(stream, count, requests, false, output, "MPIX_Waitall");
}
