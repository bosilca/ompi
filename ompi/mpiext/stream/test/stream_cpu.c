/*
 * Copyright (c) 2026      NVIDIA Corporation. All rights reserved.
 * $COPYRIGHT$
 * $HEADER$
 * SPDX-License-Identifier: BSD-3-Clause-Open-MPI
 */
#include <mpi.h>
#include <mpi-ext.h>
/* Keep the operations under test and their result checks in release builds. */
#undef NDEBUG
#include <assert.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Also permit direct compilation against an existing configured MPI build. */
#include "ompi/mpiext/stream/c/mpiext_stream_c.h"

#define CHECK(call) do { \
    int check_rc = (call); \
    if (MPI_SUCCESS != check_rc) { \
        fprintf(stderr, "%s:%d: %s returned %d\n", __FILE__, __LINE__, #call, check_rc); \
        abort(); \
    } \
} while (0)

struct marker {
    atomic_int reached;
    int *value;
    int expected;
};

static atomic_int handler_calls;

/* A returning user handler is an alternative to checking each submission code. */
static void count_error(MPI_Comm *comm, int *error, ...)
{
    (void) comm;
    assert(MPI_SUCCESS != *error);
    atomic_fetch_add(&handler_calls, 1);
}

/* Publish callback execution, optionally checking a preceding receive. */
static int mark(void *context)
{
    struct marker *marker = context;
    if (NULL != marker->value) {
        assert(marker->expected == *marker->value);
    }
    atomic_store(&marker->reached, 1);
    return MPI_SUCCESS;
}

/* Deliberately perform no MPI progress while waiting for a stream callback. */
static void wait_marker(struct marker *marker)
{
    while (0 == atomic_load(&marker->reached)) {
        sched_yield();
    }
}

/* Complete native operations while the host is still attaching duplicate and
 * chained inputs. Repeated drains wrap all queue rings and recycle descriptors;
 * every callback also tests the communication-to-execution sequence gate. */
static void test_subscription_races(void)
{
    MPIX_Stream stream;
    CHECK(MPIX_Stream_create(128, 0, &stream));
    int value = 7;
    for (int batch = 0; batch < 64; ++batch) {
        MPIX_Stream_request previous = MPIX_STREAM_REQUEST_NULL;
        struct marker done[32] = {0};
        for (int i = 0; i < 32; ++i) {
            MPIX_Stream_request operation, joined;
            MPI_Stream_ops_args_t args = {
                .flags = MPIX_STREAM_OPS_STREAM | MPIX_STREAM_OPS_COMPLETION,
                .stream = stream, .completion = &operation,
            };
            CHECK(MPIX_Isend_stream(&value, 1, MPI_INT, MPI_PROC_NULL, 0, MPI_COMM_SELF, &args));
            MPIX_Stream_request inputs[] = {operation, previous, operation};
            MPI_Stream_ops_args_t join_args = {
                .flags = MPIX_STREAM_OPS_COMPLETION, .completion = &joined,
            };
            CHECK(MPIX_Waitall(3, inputs, stream, &join_args));
            CHECK(MPIX_Stream_request_free(&operation));
            CHECK(MPIX_Stream_request_free(&previous));
            previous = joined;
            CHECK(MPIX_Stream_enqueue(stream, mark, &done[i]));
        }
        CHECK(MPIX_Wait(previous, stream));
        CHECK(MPIX_Fence_stream(stream));
        CHECK(MPIX_Stream_synchronize(stream));
        CHECK(MPIX_Stream_request_free(&previous));
        for (int i = 0; i < 32; ++i) {
            assert(1 == atomic_load(&done[i].reached));
        }
    }
    CHECK(MPIX_Stream_destroy(&stream));
}

/* Blocking sends cannot join the preceding unmatched receive: its matching
 * send is withheld until the following callback executes. */
static void test_operation_local(int rank)
{
    MPIX_Stream stream;
    CHECK(MPIX_Stream_create(16, 0, &stream));
    MPI_Stream_ops_args_t args = {.flags = MPIX_STREAM_OPS_STREAM, .stream = stream};
    MPIX_Stream_request receive;
    MPIX_Stream_status status;
    int incoming = -1, outgoing = rank + 100, signal = rank, got_signal = -1;
    MPI_Request host_receive;
    CHECK(MPI_Irecv(&got_signal, 1, MPI_INT, 1 - rank, 11, MPI_COMM_WORLD, &host_receive));
    args.flags |= MPIX_STREAM_OPS_COMPLETION;
    args.completion = &receive;
    CHECK(MPIX_Irecv_stream(&incoming, 1, MPI_INT, 1 - rank, 10, MPI_COMM_WORLD, &status, &args));
    args.flags = MPIX_STREAM_OPS_STREAM;
    /* Unselected fields must be ignored, even when unusable as pointers. */
    args.dependency = MPIX_STREAM_REQUEST_FENCE;
    args.completion = (MPIX_Stream_request *) (uintptr_t) 1;
    CHECK(MPIX_Send_stream(&signal, 1, MPI_INT, 1 - rank, 11, MPI_COMM_WORLD, &args));
    struct marker marker = {0};
    CHECK(MPIX_Stream_enqueue(stream, mark, &marker));
    wait_marker(&marker);
    CHECK(MPI_Send(&outgoing, 1, MPI_INT, 1 - rank, 10, MPI_COMM_WORLD));
    CHECK(MPIX_Stream_synchronize(stream));
    CHECK(MPI_Wait(&host_receive, MPI_STATUS_IGNORE));
    assert(1 - rank + 100 == incoming && 1 - rank == got_signal);
    assert(status.source == 1 - rank && 10 == status.tag && sizeof(int) == status.length);
    assert(MPI_Type_c2f(MPI_INT) == status.type);
    assert(MPI_ERR_REQUEST == MPIX_Stream_destroy(&stream));
    CHECK(MPIX_Stream_request_free(&receive));
    CHECK(MPIX_Stream_destroy(&stream));
    assert(MPIX_STREAM_NULL == stream);
}

/* Joining must not prevent the signal send from being issued. The dependent
 * forwarding send reads exactly the same buffer populated by the receive. */
static void test_join_and_forward(int rank)
{
    MPIX_Stream stream;
    CHECK(MPIX_Stream_create(20, 0, &stream));
    MPIX_Stream_request receive, join, sent;
    MPI_Stream_ops_args_t args = {
        .flags = MPIX_STREAM_OPS_STREAM | MPIX_STREAM_OPS_COMPLETION,
        .stream = stream, .completion = &receive,
    };
    int incoming = -1, outgoing = rank + 200, echo = -1, signal = rank, got_signal;
    MPI_Request host_receives[2];
    CHECK(MPI_Irecv(&got_signal, 1, MPI_INT, 1 - rank, 21, MPI_COMM_WORLD, &host_receives[0]));
    CHECK(MPI_Irecv(&echo, 1, MPI_INT, 1 - rank, 22, MPI_COMM_WORLD, &host_receives[1]));
    CHECK(MPIX_Irecv_stream(&incoming, 1, MPI_INT, 1 - rank, 20, MPI_COMM_WORLD,
                            MPIX_STREAM_STATUS_IGNORE, &args));
    MPIX_Stream_request inputs[] = {receive, MPIX_STREAM_REQUEST_NULL, receive};
    MPI_Stream_ops_args_t join_args = {.flags = MPIX_STREAM_OPS_COMPLETION, .completion = &join};
    CHECK(MPIX_Waitall(3, inputs, stream, &join_args));
    /* The accepted dependency array is a copy, and internal edges retain freed handles. */
    memset(inputs, 0, sizeof(inputs));
    CHECK(MPIX_Stream_request_free(&receive));
    args.flags = MPIX_STREAM_OPS_STREAM;
    CHECK(MPIX_Send_stream(&signal, 1, MPI_INT, 1 - rank, 21, MPI_COMM_WORLD, &args));
    struct marker early = {0};
    CHECK(MPIX_Stream_enqueue(stream, mark, &early));
    args.flags |= MPIX_STREAM_OPS_DEPENDENCY | MPIX_STREAM_OPS_COMPLETION;
    args.dependency = join;
    args.completion = &sent;
    CHECK(MPIX_Isend_stream(&incoming, 1, MPI_INT, 1 - rank, 22, MPI_COMM_WORLD, &args));
    CHECK(MPIX_Wait(sent, stream));
    CHECK(MPIX_Waitall(0, NULL, stream, NULL));
    CHECK(MPIX_Wait(MPIX_STREAM_REQUEST_NULL, stream));
    /* A nonempty list of null inputs is also a ready join with a usable token. */
    MPIX_Stream_request empty, nulls[3] = {MPIX_STREAM_REQUEST_NULL};
    join_args.completion = &empty;
    CHECK(MPIX_Waitall(3, nulls, stream, &join_args));
    CHECK(MPIX_Wait(empty, stream));
    CHECK(MPIX_Stream_request_free(&empty));
    struct marker done = {.value = &incoming, .expected = 1 - rank + 200};
    CHECK(MPIX_Stream_enqueue(stream, mark, &done));
    wait_marker(&early);
    CHECK(MPI_Send(&outgoing, 1, MPI_INT, 1 - rank, 20, MPI_COMM_WORLD));
    wait_marker(&done);
    CHECK(MPIX_Stream_synchronize(stream));
    CHECK(MPI_Waitall(2, host_receives, MPI_STATUSES_IGNORE));
    assert(outgoing == echo);
    CHECK(MPIX_Stream_request_free(&join));
    CHECK(MPIX_Stream_request_free(&sent));
    CHECK(MPIX_Stream_destroy(&stream));
}

/* Several joins share one unfinished input, with duplicate edges and a long
 * chain of nonblocking joins. Completion must propagate without executor/host
 * MPI calls. A retained terminal token must also work after a full drain resets
 * the batch and reclaims the entire history. */
static void test_completion_dag(int rank)
{
    enum { DEPTH = 1024 };
    MPIX_Stream stream;
    MPIX_Stream_request receive, branch, chain, final;
    CHECK(MPIX_Stream_create(DEPTH + 8, 0, &stream));
    int incoming = -1, outgoing = rank + 700;
    MPI_Stream_ops_args_t args = {
        .flags = MPIX_STREAM_OPS_STREAM | MPIX_STREAM_OPS_COMPLETION,
        .stream = stream, .completion = &receive,
    };
    CHECK(MPIX_Irecv_stream(&incoming, 1, MPI_INT, 1 - rank, 100, MPI_COMM_WORLD,
                            NULL, &args));
    MPI_Stream_ops_args_t join_args = {
        .flags = MPIX_STREAM_OPS_COMPLETION, .completion = &branch,
    };
    MPIX_Stream_request inputs[] = {receive, receive, MPIX_STREAM_REQUEST_NULL};
    CHECK(MPIX_Waitall(3, inputs, stream, &join_args));
    chain = receive;
    for (int i = 0; i < DEPTH; ++i) {
        MPIX_Stream_request next;
        join_args.completion = &next;
        MPIX_Stream_request pair[] = {chain, branch};
        CHECK(MPIX_Waitall(2, pair, stream, &join_args));
        if (0 != i) {
            CHECK(MPIX_Stream_request_free(&chain));
        }
        chain = next;
    }
    MPIX_Stream_request pair[] = {chain, branch};
    join_args.completion = &final;
    CHECK(MPIX_Waitall(2, pair, stream, &join_args));
    CHECK(MPIX_Stream_request_free(&chain));
    CHECK(MPIX_Stream_request_free(&branch));
    CHECK(MPIX_Stream_request_free(&receive));
    struct marker posted = {0}, done = {.value = &incoming, .expected = 701 - rank};
    CHECK(MPIX_Stream_enqueue(stream, mark, &posted));
    CHECK(MPIX_Wait(final, stream));
    CHECK(MPIX_Stream_enqueue(stream, mark, &done));
    wait_marker(&posted);
    assert(0 == atomic_load(&done.reached));
    CHECK(MPI_Barrier(MPI_COMM_WORLD));
    CHECK(MPI_Send(&outgoing, 1, MPI_INT, 1 - rank, 100, MPI_COMM_WORLD));
    wait_marker(&done);
    CHECK(MPIX_Stream_synchronize(stream));

    /* Completed inputs, null inputs, and an empty prefix all resolve locally. */
    inputs[0] = inputs[1] = final;
    CHECK(MPIX_Waitall(3, inputs, stream, NULL));
    CHECK(MPIX_Stream_request_free(&final));
    CHECK(MPIX_Fence_stream(stream));
    struct marker tail = {.value = &incoming, .expected = 701 - rank};
    CHECK(MPIX_Stream_enqueue(stream, mark, &tail));
    CHECK(MPIX_Stream_synchronize(stream));
    assert(1 == atomic_load(&tail.reached));
    CHECK(MPIX_Stream_destroy(&stream));
}

/* Retained completed tokens can outnumber queue capacity and must not become
 * pending again when new operations reuse other descriptors. Mixed joins keep
 * only their unfinished inputs, and a rejected join must leave no subscribers. */
static void test_reuse_and_completed_inputs(int rank)
{
    enum { TOKENS = 16 };
    MPIX_Stream stream;
    MPIX_Stream_request completed[TOKENS], pending, join;
    CHECK(MPIX_Stream_create(8, 0, &stream));
    MPI_Stream_ops_args_t args = {
        .flags = MPIX_STREAM_OPS_STREAM | MPIX_STREAM_OPS_COMPLETION,
        .stream = stream,
    };
    for (int i = 0; i < TOKENS; ++i) {
        args.completion = &completed[i];
        CHECK(MPIX_Irecv_stream(NULL, 0, MPI_INT, MPI_PROC_NULL, 0,
                                MPI_COMM_SELF, NULL, &args));
        CHECK(MPIX_Stream_synchronize(stream));
    }
    int incoming = -1, late = -1, outgoing = rank + 800;
    args.completion = &pending;
    CHECK(MPIX_Irecv_stream(&incoming, 1, MPI_INT, 1 - rank, 120,
                            MPI_COMM_WORLD, NULL, &args));
    MPIX_Stream_request rejected = MPIX_STREAM_REQUEST_FENCE;
    MPI_Stream_ops_args_t join_args = {
        .flags = MPIX_STREAM_OPS_COMPLETION, .completion = &rejected,
    };
    MPIX_Stream_request invalid[] = {pending, pending, MPIX_STREAM_REQUEST_FENCE};
    assert(MPI_ERR_REQUEST == MPIX_Waitall(3, invalid, stream, &join_args));
    assert(MPIX_STREAM_REQUEST_FENCE == rejected);
    size_t capacity, available;
    CHECK(MPIX_Stream_get_capacity(stream, &capacity, &available));
    assert(8 == capacity && 7 == available);

    MPIX_Stream_request mixed[] = {completed[0], MPIX_STREAM_REQUEST_NULL, pending};
    join_args.completion = &join;
    CHECK(MPIX_Waitall(3, mixed, stream, &join_args));
    CHECK(MPIX_Waitall(TOKENS, completed, stream, NULL));
    struct marker early = {0}, done = {.value = &incoming, .expected = 801 - rank};
    CHECK(MPIX_Stream_enqueue(stream, mark, &early));
    CHECK(MPIX_Wait(join, stream));
    CHECK(MPIX_Stream_enqueue(stream, mark, &done));
    CHECK(MPIX_Stream_request_free(&pending));
    CHECK(MPIX_Stream_request_free(&join));
    for (int i = 0; i < TOKENS; ++i) {
        CHECK(MPIX_Stream_request_free(&completed[i]));
    }
    /* Recycling a completed token into this later unmatched receive must not
     * make the earlier ready join wait for a message outside its input set. */
    args.flags = MPIX_STREAM_OPS_STREAM;
    MPIX_Stream_status status;
    CHECK(MPIX_Recv_stream(&late, 1, MPI_INT, 1 - rank, 121,
                           MPI_COMM_WORLD, &status, &args));
    wait_marker(&early);
    assert(0 == atomic_load(&done.reached));
    CHECK(MPI_Barrier(MPI_COMM_WORLD));
    CHECK(MPI_Send(&outgoing, 1, MPI_INT, 1 - rank, 120, MPI_COMM_WORLD));
    wait_marker(&done);
    CHECK(MPI_Send(&outgoing, 1, MPI_INT, 1 - rank, 121, MPI_COMM_WORLD));
    CHECK(MPIX_Stream_destroy(&stream));
    assert(801 - rank == late && 121 == status.tag && 1 - rank == status.source);
}

/* Ifence snapshots earlier MPI work, permits independent work, and excludes a
 * later receive which is matched only after the dependent send completes. */
static void test_fences(int rank)
{
    MPIX_Stream stream;
    MPIX_Stream_request fence;
    CHECK(MPIX_Stream_create(20, 0, &stream));
    MPI_Stream_ops_args_t args = {.flags = MPIX_STREAM_OPS_STREAM, .stream = stream};
    int incoming = -1, late = -1, outgoing = rank + 300, echo = -1;
    CHECK(MPIX_Irecv_stream(&incoming, 1, MPI_INT, 1 - rank, 30, MPI_COMM_WORLD, NULL, &args));
    CHECK(MPIX_Ifence_stream(stream, &fence));
    struct marker early = {0};
    CHECK(MPIX_Stream_enqueue(stream, mark, &early));
    args.flags |= MPIX_STREAM_OPS_DEPENDENCY;
    args.dependency = fence;
    CHECK(MPIX_Send_stream(&incoming, 1, MPI_INT, 1 - rank, 31, MPI_COMM_WORLD, &args));
    args.flags = MPIX_STREAM_OPS_STREAM;
    CHECK(MPIX_Irecv_stream(&late, 1, MPI_INT, 1 - rank, 32, MPI_COMM_WORLD, NULL, &args));
    /* The implicit prefix selector must complete the late receive as well. */
    args.flags |= MPIX_STREAM_OPS_DEPENDENCY;
    args.dependency = MPIX_STREAM_REQUEST_FENCE;
    CHECK(MPIX_Send_stream(&late, 1, MPI_INT, 1 - rank, 33, MPI_COMM_WORLD, &args));
    CHECK(MPIX_Fence_stream(stream));
    struct marker done = {.value = &late, .expected = 1 - rank + 300};
    CHECK(MPIX_Stream_enqueue(stream, mark, &done));
    wait_marker(&early);
    CHECK(MPI_Send(&outgoing, 1, MPI_INT, 1 - rank, 30, MPI_COMM_WORLD));
    CHECK(MPI_Recv(&echo, 1, MPI_INT, 1 - rank, 31, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
    assert(outgoing == echo);
    CHECK(MPI_Send(&outgoing, 1, MPI_INT, 1 - rank, 32, MPI_COMM_WORLD));
    CHECK(MPI_Recv(&echo, 1, MPI_INT, 1 - rank, 33, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
    assert(outgoing == echo);
    wait_marker(&done);
    size_t capacity, available;
    CHECK(MPIX_Stream_get_capacity(stream, &capacity, &available));
    assert(20 == capacity && 19 == available); /* only the final callback remains */
    CHECK(MPIX_Stream_request_free(&fence));
    CHECK(MPIX_Stream_destroy(&stream));
}

/* Complete a later receive first, reclaim an earlier prefix, and keep a receive
 * between two fences pending. Each fence must cover exactly its own prefix even
 * after its external handle is freed; no host MPI call drives its final progress. */
static void test_fence_prefix(int rank)
{
    MPIX_Stream stream;
    MPIX_Stream_request fast, first, second;
    int initial = -1, slow_value = -1, fast_value = -1, late = -1, outgoing = rank + 600;
    struct marker fast_done = {0}, prefix_done = {0}, all_done = {0};
    CHECK(MPIX_Stream_create(16, 0, &stream));
    MPI_Stream_ops_args_t args = {.flags = MPIX_STREAM_OPS_STREAM, .stream = stream};
    /* The host withholds this message until both fence snapshots are submitted. */
    CHECK(MPIX_Recv_stream(&initial, 1, MPI_INT, 1 - rank, 90, MPI_COMM_WORLD, NULL, &args));
    CHECK(MPIX_Wait(MPIX_STREAM_REQUEST_NULL, stream));
    CHECK(MPIX_Irecv_stream(&slow_value, 1, MPI_INT, 1 - rank, 91, MPI_COMM_WORLD, NULL, &args));
    args.flags |= MPIX_STREAM_OPS_COMPLETION;
    args.completion = &fast;
    CHECK(MPIX_Irecv_stream(&fast_value, 1, MPI_INT, 1 - rank, 92, MPI_COMM_WORLD, NULL, &args));
    CHECK(MPIX_Ifence_stream(stream, &first));
    args.flags = MPIX_STREAM_OPS_STREAM;
    CHECK(MPIX_Irecv_stream(&late, 1, MPI_INT, 1 - rank, 93, MPI_COMM_WORLD, NULL, &args));
    CHECK(MPIX_Ifence_stream(stream, &second));
    CHECK(MPIX_Wait(fast, stream));
    CHECK(MPIX_Stream_request_free(&fast));
    CHECK(MPIX_Stream_enqueue(stream, mark, &fast_done));
    CHECK(MPIX_Wait(first, stream));
    CHECK(MPIX_Stream_request_free(&first));
    CHECK(MPIX_Stream_enqueue(stream, mark, &prefix_done));
    CHECK(MPIX_Wait(second, stream));
    CHECK(MPIX_Stream_request_free(&second));
    CHECK(MPIX_Stream_enqueue(stream, mark, &all_done));

    CHECK(MPI_Send(&outgoing, 1, MPI_INT, 1 - rank, 90, MPI_COMM_WORLD));
    CHECK(MPI_Send(&outgoing, 1, MPI_INT, 1 - rank, 92, MPI_COMM_WORLD));
    wait_marker(&fast_done);
    assert(0 == atomic_load(&prefix_done.reached));
    CHECK(MPI_Barrier(MPI_COMM_WORLD));
    CHECK(MPI_Send(&outgoing, 1, MPI_INT, 1 - rank, 91, MPI_COMM_WORLD));
    wait_marker(&prefix_done);
    assert(0 == atomic_load(&all_done.reached));
    CHECK(MPI_Barrier(MPI_COMM_WORLD));
    CHECK(MPI_Send(&outgoing, 1, MPI_INT, 1 - rank, 93, MPI_COMM_WORLD));
    wait_marker(&all_done);
    CHECK(MPIX_Stream_destroy(&stream));
    assert(1 - rank + 600 == initial && initial == slow_value
           && slow_value == fast_value && fast_value == late);
}

/* Keep an early receive pending so passed blocking operations stay in history.
 * Progress must service each new boundary and advance through the retained ones,
 * while queued callbacks after the current boundary remain unable to execute. */
static void test_progress_boundaries(int rank)
{
    enum { STEPS = 32 };
    MPIX_Stream stream;
    CHECK(MPIX_Stream_create(3 * STEPS + 2, 0, &stream));
    MPI_Stream_ops_args_t args = {.flags = MPIX_STREAM_OPS_STREAM, .stream = stream};
    int early = -1, incoming[STEPS], outgoing = rank + 500;
    struct marker ready[STEPS] = {{0}}, done = {0};
    CHECK(MPIX_Irecv_stream(&early, 1, MPI_INT, 1 - rank, 59, MPI_COMM_WORLD, NULL, &args));
    for (int step = 0; step < STEPS; ++step) {
        if (0 == step % 2) {
            args.flags = MPIX_STREAM_OPS_STREAM;
            CHECK(MPIX_Stream_enqueue(stream, mark, &ready[step]));
            CHECK(MPIX_Recv_stream(&incoming[step], 1, MPI_INT, 1 - rank, 60 + step,
                                   MPI_COMM_WORLD, NULL, &args));
        } else {
            MPIX_Stream_request receive;
            args.flags = MPIX_STREAM_OPS_STREAM | MPIX_STREAM_OPS_COMPLETION;
            args.completion = &receive;
            CHECK(MPIX_Irecv_stream(&incoming[step], 1, MPI_INT, 1 - rank, 60 + step,
                                    MPI_COMM_WORLD, NULL, &args));
            CHECK(MPIX_Stream_enqueue(stream, mark, &ready[step]));
            CHECK(MPIX_Waitall(1, &receive, stream, NULL));
            CHECK(MPIX_Stream_request_free(&receive));
        }
    }
    CHECK(MPIX_Stream_enqueue(stream, mark, &done));
    for (int step = 0; step < STEPS; ++step) {
        wait_marker(&ready[step]);
        if (step + 1 < STEPS) {
            assert(0 == atomic_load(&ready[step + 1].reached));
        }
        /* Both ranks inspect the queued successor before either releases it. */
        CHECK(MPI_Barrier(MPI_COMM_WORLD));
        CHECK(MPI_Send(&outgoing, 1, MPI_INT, 1 - rank, 60 + step, MPI_COMM_WORLD));
    }
    wait_marker(&done);
    CHECK(MPI_Send(&outgoing, 1, MPI_INT, 1 - rank, 59, MPI_COMM_WORLD));
    CHECK(MPIX_Stream_destroy(&stream));
    assert(1 - rank + 500 == early);
    for (int step = 0; step < STEPS; ++step) {
        assert(1 - rank + 500 == incoming[step]);
    }
}

/* A different producer is rejected even when its call is not concurrent. */
static void *foreign_producer(void *context)
{
    MPIX_Stream stream = context;
    assert(MPI_ERR_OTHER == MPIX_Wait(MPIX_STREAM_REQUEST_NULL, stream));
    return NULL;
}

/* Rejection is atomic: no output mutation, no queue insertion, no error mode.
 * Completed work still holds capacity until a synchronization point. */
static void test_validation(void)
{
    MPIX_Stream stream, other;
    CHECK(MPIX_Stream_create(2, 0, &stream));
    CHECK(MPIX_Stream_create(2, 0, &other));
    MPI_Errhandler handler;
    CHECK(MPI_Comm_create_errhandler(count_error, &handler));
    CHECK(MPI_Comm_set_errhandler(MPI_COMM_SELF, handler));
    int before = atomic_load(&handler_calls);
    MPIX_Stream_request token, unchanged = MPIX_STREAM_REQUEST_FENCE;
    CHECK(MPIX_Ifence_stream(other, &token));
    assert(MPI_ERR_REQUEST == MPIX_Wait(token, stream));
    assert(MPI_ERR_REQUEST == MPIX_Wait(MPIX_STREAM_REQUEST_FENCE, stream));
    MPI_Stream_ops_args_t args = {
        .flags = MPIX_STREAM_OPS_STREAM | MPIX_STREAM_OPS_COMPLETION,
        .stream = stream, .completion = &unchanged,
    };
    assert(MPI_ERR_ARG == MPIX_Send_stream(NULL, 0, MPI_INT, MPI_PROC_NULL, 0, MPI_COMM_SELF, &args));
    assert(MPI_ERR_ARG == MPIX_Waitall(0, NULL, stream, &args));
    args.flags = MPIX_STREAM_OPS_STREAM | (UINT64_C(1) << 63);
    assert(MPI_ERR_ARG == MPIX_Isend_stream(NULL, 0, MPI_INT, MPI_PROC_NULL, 0, MPI_COMM_SELF, &args));
    args.flags = MPIX_STREAM_OPS_STREAM;
    assert(MPI_ERR_RANK == MPIX_Irecv_stream(NULL, 0, MPI_INT, MPI_ANY_SOURCE, 0, MPI_COMM_SELF, NULL, &args));
    assert(MPI_ERR_TAG == MPIX_Irecv_stream(NULL, 0, MPI_INT, 0, MPI_ANY_TAG, MPI_COMM_SELF, NULL, &args));
    MPI_Datatype derived;
    CHECK(MPI_Type_contiguous(1, MPI_INT, &derived));
    CHECK(MPI_Type_commit(&derived));
    assert(MPI_ERR_TYPE == MPIX_Isend_stream(NULL, 0, derived, MPI_PROC_NULL, 0, MPI_COMM_SELF, &args));
    CHECK(MPI_Type_free(&derived));
    pthread_t thread;
    assert(0 == pthread_create(&thread, NULL, foreign_producer, stream));
    assert(0 == pthread_join(thread, NULL));
    for (int iteration = 0; iteration < 100; ++iteration) {
        struct marker first = {0}, second = {0};
        CHECK(MPIX_Stream_enqueue(stream, mark, &first));
        CHECK(MPIX_Stream_enqueue(stream, mark, &second));
        wait_marker(&second);
        size_t capacity, available;
        CHECK(MPIX_Stream_get_capacity(stream, &capacity, &available));
        assert(2 == capacity && 0 == available);
        args.flags |= MPIX_STREAM_OPS_COMPLETION;
        assert(MPI_ERR_NO_MEM == MPIX_Isend_stream(NULL, 0, MPI_INT, MPI_PROC_NULL, 0,
                                                  MPI_COMM_SELF, &args));
        assert(MPIX_STREAM_REQUEST_FENCE == unchanged);
        int error = -1;
        CHECK(MPIX_Stream_get_error(stream, &error));
        assert(MPI_SUCCESS == error);
        CHECK(MPIX_Stream_synchronize(stream));
        CHECK(MPIX_Stream_get_capacity(stream, &capacity, &available));
        assert(2 == available);
    }
    CHECK(MPIX_Stream_request_free(&token));
    CHECK(MPIX_Stream_destroy(&other));
    CHECK(MPIX_Stream_destroy(&stream));
    assert(before < atomic_load(&handler_calls));
    CHECK(MPI_Comm_set_errhandler(MPI_COMM_SELF, MPI_ERRORS_RETURN));
    CHECK(MPI_Errhandler_free(&handler));
}

struct error_observer {
    MPIX_Stream stream;
    atomic_int entered, done;
};

struct paused_callback {
    atomic_int entered, release;
};

/* Hold one executor without making MPI calls while other streams communicate. */
static int pause_executor(void *context)
{
    struct paused_callback *paused = context;
    atomic_store(&paused->entered, 1);
    while (0 == atomic_load(&paused->release)) {
        sched_yield();
    }
    return MPI_SUCCESS;
}

/* A blocked callback and an unmatched receive must not monopolize progress.
 * Destroy/recreate the other stream while those operations remain pending. */
static void test_shared_progress(int rank)
{
    MPIX_Stream stalled;
    CHECK(MPIX_Stream_create(4, 0, &stalled));
    MPI_Stream_ops_args_t args = {.flags = MPIX_STREAM_OPS_STREAM, .stream = stalled};
    int late = -1;
    CHECK(MPIX_Irecv_stream(&late, 1, MPI_INT, 1 - rank, 50, MPI_COMM_WORLD, NULL, &args));
    struct paused_callback paused = {0};
    CHECK(MPIX_Stream_enqueue(stalled, pause_executor, &paused));
    while (0 == atomic_load(&paused.entered)) {
        sched_yield();
    }
    enum { COUNT = 32768 };
    int *outgoing = malloc(COUNT * sizeof(int)), *incoming = malloc(COUNT * sizeof(int));
    assert(NULL != outgoing && NULL != incoming);
    for (int i = 0; i < COUNT; ++i) {
        outgoing[i] = rank + i;
    }
    for (int iteration = 0; iteration < 3; ++iteration) {
        MPIX_Stream other;
        CHECK(MPIX_Stream_create(4, 0, &other));
        args.stream = other;
        CHECK(MPIX_Irecv_stream(incoming, COUNT, MPI_INT, 1 - rank, 51, MPI_COMM_WORLD,
                                NULL, &args));
        CHECK(MPIX_Isend_stream(outgoing, COUNT, MPI_INT, 1 - rank, 51, MPI_COMM_WORLD,
                                &args));
        CHECK(MPIX_Fence_stream(other));
        struct marker done = {.value = &incoming[COUNT - 1], .expected = COUNT - rank};
        CHECK(MPIX_Stream_enqueue(other, mark, &done));
        wait_marker(&done); /* Neither application thread drives MPI progress. */
        CHECK(MPIX_Stream_destroy(&other));
        for (int i = 0; i < COUNT; ++i) {
            assert(1 - rank + i == incoming[i]);
        }
    }
    CHECK(MPI_Send(&rank, 1, MPI_INT, 1 - rank, 50, MPI_COMM_WORLD));
    atomic_store(&paused.release, 1);
    CHECK(MPIX_Stream_destroy(&stalled));
    assert(1 - rank == late);
    free(incoming);
    free(outgoing);
}

static pthread_mutex_t error_thread_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_t error_threads[2];
static int error_thread_count;

/* Receive truncations are reported by the worker that tests the MPI request.
 * Capture its identity without assuming callbacks arrive in submission order. */
static void record_error_thread(MPI_Comm *comm, int *error, ...)
{
    (void) comm;
    if (MPI_ERR_TRUNCATE == *error) {
        pthread_mutex_lock(&error_thread_mutex);
        assert(2 > error_thread_count);
        error_threads[error_thread_count++] = pthread_self();
        pthread_mutex_unlock(&error_thread_mutex);
    }
}

/* Simultaneously live streams must report request errors from the same worker.
 * Only one rank receives errors at a time, so a peer's earlier revocation cannot
 * replace the local receive error. Each rank checks both of its live streams. */
static void test_progress_thread_identity(int rank)
{
    MPI_Errhandler handler;
    CHECK(MPI_Comm_create_errhandler(record_error_thread, &handler));
    for (int receiver = 0; receiver < 2; ++receiver) {
        MPIX_Stream streams[2];
        MPI_Comm comms[2];
        int incoming[2], outgoing[4096] = {1, 2};
        for (int i = 0; i < 2; ++i) {
            CHECK(MPI_Comm_dup(MPI_COMM_WORLD, &comms[i]));
            CHECK(MPI_Comm_set_errhandler(comms[i], handler));
            if (rank == receiver) {
                CHECK(MPIX_Stream_create(1, 0, &streams[i]));
                MPI_Stream_ops_args_t args = {.flags = MPIX_STREAM_OPS_STREAM,
                                             .stream = streams[i]};
                CHECK(MPIX_Irecv_stream(&incoming[i], 1, MPI_INT, 1 - rank, 0,
                                       comms[i], NULL, &args));
            } else {
                (void) MPI_Send(outgoing, 4096, MPI_INT, receiver, 0, comms[i]);
            }
        }
        if (rank == receiver) {
            for (int i = 0; i < 2; ++i) {
                assert(MPI_SUCCESS != MPIX_Stream_synchronize(streams[i]));
            }
            assert(2 == error_thread_count && pthread_equal(error_threads[0], error_threads[1]));
            for (int i = 0; i < 2; ++i) {
                assert(MPI_SUCCESS != MPIX_Stream_destroy(&streams[i]));
            }
        }
        for (int i = 0; i < 2; ++i) {
            CHECK(MPI_Comm_free(&comms[i]));
        }
        CHECK(MPI_Barrier(MPI_COMM_WORLD));
    }
    CHECK(MPI_Errhandler_free(&handler));
}

/* Exercise first-create/last-destroy races with independent stream owners. */
static void *create_destroy_streams(void *context)
{
    (void) context;
    for (int iteration = 0; iteration < 25; ++iteration) {
        MPIX_Stream stream;
        CHECK(MPIX_Stream_create(2, 0, &stream));
        MPI_Stream_ops_args_t args = {.flags = MPIX_STREAM_OPS_STREAM, .stream = stream};
        CHECK(MPIX_Irecv_stream(NULL, 0, MPI_INT, MPI_PROC_NULL, 0, MPI_COMM_SELF, NULL, &args));
        CHECK(MPIX_Fence_stream(stream));
        CHECK(MPIX_Stream_destroy(&stream));
    }
    return NULL;
}

/* A kernel analogue polls error state while the shared worker progresses MPI. */
static int observe_error(void *context)
{
    struct error_observer *observer = context;
    atomic_store(&observer->entered, 1);
    int error = MPI_SUCCESS;
    do {
        CHECK(MPIX_Stream_get_error(observer->stream, &error));
        sched_yield();
    } while (MPI_SUCCESS == error);
    atomic_store(&observer->done, 1);
    return MPI_SUCCESS;
}

/* Rank zero makes no MPI calls while its callback polls for a truncation error.
 * Fences must drain failed predecessors before skipped work and joins finish. */
static void test_error_progress(int rank, int with_ulfm)
{
    MPI_Comm comm, other;
    CHECK(MPI_Comm_dup(MPI_COMM_WORLD, &comm));
    CHECK(MPI_Comm_dup(MPI_COMM_WORLD, &other));
    CHECK(MPI_Comm_set_errhandler(comm, MPI_ERRORS_RETURN));
    CHECK(MPI_Comm_set_errhandler(other, MPI_ERRORS_RETURN));
    if (0 == rank) {
        MPIX_Stream stream;
        MPIX_Stream_request receive, skipped, join, fence, pending = MPIX_STREAM_REQUEST_NULL;
        CHECK(MPIX_Stream_create(12, 0, &stream));
        int small = -1, untouched = 991;
        MPIX_Stream_status status = {-9, -9, -9, 99};
        MPI_Stream_ops_args_t args = {
            .flags = MPIX_STREAM_OPS_STREAM | MPIX_STREAM_OPS_COMPLETION,
            .stream = stream, .completion = &receive,
        };
        int never_received = -1;
        if (with_ulfm) {
            args.completion = &pending;
            CHECK(MPIX_Irecv_stream(&never_received, 1, MPI_INT, 1, 43, comm, NULL, &args));
            args.completion = &receive;
        }
        CHECK(MPIX_Irecv_stream(&small, 1, MPI_INT, 1, 40, comm, &status, &args));
        CHECK(MPIX_Ifence_stream(stream, &fence));
        struct error_observer observer = {.stream = stream};
        CHECK(MPIX_Stream_enqueue(stream, observe_error, &observer));
        args.completion = &skipped;
        args.flags |= MPIX_STREAM_OPS_DEPENDENCY;
        args.dependency = MPIX_STREAM_REQUEST_FENCE;
        CHECK(MPIX_Irecv_stream(&untouched, 1, MPI_INT, 1, 41, comm, NULL, &args));
        if (with_ulfm) {
            args.flags = MPIX_STREAM_OPS_STREAM;
            CHECK(MPIX_Send_stream(&untouched, 1, MPI_INT, 1, 44, other, &args));
        }
        MPIX_Stream_request inputs[] = {receive, skipped, pending};
        MPI_Stream_ops_args_t join_args = {.flags = MPIX_STREAM_OPS_COMPLETION, .completion = &join};
        CHECK(MPIX_Waitall(3, inputs, stream, &join_args));
        CHECK(MPIX_Wait(fence, stream));
        CHECK(MPIX_Stream_request_free(&fence));
        CHECK(MPIX_Wait(join, stream));
        struct marker done = {0};
        CHECK(MPIX_Stream_enqueue(stream, mark, &done));
        while (0 == atomic_load(&observer.entered)) {
            sched_yield();
        }
        /* Tell the sender the callback is already executing, using a separate
         * communicator. After this handshake the host does no MPI progress. */
        CHECK(MPI_Send(NULL, 0, MPI_BYTE, 1, 42, MPI_COMM_WORLD));
        wait_marker(&done);
        assert(1 == atomic_load(&observer.done));
        assert(MPI_SUCCESS != MPIX_Stream_synchronize(stream));
        assert(991 == untouched && -9 == status.source && 99 == status.length);
        /* Completed failed inputs need no edges, but their error must survive. */
        CHECK(MPIX_Waitall(3, inputs, stream, NULL));
        assert(MPI_SUCCESS != MPIX_Stream_synchronize(stream));
        CHECK(MPIX_Stream_request_free(&receive));
        CHECK(MPIX_Stream_request_free(&skipped));
        CHECK(MPIX_Stream_request_free(&join));
        CHECK(MPIX_Stream_request_free(&pending));
        assert(MPI_SUCCESS != MPIX_Stream_destroy(&stream));
        assert(MPIX_STREAM_NULL == stream);
    } else {
        MPI_Request pending;
        int untouched = 887;
        if (with_ulfm) {
            CHECK(MPI_Irecv(&untouched, 1, MPI_INT, 0, 44, other, &pending));
        }
        CHECK(MPI_Recv(NULL, 0, MPI_BYTE, 0, 42, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
        int large[4096] = {0};
        /* A local revoke may arrive before the sender reports completion. */
        (void) MPI_Send(large, 4096, MPI_INT, 0, 40, comm);
        if (with_ulfm) {
            assert(MPI_SUCCESS != MPI_Wait(&pending, MPI_STATUS_IGNORE));
            if (MPI_REQUEST_NULL != pending) {
                CHECK(MPI_Request_free(&pending));
            }
            assert(887 == untouched);
        }
    }
    CHECK(MPI_Barrier(MPI_COMM_WORLD));
    CHECK(MPI_Comm_free(&comm));
    CHECK(MPI_Comm_free(&other));
}

struct inline_context {
    MPIX_Stream stream;
    pthread_t owner;
    int calls, error, reject_reentry;
};

/* Query from the executor without a host submission reclaiming the preceding
 * fence first. Only this callback should still occupy a capacity slot. */
static int check_async_capacity(void *context)
{
    MPIX_Stream stream = context;
    size_t capacity, available;
    CHECK(MPIX_Stream_get_capacity(stream, &capacity, &available));
    assert(8 == capacity && 7 == available);
    return MPI_SUCCESS;
}

/* Capacity publication is observable by callbacks as well as the producer. */
static void test_async_capacity(void)
{
    MPIX_Stream stream;
    CHECK(MPIX_Stream_create(8, 0, &stream));
    CHECK(MPIX_Fence_stream(stream));
    CHECK(MPIX_Stream_enqueue(stream, check_async_capacity, stream));
    CHECK(MPIX_Stream_synchronize(stream));
    CHECK(MPIX_Stream_destroy(&stream));
}

/* Inline callbacks must run before return, on the owner, with queries allowed
 * but recursive mutation rejected just as it is on an asynchronous executor. */
static int check_inline(void *context)
{
    struct inline_context *state = context;
    assert(pthread_equal(state->owner, pthread_self()));
    int error;
    size_t capacity, available;
    CHECK(MPIX_Stream_get_error(state->stream, &error));
    CHECK(MPIX_Stream_get_capacity(state->stream, &capacity, &available));
    assert(state->error == error && 1 == capacity && 0 == available);
    if (state->reject_reentry) {
        assert(MPI_ERR_OTHER == MPIX_Stream_synchronize(state->stream));
        assert(MPI_ERR_OTHER == MPIX_Stream_enqueue(state->stream, check_inline, state));
    }
    ++state->calls;
    return MPI_SUCCESS;
}

/* Inject a callback error without depending on a transport failure. */
static int fail_inline(void *context)
{
    struct inline_context *state = context;
    assert(pthread_equal(state->owner, pthread_self()));
    return MPI_ERR_OTHER;
}

/* Blocking mode also works with MPI_THREAD_SINGLE. Keep capacity one while
 * retaining completed tokens; errors return once and callbacks still execute. */
static void test_blocking_stream(void)
{
    MPIX_Stream stream = MPIX_STREAM_NULL;
    assert(MPI_ERR_ARG == MPIX_Stream_create(1, UINT64_C(1) << 63, &stream));
    assert(MPIX_STREAM_NULL == stream);
    CHECK(MPIX_Stream_create(1, MPIX_STREAM_CREATE_BLOCKING, &stream));
    struct inline_context state = {.stream = stream, .owner = pthread_self(), .reject_reentry = 1};
    for (int i = 0; i < 32; ++i) {
        CHECK(MPIX_Stream_enqueue(stream, check_inline, &state));
        assert(i + 1 == state.calls);
        state.reject_reentry = 0;
    }
    MPIX_Stream_request receive, join, fence;
    MPI_Stream_ops_args_t args = {.flags = MPIX_STREAM_OPS_STREAM | MPIX_STREAM_OPS_COMPLETION,
                                 .stream = stream, .completion = &receive};
    MPIX_Stream_status status = {-1, -1, -1, 999};
    CHECK(MPIX_Irecv_stream(NULL, 0, MPI_BYTE, MPI_PROC_NULL, 0, MPI_COMM_SELF, &status, &args));
    assert(MPI_PROC_NULL == status.source && 0 == status.length);
    MPIX_Stream_request inputs[] = {receive, MPIX_STREAM_REQUEST_NULL, receive};
    MPI_Stream_ops_args_t join_args = {.flags = MPIX_STREAM_OPS_COMPLETION, .completion = &join};
    CHECK(MPIX_Waitall(3, inputs, stream, &join_args));
    CHECK(MPIX_Ifence_stream(stream, &fence));
    CHECK(MPIX_Wait(join, stream));
    CHECK(MPIX_Wait(fence, stream));
    assert(MPI_ERR_REQUEST == MPIX_Stream_destroy(&stream));
    CHECK(MPIX_Stream_request_free(&receive));
    CHECK(MPIX_Stream_request_free(&join));
    CHECK(MPIX_Stream_request_free(&fence));

    MPI_Errhandler previous, handler;
    CHECK(MPI_Comm_get_errhandler(MPI_COMM_SELF, &previous));
    CHECK(MPI_Comm_create_errhandler(count_error, &handler));
    CHECK(MPI_Comm_set_errhandler(MPI_COMM_SELF, handler));
    int calls = atomic_load(&handler_calls);
    assert(MPI_ERR_OTHER == MPIX_Stream_enqueue(stream, fail_inline, &state));
    assert(calls + 1 == atomic_load(&handler_calls));
    state.error = MPI_ERR_OTHER;
    assert(MPI_ERR_OTHER == MPIX_Stream_enqueue(stream, check_inline, &state));
    assert(33 == state.calls);
    MPI_Comm comm;
    CHECK(MPI_Comm_dup(MPI_COMM_SELF, &comm));
    int untouched = 991;
    status = (MPIX_Stream_status) {-1, -1, -1, 999};
    assert(MPI_ERR_OTHER == MPIX_Irecv_stream(&untouched, 1, MPI_INT, 0, 0,
                                             comm, &status, &args));
    assert(991 == untouched && 999 == status.length);
    CHECK(MPIX_Stream_request_free(&receive));
    CHECK(MPI_Comm_free(&comm));
    assert(MPI_ERR_OTHER == MPIX_Ifence_stream(stream, &fence));
    CHECK(MPIX_Stream_request_free(&fence));
    assert(MPI_ERR_OTHER == MPIX_Stream_synchronize(stream));
    assert(MPI_ERR_OTHER == MPIX_Stream_destroy(&stream));
    assert(MPIX_STREAM_NULL == stream && calls + 1 == atomic_load(&handler_calls));
    CHECK(MPI_Comm_set_errhandler(MPI_COMM_SELF, previous));
    CHECK(MPI_Errhandler_free(&previous));
    CHECK(MPI_Errhandler_free(&handler));
}

/* I-forms on a blocking stream complete on the caller. Use opposite send/receive
 * order on the peers, and overwrite a large send buffer immediately on return. */
static void test_blocking_exchange(int rank)
{
    enum { COUNT = 32768 };
    int *outgoing = malloc(COUNT * sizeof(int)), *incoming = malloc(COUNT * sizeof(int));
    assert(NULL != outgoing && NULL != incoming);
    for (int i = 0; i < COUNT; ++i) {
        outgoing[i] = rank + i;
    }
    MPIX_Stream stream;
    CHECK(MPIX_Stream_create(1, MPIX_STREAM_CREATE_BLOCKING, &stream));
    MPIX_Stream_request tokens[2];
    MPI_Stream_ops_args_t args = {.flags = MPIX_STREAM_OPS_STREAM | MPIX_STREAM_OPS_COMPLETION,
                                 .stream = stream};
    MPIX_Stream_status status;
    for (int step = 0; step < 2; ++step) {
        args.completion = &tokens[step];
        if (step == rank) {
            CHECK(MPIX_Isend_stream(outgoing, COUNT, MPI_INT, 1 - rank, 130, MPI_COMM_WORLD, &args));
            memset(outgoing, 0, COUNT * sizeof(int));
        } else {
            CHECK(MPIX_Irecv_stream(incoming, COUNT, MPI_INT, 1 - rank, 130,
                                   MPI_COMM_WORLD, &status, &args));
            assert(1 - rank == status.source && 130 == status.tag
                   && COUNT * sizeof(int) == status.length);
            for (int i = 0; i < COUNT; ++i) {
                assert(1 - rank + i == incoming[i]);
            }
        }
    }
    CHECK(MPIX_Waitall(2, tokens, stream, NULL));
    CHECK(MPIX_Stream_request_free(&tokens[0]));
    CHECK(MPIX_Stream_request_free(&tokens[1]));
    CHECK(MPIX_Stream_destroy(&stream));
    free(outgoing);
    free(incoming);
}

/* Two ranks cover matching, autonomous progress, ordering and lifetime. An
 * alarm makes a broken completion boundary fail instead of hanging CI. */
int main(int argc, char **argv)
{
    alarm(45);
    int provided, rank, size;
    int single = 1 < argc && 0 == strcmp(argv[1], "--test-single");
    CHECK(MPI_Init_thread(&argc, &argv, single ? MPI_THREAD_SINGLE : MPI_THREAD_MULTIPLE, &provided));
    if (single) {
        CHECK(MPI_Comm_set_errhandler(MPI_COMM_SELF, MPI_ERRORS_RETURN));
        MPIX_Stream stream = MPIX_STREAM_NULL;
        assert(MPI_THREAD_SINGLE == provided);
        assert(MPI_ERR_OTHER == MPIX_Stream_create(1, 0, &stream));
        assert(MPIX_STREAM_NULL == stream);
        test_blocking_stream();
        CHECK(MPI_Finalize());
        return 0;
    }
    assert(MPI_THREAD_MULTIPLE == provided);
    CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    CHECK(MPI_Comm_size(MPI_COMM_WORLD, &size));
    assert(2 == size);
    CHECK(MPI_Comm_set_errhandler(MPI_COMM_SELF, MPI_ERRORS_RETURN));
    CHECK(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
    test_blocking_stream();
    test_blocking_exchange(rank);
    test_operation_local(rank);
    test_join_and_forward(rank);
    test_completion_dag(rank);
    test_reuse_and_completed_inputs(rank);
    test_subscription_races();
    test_async_capacity();
    test_fences(rank);
    test_fence_prefix(rank);
    test_progress_boundaries(rank);
    test_validation();
    test_shared_progress(rank);
    test_progress_thread_identity(rank);
    pthread_t owners[2];
    for (int i = 0; i < 2; ++i) {
        assert(0 == pthread_create(&owners[i], NULL, create_destroy_streams, NULL));
    }
    for (int i = 0; i < 2; ++i) {
        assert(0 == pthread_join(owners[i], NULL));
    }
    CHECK(MPI_Barrier(MPI_COMM_WORLD));
    test_error_progress(rank, 1 < argc && 0 == strcmp(argv[1], "--test-ulfm"));
    if (0 == rank) {
        puts("MPIX CPU stream tests passed");
    }
    CHECK(MPI_Finalize());
    return 0;
}
