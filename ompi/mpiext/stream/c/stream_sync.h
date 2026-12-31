/*
 * Copyright (c) 2026      NVIDIA Corporation. All rights reserved.
 * $COPYRIGHT$
 * $HEADER$
 * SPDX-License-Identifier: BSD-3-Clause-Open-MPI
 */
#ifndef OMPI_MPIEXT_STREAM_SYNC_H
#define OMPI_MPIEXT_STREAM_SYNC_H

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <time.h>
#include "opal/opal_portable_platform.h"

enum { STREAM_SYNC_PENDING, STREAM_SYNC_READY, STREAM_SYNC_WAITING };

/* A reusable, single-waiter notification, independent of MPI progress. The
 * queue/counter predicate carries readiness; this latch only prevents a lost
 * wakeup between testing that predicate and parking. Its owner outlives all
 * signalers, including a signaler that has published READY but still uses lock. */
struct stream_sync {
    atomic_int state;
    pthread_mutex_t lock;
    pthread_cond_t condition;
};

/* Allocate sleeping resources once per worker/host, never per operation. */
static inline int stream_sync_init(struct stream_sync *sync)
{
    atomic_init(&sync->state, STREAM_SYNC_READY);
    int error = pthread_mutex_init(&sync->lock, NULL);
    if (0 == error) {
        error = pthread_cond_init(&sync->condition, NULL);
        if (0 != error) {
            pthread_mutex_destroy(&sync->lock);
        }
    }
    return error;
}

/* Call only after the waiter and every possible signaler have stopped. */
static inline void stream_sync_destroy(struct stream_sync *sync)
{
    pthread_cond_destroy(&sync->condition);
    pthread_mutex_destroy(&sync->lock);
}

/* Arm BEFORE querying the work predicate. An exchange prevents store/load
 * reordering from clearing a concurrent notification after a failed query. */
static inline void stream_sync_arm(struct stream_sync *sync)
{
    atomic_exchange_explicit(&sync->state, STREAM_SYNC_PENDING, memory_order_acq_rel);
}

/* The uncontended signal is atomic only. WAITING includes the interval before
 * cond_wait releases lock, so the producer cannot signal just before sleep. */
static inline void stream_sync_signal(struct stream_sync *sync)
{
    if (STREAM_SYNC_WAITING == atomic_exchange_explicit(&sync->state, STREAM_SYNC_READY,
                                                       memory_order_acq_rel)) {
        pthread_mutex_lock(&sync->lock);
        pthread_cond_signal(&sync->condition);
        pthread_mutex_unlock(&sync->lock);
    }
}

/* Register and recheck under the parking lock. A prior signal takes the atomic
 * fast path; a signal racing registration either defeats the CAS or wakes us. */
static inline void stream_sync_wait(struct stream_sync *sync)
{
    if (STREAM_SYNC_READY == atomic_load_explicit(&sync->state, memory_order_acquire)) {
        return;
    }
    pthread_mutex_lock(&sync->lock);
    int expected = STREAM_SYNC_PENDING;
    if (atomic_compare_exchange_strong_explicit(&sync->state, &expected, STREAM_SYNC_WAITING,
                                               memory_order_acq_rel, memory_order_acquire)) {
        while (STREAM_SYNC_READY != atomic_load_explicit(&sync->state, memory_order_acquire)) {
            pthread_cond_wait(&sync->condition, &sync->lock);
        }
    }
    pthread_mutex_unlock(&sync->lock);
}

/* Poll a notification briefly, then use timer sleeps until it arrives. Never
 * publish WAITING: producers need only the atomic signal path. A notification
 * racing nanosleep remains READY, but cannot interrupt that sleep. Check the
 * monotonic deadline every small group of hints, rather than every load. */
static inline void stream_sync_wait_poll(struct stream_sync *sync, unsigned int spin_us,
                                         unsigned int sleep_ns)
{
    if (STREAM_SYNC_READY == atomic_load_explicit(&sync->state, memory_order_acquire)) {
        return;
    }
    struct timespec now;
    if (0 < spin_us && 0 == clock_gettime(CLOCK_MONOTONIC, &now)) {
        uint64_t start = (uint64_t) now.tv_sec * UINT64_C(1000000000) + now.tv_nsec;
        for (;;) {
            for (int i = 0; 16 > i; ++i) {
                if (STREAM_SYNC_READY == atomic_load_explicit(&sync->state, memory_order_acquire)) {
                    return;
                }
#if defined(__GNUC__) && (defined(PLATFORM_ARCH_X86_64) || defined(PLATFORM_ARCH_X86))
                __asm__ __volatile__("pause");
#elif defined(__GNUC__) && defined(PLATFORM_ARCH_AARCH64)
                __asm__ __volatile__("yield");
#else
                atomic_signal_fence(memory_order_seq_cst);
#endif
            }
            if (0 != clock_gettime(CLOCK_MONOTONIC, &now)
                || (uint64_t) now.tv_sec * UINT64_C(1000000000) + now.tv_nsec - start
                       >= (uint64_t) spin_us * 1000) {
                break;
            }
        }
    }
    const struct timespec delay = {.tv_sec = sleep_ns / 1000000000,
                                   .tv_nsec = sleep_ns % 1000000000};
    while (STREAM_SYNC_READY != atomic_load_explicit(&sync->state, memory_order_acquire)) {
        /* Recheck readiness after interruption too; restarting the remainder
         * could delay a notification that arrived while the syscall ran. */
        (void) nanosleep(&delay, NULL);
    }
}

#endif
