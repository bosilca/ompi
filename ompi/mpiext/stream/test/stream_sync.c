/*
 * Copyright (c) 2026      NVIDIA Corporation. All rights reserved.
 * $COPYRIGHT$
 * $HEADER$
 * SPDX-License-Identifier: BSD-3-Clause-Open-MPI
 */
#include "ompi_config.h"
/* The assertions also initialize the exchange and start its consumer. */
#undef NDEBUG
#include <assert.h>
#include <sched.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static int test_nanosleep(const struct timespec *, struct timespec *);
#define nanosleep test_nanosleep
#include "ompi/mpiext/stream/c/stream_sync.h"
#undef nanosleep

static atomic_int sleep_calls;

/* Observe fallback entry without asserting scheduler-dependent sleep duration.
 * The first publication races this call, including its check-to-sleep window. */
static int test_nanosleep(const struct timespec *delay, struct timespec *remaining)
{
    atomic_fetch_add_explicit(&sleep_calls, 1, memory_order_release);
    return nanosleep(delay, remaining);
}

struct exchange {
    struct stream_sync available, consumed;
    atomic_int published, acknowledged;
    int payload;
    bool poll;
    unsigned int spin_us;
};

/* Exercise publication visibility and wakeup races with one consumer. Yielding
 * before/after queries varies whether a signal beats registration or sleep. */
static void *consume(void *context)
{
    struct exchange *exchange = context;
    for (int i = 1; 50000 >= i; ++i) {
        for (;;) {
            stream_sync_arm(&exchange->available);
            if (i == atomic_load_explicit(&exchange->published, memory_order_acquire)) {
                break;
            }
            if (0 == i % 3) {
                sched_yield();
            }
            if (exchange->poll) {
                stream_sync_wait_poll(&exchange->available, exchange->spin_us, 1000);
            } else {
                stream_sync_wait(&exchange->available);
            }
        }
        assert(i == exchange->payload);
        atomic_store_explicit(&exchange->acknowledged, i, memory_order_release);
        stream_sync_signal(&exchange->consumed);
    }
    return NULL;
}

/* Keep the polling consumer's parking lock held throughout the exchange: both
 * its timed fallback and all producers must remain independent of that lock.
 * The host side still exercises condition waiting and notification races. */
static void test_exchange(bool poll, unsigned int spin_us)
{
    struct exchange exchange = {.poll = poll, .spin_us = spin_us};
    atomic_init(&sleep_calls, 0);
    assert(0 == stream_sync_init(&exchange.available));
    assert(0 == stream_sync_init(&exchange.consumed));
    atomic_init(&exchange.published, 0);
    atomic_init(&exchange.acknowledged, 0);
    pthread_mutex_lock(&exchange.available.lock);
    stream_sync_arm(&exchange.available);
    stream_sync_signal(&exchange.available);
    stream_sync_signal(&exchange.available);
    stream_sync_wait(&exchange.available);
    stream_sync_wait_poll(&exchange.available, exchange.spin_us, 1000);
    assert(0 == atomic_load(&sleep_calls));
    if (!exchange.poll) {
        pthread_mutex_unlock(&exchange.available.lock);
    }
    pthread_t consumer;
    assert(0 == pthread_create(&consumer, NULL, consume, &exchange));
    /* Force a parked waiter or a timer fallback before the first notification. */
    while (exchange.poll ? 0 == atomic_load_explicit(&sleep_calls, memory_order_acquire)
                         : STREAM_SYNC_WAITING != atomic_load_explicit(&exchange.available.state,
                                                                       memory_order_acquire)) {
        sched_yield();
    }
    for (int i = 1; 50000 >= i; ++i) {
        exchange.payload = i;
        atomic_store_explicit(&exchange.published, i, memory_order_release);
        stream_sync_signal(&exchange.available);
        for (;;) {
            stream_sync_arm(&exchange.consumed);
            if (i == atomic_load_explicit(&exchange.acknowledged, memory_order_acquire)) {
                break;
            }
            if (0 == i % 5) {
                sched_yield();
            }
            stream_sync_wait(&exchange.consumed);
        }
    }
    assert(0 == pthread_join(consumer, NULL));
    if (exchange.poll) {
        assert(0 < atomic_load(&sleep_calls));
        assert(STREAM_SYNC_WAITING != atomic_load(&exchange.available.state));
        pthread_mutex_unlock(&exchange.available.lock);
    }
    stream_sync_destroy(&exchange.available);
    stream_sync_destroy(&exchange.consumed);
}

/* The default make-check invocation covers all waits. Individual timer modes
 * remain selectable for sanitizer diagnostics and forced fallback checks. */
int main(int argc, char **argv)
{
    assert(2 >= argc);
    if (1 == argc) {
        test_exchange(false, 10);
        test_exchange(true, 10);
        test_exchange(true, 0);
    } else {
        assert(0 == strcmp(argv[1], "--poll") || 0 == strcmp(argv[1], "--sleep"));
        test_exchange(true, 0 == strcmp(argv[1], "--sleep") ? 0 : 10);
    }
    puts("Stream atomic synchronization tests passed");
    return 0;
}
