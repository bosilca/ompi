/*
 * Copyright (c) 2026      NVIDIA Corporation. All rights reserved.
 * $COPYRIGHT$
 * $HEADER$
 * SPDX-License-Identifier: BSD-3-Clause-Open-MPI
 */
#ifndef OMPI_MPIEXT_STREAM_C_H
#define OMPI_MPIEXT_STREAM_C_H

#include <mpi.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus)
extern "C" {
#endif

/* Compatible with CUstream/cudaStream_t, without requiring CUDA headers. */
struct CUstream_st;

typedef struct MPIX_Stream_handle *MPIX_Stream;
typedef struct MPIX_Stream_request_handle *MPIX_Stream_request;
#define MPIX_STREAM_NULL ((MPIX_Stream) 0)
#define MPIX_STREAM_REQUEST_NULL ((MPIX_Stream_request) 0)
#define MPIX_STREAM_CREATE_BLOCKING (UINT64_C(1) << 0)
OMPI_DECLSPEC extern const MPIX_Stream_request MPIX_STREAM_REQUEST_FENCE;

typedef struct MPIX_Stream_status {
    int source;
    int tag;
    /* The local predefined receive datatype's Fortran handle, not wire metadata. */
    int type;
    size_t length;
} MPIX_Stream_status;
#define MPIX_STREAM_STATUS_IGNORE ((MPIX_Stream_status *) 0)

#define MPIX_STREAM_OPS_STREAM     (UINT64_C(1) << 0)
#define MPIX_STREAM_OPS_DEPENDENCY (UINT64_C(1) << 1)
#define MPIX_STREAM_OPS_COMPLETION (UINT64_C(1) << 2)
/* Point-to-point only: the caller asserts that nothing was enqueued on the
 * underlying native stream since the previous operation on this MPIX stream,
 * so this operation shares that operation's stream position. A CUDA stream
 * then records no readiness marker for it. A false assertion is erroneous:
 * the operation may start before the work enqueued in between. CPU streams
 * ignore the flag. */
#define MPIX_STREAM_OPS_CONTIGUOUS (UINT64_C(1) << 3)

struct stream_ops_args_v1 {
    uint64_t flags;
    MPIX_Stream stream;
    MPIX_Stream_request dependency;
    MPIX_Stream_request *completion;
};
typedef struct stream_ops_args_v1 MPI_Stream_ops_args_t;

/* Callbacks run in sequence on the executor or blocking stream's caller, even
 * in error mode. They may
 * inspect stream error state, but must not submit or synchronize this stream. */
typedef int MPIX_Stream_callback_fn(void *context);

/* CPU lifecycle calls are provisional. Zero flags select asynchronous execution
 * and require MPI_THREAD_MULTIPLE. MPIX_STREAM_CREATE_BLOCKING completes every
 * submission on the caller, without worker threads; each call reclaims its slot.
 * An asynchronous stream owns an executor for callbacks and local joins. Its
 * first communication registers with one process-wide worker that initiates and
 * progresses MPI requests. The executor polls briefly, then uses timer sleeps when MPI owns the next
 * operation. Streams used only for callbacks need no progress worker.
 * The creating thread owns all submissions, synchronization and destruction.
 * Get_error/Get_capacity may also be called by the executor callback. */
OMPI_DECLSPEC int MPIX_Stream_create(size_t capacity, uint64_t flags, MPIX_Stream *stream);
/* Borrow a nondefault CUDA nonblocking stream (CUDA 12+). No CPU executor.
 * The context and native stream outlive this wrapper; graph capture is rejected.
 * Device buffers require CUDA-aware MPI. Receive status uses mapped host memory.
 * Launch kernels directly on the native stream; enqueue callbacks is CPU-only. */
OMPI_DECLSPEC int MPIX_Stream_create_cuda(struct CUstream_st *native, size_t capacity,
                                         MPIX_Stream *stream);
/* Read-only device pointer valid until wrapper destruction. */
OMPI_DECLSPEC int MPIX_Stream_get_cuda_error(MPIX_Stream stream, const int **device_error);
OMPI_DECLSPEC int MPIX_Stream_get_capacity(MPIX_Stream stream, size_t *capacity,
                                          size_t *available);
OMPI_DECLSPEC int MPIX_Stream_get_error(MPIX_Stream stream, int *error);
OMPI_DECLSPEC int MPIX_Stream_enqueue(MPIX_Stream stream, MPIX_Stream_callback_fn *callback,
                                     void *context);
OMPI_DECLSPEC int MPIX_Stream_synchronize(MPIX_Stream stream);
OMPI_DECLSPEC int MPIX_Stream_destroy(MPIX_Stream *stream);
OMPI_DECLSPEC int MPIX_Stream_request_free(MPIX_Stream_request *request);

/* Asynchronous streams return submission status to the host. Blocking variants
 * hold later stream execution for their own completion, without joining earlier
 * communication. Only I-forms accept the optional COMPLETION field. A stream
 * created with CREATE_BLOCKING completes even I-forms before returning, reports
 * execution status, and returns already-complete tokens when requested. */
OMPI_DECLSPEC int MPIX_Send_stream(const void *buf, int count, MPI_Datatype datatype,
                                  int dest, int tag, MPI_Comm comm,
                                  const MPI_Stream_ops_args_t *args);
OMPI_DECLSPEC int MPIX_Isend_stream(const void *buf, int count, MPI_Datatype datatype,
                                   int dest, int tag, MPI_Comm comm,
                                   const MPI_Stream_ops_args_t *args);
OMPI_DECLSPEC int MPIX_Recv_stream(void *buf, int count, MPI_Datatype datatype,
                                  int source, int tag, MPI_Comm comm,
                                  MPIX_Stream_status *status, const MPI_Stream_ops_args_t *args);
OMPI_DECLSPEC int MPIX_Irecv_stream(void *buf, int count, MPI_Datatype datatype,
                                   int source, int tag, MPI_Comm comm,
                                   MPIX_Stream_status *status, const MPI_Stream_ops_args_t *args);

/* Fences snapshot preceding MPI communications, excluding themselves. Tokens
 * are non-consuming inputs and must be freed before destroying their stream.
 * Waitall permits only COMPLETION in args; selecting it creates a nonblocking
 * join. NULL args (or zero flags) makes Waitall hold later stream execution. */
OMPI_DECLSPEC int MPIX_Fence_stream(MPIX_Stream stream);
OMPI_DECLSPEC int MPIX_Ifence_stream(MPIX_Stream stream, MPIX_Stream_request *request);
OMPI_DECLSPEC int MPIX_Wait(MPIX_Stream_request request, MPIX_Stream stream);
OMPI_DECLSPEC int MPIX_Waitall(int count, const MPIX_Stream_request requests[],
                              MPIX_Stream stream, const MPI_Stream_ops_args_t *args);

/* Profiling entry points have the same signatures as their MPIX counterparts. */
OMPI_DECLSPEC int PMPIX_Stream_create(size_t capacity, uint64_t flags, MPIX_Stream *stream);
OMPI_DECLSPEC int PMPIX_Stream_create_cuda(struct CUstream_st *native, size_t capacity,
                                          MPIX_Stream *stream);
OMPI_DECLSPEC int PMPIX_Stream_get_cuda_error(MPIX_Stream stream, const int **device_error);
OMPI_DECLSPEC int PMPIX_Stream_get_capacity(MPIX_Stream stream, size_t *capacity,
                                           size_t *available);
OMPI_DECLSPEC int PMPIX_Stream_get_error(MPIX_Stream stream, int *error);
OMPI_DECLSPEC int PMPIX_Stream_enqueue(MPIX_Stream stream, MPIX_Stream_callback_fn *callback,
                                      void *context);
OMPI_DECLSPEC int PMPIX_Stream_synchronize(MPIX_Stream stream);
OMPI_DECLSPEC int PMPIX_Stream_destroy(MPIX_Stream *stream);
OMPI_DECLSPEC int PMPIX_Stream_request_free(MPIX_Stream_request *request);
OMPI_DECLSPEC int PMPIX_Send_stream(const void *buf, int count, MPI_Datatype datatype,
                                   int dest, int tag, MPI_Comm comm,
                                   const MPI_Stream_ops_args_t *args);
OMPI_DECLSPEC int PMPIX_Isend_stream(const void *buf, int count, MPI_Datatype datatype,
                                    int dest, int tag, MPI_Comm comm,
                                    const MPI_Stream_ops_args_t *args);
OMPI_DECLSPEC int PMPIX_Recv_stream(void *buf, int count, MPI_Datatype datatype,
                                   int source, int tag, MPI_Comm comm,
                                   MPIX_Stream_status *status, const MPI_Stream_ops_args_t *args);
OMPI_DECLSPEC int PMPIX_Irecv_stream(void *buf, int count, MPI_Datatype datatype,
                                    int source, int tag, MPI_Comm comm,
                                    MPIX_Stream_status *status, const MPI_Stream_ops_args_t *args);
OMPI_DECLSPEC int PMPIX_Fence_stream(MPIX_Stream stream);
OMPI_DECLSPEC int PMPIX_Ifence_stream(MPIX_Stream stream, MPIX_Stream_request *request);
OMPI_DECLSPEC int PMPIX_Wait(MPIX_Stream_request request, MPIX_Stream stream);
OMPI_DECLSPEC int PMPIX_Waitall(int count, const MPIX_Stream_request requests[],
                               MPIX_Stream stream, const MPI_Stream_ops_args_t *args);

#if defined(__cplusplus)
}
#endif
#endif /* OMPI_MPIEXT_STREAM_C_H */
