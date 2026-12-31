/*
 * Copyright (c) 2026      NVIDIA Corporation. All rights reserved.
 * $COPYRIGHT$
 * $HEADER$
 * SPDX-License-Identifier: BSD-3-Clause-Open-MPI
 */
#include "ompi_config.h"
#include "ompi/mpiext/stream/c/mpiext_stream_c.h"

/* Weak forwarding definitions also work on platforms without weak aliases.
 * The strong PMPIX implementations can be called by profiling interposers. */

/* Profiling entry for MPIX_Stream_create. */
__opal_attribute_weak__ int MPIX_Stream_create(size_t capacity, uint64_t flags, MPIX_Stream *stream)
{
    return PMPIX_Stream_create(capacity, flags, stream);
}

/* Profiling entry for borrowing a native CUDA stream. */
__opal_attribute_weak__ int MPIX_Stream_create_cuda(struct CUstream_st *native, size_t capacity,
                                                   MPIX_Stream *stream)
{
    return PMPIX_Stream_create_cuda(native, capacity, stream);
}

/* Profiling entry for kernel-visible error state. */
__opal_attribute_weak__ int MPIX_Stream_get_cuda_error(MPIX_Stream stream, const int **device_error)
{
    return PMPIX_Stream_get_cuda_error(stream, device_error);
}

/* Profiling entry for MPIX_Stream_get_capacity. */
__opal_attribute_weak__ int MPIX_Stream_get_capacity(MPIX_Stream stream, size_t *capacity,
                                          size_t *available)
{
    return PMPIX_Stream_get_capacity(stream, capacity, available);
}

/* Profiling entry for MPIX_Stream_get_error. */
__opal_attribute_weak__ int MPIX_Stream_get_error(MPIX_Stream stream, int *error)
{
    return PMPIX_Stream_get_error(stream, error);
}

/* Profiling entry for MPIX_Stream_enqueue. */
__opal_attribute_weak__ int MPIX_Stream_enqueue(MPIX_Stream stream, MPIX_Stream_callback_fn *callback,
                                     void *context)
{
    return PMPIX_Stream_enqueue(stream, callback, context);
}

/* Profiling entry for MPIX_Stream_synchronize. */
__opal_attribute_weak__ int MPIX_Stream_synchronize(MPIX_Stream stream)
{
    return PMPIX_Stream_synchronize(stream);
}

/* Profiling entry for MPIX_Stream_destroy. */
__opal_attribute_weak__ int MPIX_Stream_destroy(MPIX_Stream *stream)
{
    return PMPIX_Stream_destroy(stream);
}

/* Profiling entry for MPIX_Stream_request_free. */
__opal_attribute_weak__ int MPIX_Stream_request_free(MPIX_Stream_request *request)
{
    return PMPIX_Stream_request_free(request);
}

/* Profiling entry for MPIX_Send_stream. */
__opal_attribute_weak__ int MPIX_Send_stream(const void *buf, int count, MPI_Datatype datatype,
                                  int dest, int tag, MPI_Comm comm,
                                  const MPI_Stream_ops_args_t *args)
{
    return PMPIX_Send_stream(buf, count, datatype, dest, tag, comm, args);
}

/* Profiling entry for MPIX_Isend_stream. */
__opal_attribute_weak__ int MPIX_Isend_stream(const void *buf, int count, MPI_Datatype datatype,
                                   int dest, int tag, MPI_Comm comm,
                                   const MPI_Stream_ops_args_t *args)
{
    return PMPIX_Isend_stream(buf, count, datatype, dest, tag, comm, args);
}

/* Profiling entry for MPIX_Recv_stream. */
__opal_attribute_weak__ int MPIX_Recv_stream(void *buf, int count, MPI_Datatype datatype,
                                  int source, int tag, MPI_Comm comm,
                                  MPIX_Stream_status *status, const MPI_Stream_ops_args_t *args)
{
    return PMPIX_Recv_stream(buf, count, datatype, source, tag, comm, status, args);
}

/* Profiling entry for MPIX_Irecv_stream. */
__opal_attribute_weak__ int MPIX_Irecv_stream(void *buf, int count, MPI_Datatype datatype,
                                   int source, int tag, MPI_Comm comm,
                                   MPIX_Stream_status *status, const MPI_Stream_ops_args_t *args)
{
    return PMPIX_Irecv_stream(buf, count, datatype, source, tag, comm, status, args);
}

/* Profiling entry for MPIX_Fence_stream. */
__opal_attribute_weak__ int MPIX_Fence_stream(MPIX_Stream stream)
{
    return PMPIX_Fence_stream(stream);
}

/* Profiling entry for MPIX_Ifence_stream. */
__opal_attribute_weak__ int MPIX_Ifence_stream(MPIX_Stream stream, MPIX_Stream_request *request)
{
    return PMPIX_Ifence_stream(stream, request);
}

/* Profiling entry for MPIX_Wait. */
__opal_attribute_weak__ int MPIX_Wait(MPIX_Stream_request request, MPIX_Stream stream)
{
    return PMPIX_Wait(request, stream);
}

/* Profiling entry for MPIX_Waitall. */
__opal_attribute_weak__ int MPIX_Waitall(int count, const MPIX_Stream_request requests[],
                              MPIX_Stream stream, const MPI_Stream_ops_args_t *args)
{
    return PMPIX_Waitall(count, requests, stream, args);
}
