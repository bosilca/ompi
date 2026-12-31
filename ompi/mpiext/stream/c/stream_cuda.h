/*
 * Copyright (c) 2026      NVIDIA Corporation. All rights reserved.
 * $COPYRIGHT$
 * $HEADER$
 * SPDX-License-Identifier: BSD-3-Clause-Open-MPI
 */
#ifndef OMPI_MPIEXT_STREAM_CUDA_H
#define OMPI_MPIEXT_STREAM_CUDA_H

#include <stdbool.h>
#include "ompi/mpiext/stream/c/mpiext_stream_c.h"

/* Private CUDA boundary: the portable scheduler never includes CUDA headers. */
struct ompi_stream_cuda;
struct ompi_stream_cuda_op;
int ompi_stream_cuda_create(struct CUstream_st *native, size_t capacity,
                            struct ompi_stream_cuda **backend);
void ompi_stream_cuda_destroy(struct ompi_stream_cuda *backend);
int ompi_stream_cuda_check(struct ompi_stream_cuda *backend);
int ompi_stream_cuda_prepare(struct ompi_stream_cuda *backend, bool blocking, bool contiguous,
                             const void *buffer, MPIX_Stream_status *status,
                             struct ompi_stream_cuda_op **operation);
int ompi_stream_cuda_enter(struct ompi_stream_cuda *backend);
void ompi_stream_cuda_leave(struct ompi_stream_cuda *backend);
int ompi_stream_cuda_ready(struct ompi_stream_cuda *backend,
                           struct ompi_stream_cuda_op *operation, bool *ready);
void ompi_stream_cuda_publish(struct ompi_stream_cuda_op *operation, bool terminal);
int ompi_stream_cuda_flush(struct ompi_stream_cuda *backend,
                           struct ompi_stream_cuda_op *operation);
bool ompi_stream_cuda_retire(struct ompi_stream_cuda *backend,
                             struct ompi_stream_cuda_op *operation, bool drained);
int ompi_stream_cuda_synchronize(struct ompi_stream_cuda *backend);
void ompi_stream_cuda_error(struct ompi_stream_cuda *backend, int error);
const int *ompi_stream_cuda_error_pointer(struct ompi_stream_cuda *backend);
#endif
