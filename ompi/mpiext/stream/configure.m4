# -*- shell-script -*-
# Copyright (c) 2026      NVIDIA Corporation. All rights reserved.
# $COPYRIGHT$
# $HEADER$
# SPDX-License-Identifier: BSD-3-Clause-Open-MPI

# CPU execution uses pthreads; CUDA support follows the accelerator configuration.
AC_DEFUN([OMPI_MPIEXT_stream_CONFIG], [
    AC_CONFIG_FILES([ompi/mpiext/stream/Makefile
                     ompi/mpiext/stream/c/Makefile])
    AS_IF([test "$ENABLE_stream" = "1" &&
           test "$opal_thread_type_found" = "pthreads"], [$1], [$2])
])
