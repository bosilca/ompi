# Copyright (c) 2026      NVIDIA Corporation. All rights reserved.
# $COPYRIGHT$
# $HEADER$
# SPDX-License-Identifier: BSD-3-Clause-Open-MPI

noinst_LTLIBRARIES = libmpiext_stream_c.la
ompidir = $(ompiincludedir)/mpiext
ompi_HEADERS = mpiext_stream_c.h
libmpiext_stream_c_la_SOURCES = $(ompi_HEADERS) stream.c stream_profile.c stream_sync.h stream_cuda.c stream_cuda.h

# Reuse the CUDA detection already performed for the accelerator component.
AM_CPPFLAGS = $(common_cuda_CPPFLAGS)
libmpiext_stream_c_la_LIBADD = $(accelerator_cuda_LIBS)
libmpiext_stream_c_la_LDFLAGS = $(accelerator_cuda_LDFLAGS)

include $(top_srcdir)/Makefile.mca-dso-check
check_PROGRAMS = stream_cpu jacobi_stream stream_sync
TESTS = stream_sync
# This checks the actual kernel arithmetic on a CPU; no CUDA toolkit is needed.
if OMPI_HAVE_CXX_COMPILER
check_PROGRAMS += jacobi_cuda_math
TESTS += jacobi_cuda_math
jacobi_cuda_math_SOURCES = ../test/jacobi_cuda_math.cpp
jacobi_cuda_math_CXXFLAGS = $(AM_CXXFLAGS) -std=c++11
endif
stream_sync_SOURCES = ../test/stream_sync.c
stream_sync_LDADD = $(top_builddir)/opal/lib@OPAL_LIB_NAME@.la
stream_cpu_SOURCES = ../test/stream_cpu.c
stream_cpu_LDADD = $(top_builddir)/ompi/lib@OMPI_LIBMPI_NAME@.la \
                  $(top_builddir)/ompi/libopen_mpi.la \
                  $(top_builddir)/opal/lib@OPAL_LIB_NAME@.la
jacobi_stream_SOURCES = ../examples/jacobi.c ../examples/jacobi_cuda.h
jacobi_stream_LDADD = $(stream_cpu_LDADD) -lm

# Keep the two-rank launcher explicit; make check still builds the test.
.PHONY: check-stream
check-stream: stream_cpu mca-common-dso-symlinks
	$(AM_TESTS_ENVIRONMENT) $(top_builddir)/ompi/tools/mpirun/mpirun --bind-to none -n 2 ./stream_cpu

# Compile with CUDA-enabled builds, but never run without an explicit GPU job.
if OPAL_cuda_support
check_PROGRAMS += stream_cuda jacobi_stream_cuda
stream_cuda_SOURCES = ../test/stream_cuda.c
stream_cuda_LDADD = $(stream_cpu_LDADD) $(accelerator_cuda_LIBS)
stream_cuda_LDFLAGS = $(accelerator_cuda_LDFLAGS)

jacobi_stream_cuda_SOURCES = ../examples/jacobi.c ../examples/jacobi_cuda.h
jacobi_stream_cuda_CPPFLAGS = $(AM_CPPFLAGS) -DJACOBI_HAVE_CUDA=1
jacobi_stream_cuda_LDADD = $(jacobi_stream_LDADD) $(accelerator_cuda_LIBS)
jacobi_stream_cuda_LDFLAGS = $(accelerator_cuda_LDFLAGS)
# Override on the make command line to select --arch or --nvrtc-library.
JACOBI_CUDA_FLAGS =
# Generate PTX only when compiling the optional example. NVRTC runs on the CPU;
# the CUDA driver and GPU are not involved in this build step.
$(jacobi_stream_cuda_OBJECTS): jacobi_cuda_ptx.h
jacobi_cuda_ptx.h: $(srcdir)/../examples/jacobi_cuda_kernels.cu $(srcdir)/../examples/compile_jacobi_cuda.py
	$(PYTHON) $(srcdir)/../examples/compile_jacobi_cuda.py $(JACOBI_CUDA_FLAGS) $< $@
CLEANFILES = jacobi_cuda_ptx.h
endif
