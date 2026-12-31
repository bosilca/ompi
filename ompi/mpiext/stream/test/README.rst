Stream regression tests
=======================

Configure Open MPI with ``--enable-mpi-ext=stream``. After building Open MPI,
run the tests from ``ompi/mpiext/stream/c`` in the build tree. The
``make check`` target builds the MPI programs and runs the standalone tests.
Use ``make check-stream`` for the two-rank CPU regression.

``stream_cpu.c`` runs with exactly two MPI ranks and a 45-second watchdog.
It tests operation-local blocking, receive/forward dependencies, nonblocking
Waitall joins, explicit and implicit fence snapshots, receive metadata,
single-producer rejection, atomic rejection, capacity reclamation, token
lifetime, returning error handlers and autonomous progress during a CPU
callback. With ``--test-ulfm`` it also leaves a receive unmatched and
requires automatic revocation to terminate it.
It also checks revocation of a different communicator when its operation is
skipped, so the remote peer is not stranded. ``--test-single`` is a separate
one-rank check that asynchronous creation rejects insufficient thread support
while blocking streams work with ``MPI_THREAD_SINGLE``.

Blocking-mode tests verify callback execution on the owner before return,
recursive-mutation rejection, capacity-one reuse, completed receive status,
joins and exported-token lifetimes. Large I-form exchanges overwrite send
buffers immediately on return and verify receive contents. Callback failures
must return once through the handler, preserve sticky error state, allow later
callbacks and complete skipped communications without modifying buffers/status.

Shared-progress tests keep a callback blocked and a receive unmatched on one
stream while another stream exchanges large messages and is destroyed/recreated.
Truncation handlers verify that simultaneously live streams use the same
completion worker. That identity check takes turns receiving errors on each rank
so peer revocation cannot replace the local receive error before its handler runs.
Independent producer threads repeatedly create and destroy their own streams
to exercise shared-worker startup and teardown.
Boundary tests keep an early receive pending while 32 blocking receives and
Waitall operations complete in sequence, verifying that progress passes retained
old boundaries while later callbacks remain ordered behind the current one.
Fence-prefix tests complete a later receive first, reclaim predecessors after
fence submission, and leave a receive between two fences pending. They check
that each fence covers exactly its own prefix after external tokens are freed.
Error tests also exercise explicit and implicit fences while revoked requests
drain and subsequent communication is skipped.
The completion-DAG test chains 1,024 nonblocking joins with shared and duplicate
inputs, releases intermediate handles, and reuses a retained terminal token
after a full host drain. It checks propagation while neither application thread
drives MPI progress, plus completed-input joins and an empty fence prefix.
An all-null, nonempty Waitall list must also produce a usable completion token.
Reuse tests retain more completed tokens than queue capacity, combine completed
and unfinished inputs, reject a join after two valid duplicate inputs, and free
old tokens before later unmatched work is submitted. Earlier ready joins must
remain independent of that later work. Error tests also reuse completed failed
inputs after a full drain.

With the matching Open MPI installation on your path, the shared-memory
regression, ULFM and single-thread cases can be launched individually::

    mpirun --timeout 50 --bind-to none --mca pml ob1 --mca btl self,sm \
        --mca smsc '^cma' -n 2 ./stream_cpu
    mpirun --timeout 50 --bind-to none --mca pml ob1 --mca btl self,sm \
        --mca smsc '^cma' --with-ft ulfm -n 2 ./stream_cpu --test-ulfm
    mpirun -n 1 ./stream_cpu --test-single

The second command requires an Open MPI build with fault tolerance.
Add ``--mca mpi_yield_when_idle 1`` to exercise OPAL's idle yield policy.

The C regression can also be compiled directly with ``stream.c``,
``stream_profile.c`` and ``stream_cuda.c`` against a compatible configured
Open MPI build. This requires the generated and internal headers,
``libmpi``, ``libopen_mpi``, ``libopen-pal`` and pthreads. Direct compilation
does not exercise configure integration.

The standalone ``stream_sync`` test checks 50,000 cross-thread publications per
wait policy. Its default invocation covers condition waits and both timer modes;
``--poll`` selects a 10-microsecond polling budget followed by nanosleep, and
``--sleep`` skips the polling phase. Both timer
modes force fallback before the first publication and keep the consumer's
parking mutex locked throughout the exchange. Publication visibility and all
notifications must work without acquiring that mutex, including notifications
that race entry to nanosleep. The host side still uses condition waits.

CUDA backend
------------

``stream_cuda.c`` is a two-rank driver-API regression with embedded PTX; it needs
CUDA headers and ``libcuda``, but not nvcc to compile. CUDA-enabled builds add it
to ``check_PROGRAMS`` but never to automatic ``TESTS``. Run it only on GPU
hardware with an external job timeout. Default mode communicates device buffers
and requires CUDA-aware Open MPI; ``--host-buffers`` uses mapped pinned host
buffers to exercise GPU stream ordering with CPU-only MPI. Add ``--with-ft ulfm``
to mpirun and ``--test-ulfm`` to the program to check revoked-communicator error
propagation into a kernel, local error no-ops, and native-stream survival.
Before creating the CUDA stream, the test exchanges one regular message with
its peer so that UCX initializes its CUDA support outside a gated stream.

Coverage includes repeated event/gate reuse, request forwarding, prefix fences,
nonblocking Waitall joins, operation-local blocking send completion, status,
capture rejection, capacity rejection and borrowed stream ownership. Constructor
and gate failures cannot be simulated by merely compiling: these tests must be
run on appropriate CUDA hardware before treating the backend as validated.

Jacobi CUDA kernels
-------------------

``jacobi_cuda_math.cpp`` runs the actual CUDA kernel bodies sequentially on the
CPU, checking face packing, interior/boundary separation, 49 tile shapes and
error-state skipping against an independent serial stencil. Rounded-up thread
indices exercise bounds checks. It requires a C++11 compiler, but no CUDA toolkit
or hardware; ``make check`` includes it when a C++ compiler is available. This
checks numerical logic only, not CUDA barriers, memory ordering or stream gates.

The CUDA-enabled Jacobi executable and NVRTC kernel compilation are documented
in ``../examples/README.rst``.
