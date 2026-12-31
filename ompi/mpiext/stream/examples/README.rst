Streamed 2D Jacobi
==================

``jacobi.c`` implements a five-point Jacobi stencil on a nonperiodic 2D
Cartesian decomposition. Each rank owns an ``nx`` by ``ny`` tile. Exterior
values are fixed at zero; initial temperatures depend on global coordinates.
An update replaces each cell with the average of its four neighbors.

The benchmark compares two streamed communication schedules with a traditional
host-driven MPI schedule. In CPU mode all three use the same interior and boundary
callbacks; Traditional calls them directly, without creating a stream. CUDA mode
uses the same packing, interior and boundary kernels in all three schedules. By default,
all three run, each with its own warmup and identical initial data. ``--check``
verifies each final grid.

CUDA execution
--------------

The optional ``jacobi_stream_cuda`` executable adds ``--cuda`` to the existing
CLI; without it the executable still runs the CPU implementation. On a GPU host
with CUDA-aware Open MPI and the ``stream,cuda`` extensions enabled::

    mpirun -n 4 ./jacobi_stream_cuda 256 256 200 --cuda --warmup 20 --compare --check

The example fails explicitly if CUDA is requested from the CPU-only
executable, if Open MPI is not CUDA-aware, or if no suitable GPU is visible.
It never silently substitutes CPU computation. The CUDA stream backend's
transport and device requirements also apply. In particular, before the first
schedule creates a stream, CUDA mode exchanges every halo buffer once with
regular MPI, so that UCX initializes its CUDA support outside a gated stream.

By default each rank selects ``node_local_rank % visible_device_count``. A
rank's ``CUDA_VISIBLE_DEVICES`` setting determines its visible device list;
``--device N`` overrides the visible index on each rank. Multiple ranks can
therefore share a GPU. Use placement appropriate to the GPU machine before
interpreting timings.

Both grids and all alternating send/receive halos reside in device memory.
Initial data are copied to the GPU outside timing. ``--check`` copies the final
grid back after the batch and reuses the existing global serial reference.
No staging copy is added around each MPI message. Exterior halos are reset to
zero, and one-cell-wide/high tiles use the same boundary convention as CPU mode.

Requests and Ifence borrow a native ``CU_STREAM_NON_BLOCKING`` stream through
``MPIX_Stream_create_cuda``. They reuse the same communication schedules below;
compute submission launches CUDA kernels directly instead of CPU callbacks.
There is one in-stream completion wait per step and one host MPIX synchronization
at the end of each warmup/measured batch. CUDA kernels and timing events do not
consume MPIX operation capacity: reserve nine operations per Requests step or
ten per Ifence step. Device buffers and contexts remain valid until the drain.

Traditional creates **no MPIX stream or MPIX progress worker**. It posts ordinary
receives, launches packing on the native CUDA stream, and waits for packing to
finish before posting sends. It then calls ``MPI_Waitall`` before launching the
interior and boundary kernels. Alternating receive slots remain safe: the
preceding iteration's packing synchronization already finished the boundary
reader from two iterations ago. The final native-stream synchronization includes
the last update. Thus its host waits are explicit and communication does not
overlap stencil computation.

All three cases launch identical kernels with the same 256-thread blocks and
arithmetic. Empty interiors are skipped consistently. Every thread checks an
error word before storing a cell; Traditional uses an immutable success word,
and MPIX cases use their stream's error state. Both words are in device memory,
and threads load them alongside their stencil operands, so the check does not
delay the computation. GPU kernels are built without
floating-point multiply/add contraction. Identical work does not guarantee
identical compute time under contention or frequency changes.

CUDA records a timing event before each batch and after each boundary kernel.
After the final drain, adjacent-event elapsed times supply each step's duration;
there are no per-step host waits for statistics. The same maximum-across-ranks,
mean and population standard deviation calculations apply. These intervals
include packing, communication waits, compute and submission gaps on the GPU
timeline, starting when the first event executes. They exclude the host-to-first-
event startup delay. ``Batch/step`` still uses host ``MPI_Wtime`` and includes
submission, that startup delay, final communication and the final drain. CPU
step intervals retain their existing host clock; timer overhead is included in
each backend's measurements.

Build the GPU kernels without a GPU
-----------------------------------

``jacobi_cuda_kernels.cu`` is ordinary CUDA C++ source. The build helper
``compile_jacobi_cuda.py`` compiles it through NVRTC and embeds PTX in a generated
header, so ``nvcc`` is not required. `NVRTC supports compilation without a GPU
<https://docs.nvidia.com/cuda/nvrtc/index.html#system-requirements>`_. The example uses the driver API and needs no
NVRTC library at runtime. Module loading and JIT happen before warmup/timing.
The helper defaults to the lowest NVRTC-supported target at least ``compute_60``;
``--arch 80`` selects another target. The executable checks that the selected GPU
meets the generated target.

CUDA-enabled builds add ``jacobi_stream_cuda`` to ``check_PROGRAMS``, but never
execute it automatically with ``--cuda``. PTX generation requires Python and the
CUDA toolkit's NVRTC library. ``JACOBI_CUDA_FLAGS`` can supply ``--arch`` or
``--nvrtc-library /path/to/libnvrtc.so`` to the build helper.

For direct compilation against the standalone extension, in a fresh output
directory on the build host (set ``source_root`` and ``stream_lib`` first)::

    example_dir="$source_root/ompi/mpiext/stream/examples"
    python3 "$example_dir/compile_jacobi_cuda.py" \
        "$example_dir/jacobi_cuda_kernels.cu" jacobi_cuda_ptx.h
    mpicc -std=gnu11 -O2 -DJACOBI_HAVE_CUDA=1 -I. -I"$source_root" \
        "$example_dir/jacobi.c" -L"$stream_lib" -Wl,-rpath,"$stream_lib" \
        -lmpix_stream -lcuda -lpthread -lm -o jacobi_stream_cuda

The ``jacobi_cuda_math`` test executes the kernel bodies on the CPU over 49
tile shapes and compares the result with an independent serial stencil.
It checks arithmetic and indexing. GPU barriers, memory ordering and stream
execution require a separate run on CUDA hardware.

Ifence schedule: no per-communication requests
----------------------------------------------

Select ``enqueue_steps_ifence`` with ``--ifence``. Sends and receives specify
only the stream in their operation arguments; none returns a request.

.. code-block:: text

   Irecv four faces into receive_slot[k % 2]
   enqueue pack_faces(grid[k % 2], send_slot[k % 2])
   Isend four packed faces
   Ifence                                      -> halos_done
   enqueue update_interior                     // overlaps communication
   Wait(halos_done)                             // one local stream gate
   enqueue update_boundary

``MPIX_Ifence_stream`` snapshots preceding MPI communications and returns
one aggregate completion token without holding subsequent independent work.
``MPIX_Wait`` on that token holds the boundary callback until the snapshot
completes. Both calls return to the submitting CPU without waiting for the
communications. The token is freed after the wait has retained it.

This gate completes the current receives **and sends**. The received faces
are ready for boundary computation, and the outgoing buffers are safe to
overwrite in later iterations. Compared with the request-based schedule
below, the boundary update also waits for current sends. Both schedules
use one local completion gate per iteration and only one final host
``MPIX_Stream_synchronize`` per warmup or measured batch.

Request-based schedule
----------------------

Select the original ``enqueue_steps`` alone with ``--requests``.

.. code-block:: text

   Irecv four faces into receive_slot[k % 2]
   enqueue pack_faces(grid[k % 2], send_slot[k % 2])
   Isend four packed faces                     -> sends[k]
   enqueue update_interior                     // overlaps communication
   Waitall(receives[k], sends[k - 1])           // one local stream gate
   enqueue update_boundary                     // current sends may still run

``Waitall`` holds subsequent stream execution, not the submitting CPU.
For the first iteration, the previous sends are NULL requests. All iterations
can be queued before the single final ``MPIX_Stream_synchronize``.

Two send slots let the join wait for the *previous* sends rather than the
current ones. At the end of iteration ``k``, completing sends from ``k - 1``
makes their slot reusable by the pack in iteration ``k + 1``. Current sends
remain independent of boundary computation and the following iteration's
pack/interior work. All faces, including contiguous rows, are explicitly
packed so outstanding sends never retain access to a grid being overwritten.

The same join ensures all current receive halos are ready for the boundary
update. Sequential execution finishes that update before the next iteration
uses its output. Receive slots cannot be reused until their boundary reader
has finished. Width/height-one tiles are supported, including corners.

Request handles are released on the host after the join copies its inputs.
This neither waits for nor cancels work: the stream retains accepted
dependencies. The final host synchronization also drains the last sends.
Callbacks inspect sticky error state and skip computation after an error.

Traditional MPI schedule
------------------------

Select ``enqueue_steps_traditional`` alone with ``--traditional``.

This schedule creates no stream. The host calls the shared compute routines
directly and does not query stream state.

.. code-block:: text

   MPI_Irecv four faces                        // host submission
   pack_faces                                  // host execution
   MPI_Isend four packed faces                  // host submission
   MPI_Waitall(all eight requests)              // host blocks
   update_interior                             // direct host call
   update_boundary                             // direct host call
   record_step                                 // direct host call

Communication completes before computation executes on the host. The next
step can immediately pack the updated grid. There is no stream bookkeeping,
worker thread, synchronization or communication/computation overlap. Packing
and compute use the same arithmetic as the streamed cases, with stream-state
queries skipped. Ordinary host MPI calls provide communication progress.

Requests and Ifence retain their asynchronous executors and shared progress
worker. The worker initiates ready MPI communication and tracks active native
requests; the executors run callbacks and local joins and otherwise sleep.
Once activated, MPI progress continues until the last registered stream is
destroyed, but idle streams need no mutex acquisition or history scan.
``--mca mpi_yield_when_idle 1`` requests idle yielding through OPAL.
Callbacks remain completion boundaries: packing returns before sends start.
The worker change does not introduce a nonblocking callback API.

Warmup and timing
-----------------

Each schedule executes ten warmup iterations by default, configurable with
``--warmup N``. Warmup uses the same operations and timing callbacks as the
measured run. After draining warmup, the program resets both grids and all
halos, then uses an MPI barrier before starting the measured batch. Allocation,
initialization, warmup, barriers, statistics and verification are excluded
from timing. There are no per-step barriers.

In CPU mode all three schedules enqueue ``record_step`` immediately after each boundary
update. It records a rank-local ``MPI_Wtime`` timestamp in a distinct slot.
The first step's duration is its timestamp minus the host's batch start time;
subsequent durations are differences between successive timestamps. Thus the
intervals include communication, packing, computation and any gaps in stream
execution, including host submission delays. These are completion-to-completion
intervals, without an extra synchronization at each step. Timing callback and
queue overhead are included in every case.

After execution, an ``MPI_MAX`` reduction selects the largest rank-local
duration for each step. The table reports the arithmetic mean and population
standard deviation of those samples, in microseconds. This does not require
synchronized clocks across ranks. One measured step has zero standard deviation;
zero measured steps report ``n/a``.

``Batch/step`` is the maximum rank-local wall time from batch submission through
final stream synchronization, divided by the measured step count. This includes
the last outstanding sends and any final host wakeup, which may occur after the
last boundary timestamp. The maximum rank can differ between steps, so the mean
of per-step maxima can exceed this batch average. Both are reported to distinguish
step variability from overall throughput. The first measured step includes
pipeline startup; warmup does not remove that cost from the new batch.

Cases run in the order ``requests``, ``ifence``, ``traditional``. Local CPU
scheduling, debug MPI builds and instrumentation can dominate small tiles;
CPU-mode measurements describe the CPU prototype. CUDA-mode timings must be
collected and identified separately on a GPU host.

Static arguments and storage
----------------------------

Two immutable callback contexts describe ``A -> B`` and ``B -> A``. The host
never changes a context already queued for execution. Peer, tag, datatype,
count and addresses are fixed for each submitted operation. Repeated tags
match by MPI initiation order on the single stream. Only ``MPI_DOUBLE`` is
used; packing replaces column datatypes.

Grid and halo storage are independent of the iteration count. Each timestamp
slot remains valid until its batch completes. For the streamed cases, queue
capacity covers the larger of the warmup and measured batches: 14 operations
per iteration with ``--ifence`` (eight transfers, four callbacks, an Ifence
and a Wait), or 13 with the request-based join. This avoids capacity-induced
CPU synchronization, at the cost of an operation budget and timestamp storage
proportional to the batch length. The traditional case has no stream capacity
or operation descriptors. Capture/replay is not implemented by the current backend.

Build and run
-------------

Enable the ``stream`` extension when configuring Open MPI. After building
Open MPI, build ``jacobi_stream`` in ``ompi/mpiext/stream/c`` in the build
tree. Use the matching Open MPI launcher to check all three schedules::

    mpirun --bind-to none -n 4 ./jacobi_stream 256 256 200 --warmup 20 --compare --check

Replace ``--compare`` with ``--requests``, ``--ifence`` or ``--traditional``
to select one schedule. The example requires ``MPI_THREAD_MULTIPLE`` and
accepts any positive rank count. For timing comparisons, launch each
schedule separately, rotate the order and keep CPU placement fixed.

Arguments are local width, local height and iteration count. Omitting these
three values uses ``64 64 100``; the optional flags can appear in any
order after them, or alone with those defaults. ``--compare`` is the default.
``--check`` gathers the final tiles for each selected case and compares them
with a serial calculation on the whole grid. This additional collective is
outside the timed interval.

Each step submits its four receives back to back, then its four sends, so all
but the first of each group carry ``MPIX_STREAM_OPS_CONTIGUOUS`` and share its
readiness marker. ``--no-contiguous`` gives every operation its own marker,
for comparison.

Direct compilation against the prototype's standalone library is also
possible, using the worktree root as an include directory. See
``../test/README.rst`` for the existing-build validation constraints.
