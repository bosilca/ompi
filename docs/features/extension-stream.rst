.. _ompi-stream-extension:

Stream extension
================

The experimental ``stream`` extension implements an ordered CPU executor
for MPI communication and application callbacks, and an experimental backend
that borrows an application CUDA stream. It is a first implementation
of the stream proposal, with C bindings using Open MPI's native ABI.

Build and runtime requirements
------------------------------

Select it explicitly with ``--enable-mpi-ext=stream`` (or a list containing
``stream``). It requires the ``pthreads`` thread component and is not enabled
by the default extension selection. Applications include ``mpi.h`` and
``mpi-ext.h`` and can test ``OMPI_HAVE_MPI_EXT_STREAM``.

Asynchronous streams require ``MPI_Init_thread`` with ``MPI_THREAD_MULTIPLE``.
A blocking stream executes on its caller and also supports ``MPI_THREAD_SINGLE``;
the application's MPI calls must obey the provided thread level.
Each asynchronous CPU stream has a sequential executor thread and registers for shared MPI
progress when it accepts its first communication. Registered streams share one
thread, which initiates eligible communications, tests their native requests and
drives ``opal_progress`` while callbacks run or the host does other work. The
executor runs callbacks and local joins; it never initiates asynchronous MPI. The shared worker starts on the first registration
and stops when the last registered stream is destroyed. Streams containing only
callbacks or empty joins neither start nor keep this thread alive. A pending
receive or a blocked callback on one stream does not prevent progress on
another. Applications need no explicit progress calls. The CPU backend does
not assign worker affinity automatically. CUDA streams use the same MPI worker
and have no CPU executor, as described below.

The shared progress thread polls continuously while any registered stream exists,
including after its queue drains. Yielding is controlled solely by OPAL's normal
MPI progress policy: use ``--mca mpi_yield_when_idle 1`` to request idle yielding.
The extension adds no backoff to that MPI worker; once activated, progress can
consume a CPU even with empty queues. Host waits remain passive. Executor waits
use the bounded polling and timer-sleep policy described below.

The submitting thread compiles the sequence into two bounded operation queues:
callbacks and joins for the executor, and communication for the shared worker.
Each consumer advances its own cursor. Sequence gates between the queues preserve
API ordering: nonblocking communication permits passage after initiation,
blocking communication after completion, and callbacks after return. Explicit
start dependencies and join completion counters remain separate from these gates.
The worker skips idle streams using queue queries. For active native requests it
reads the completion flag and calls the request test only once a request has
finished (or, under ULFM, has failed), so each worker pass calls
``opal_progress`` once, however many requests are pending. A pending gate holds
that queue while other streams and MPI progress continue.

A private stream notification primitive provides atomic arm/query/signal paths.
When its queue or an ordering gate prevents execution, the executor polls this
notification with processor hints (``PAUSE`` on x86, ``YIELD`` on AArch64) until
a monotonic timeout expires. It then repeats ``nanosleep`` and notification
checks until notified. Each new wait starts a fresh polling interval. Other
architectures use atomic polling without a processor hint.

The executor never registers as a condition waiter: its producers only publish
the atomic notification. A notification arriving during a timer sleep remains
visible, but does not interrupt that sleep. Host synchronization retains the
mutex/condition path, with registration and rechecking preventing lost wakeups.
It waits for terminal operations and passage of both queues. Neither wait uses
Open MPI sync objects or recruits another MPI progress worker.

Executor tuning is registered on the first asynchronous CPU stream creation and
is fixed for the process. Set it with MCA options or their ``OMPI_MCA_``
environment-variable equivalents:

* ``mpix_stream_spin_us``: polling timeout in microseconds, default ``10``.
  Zero skips polling. The deadline is checked after groups of 16 hints; this
  is a polling budget, not a real-time scheduling guarantee.
* ``mpix_stream_sleep_ns``: positive requested sleep interval in nanoseconds,
  default ``50000`` (50 microseconds). After the polling timeout, sleeps repeat
  without a new polling phase until a notification arrives.
* ``mpix_stream_timer_slack_ns``: Linux executor timer-coalescing allowance,
  default ``1`` nanosecond. Zero preserves the inherited allowance. It affects
  only the executor thread and is ignored on other platforms; if the OS rejects
  the hint, its existing policy remains in effect.

Negative values, or a zero sleep interval, make asynchronous creation return
``MPI_ERR_ARG`` through the normal error-handler path. Blocking and CUDA streams
do not use these parameters. Requested sleeps may take longer because of timer
resolution, coalescing and scheduling. A drained asynchronous stream still
polls periodically until destroyed; choosing a shorter sleep trades idle CPU
time for response latency. This policy does not change callback ordering or
the communication worker's OPAL yield policy.

CUDA streams register two parameters of their own on the first CUDA stream
creation, also fixed for the process:

* ``mpix_stream_cuda_readiness``: how the communication worker detects that
  the native stream reached an operation, default ``event``. ``event``
  queries each operation's CUDA event. ``scan`` relies on events completing
  in stream order: once the oldest pending operation's event has completed,
  it queries later events, newest first, and one completed query marks every
  earlier operation ready. ``counter`` replaces the events with a stream
  memory write of a sequence number, which the worker reads from host memory.
  Querying a completed event costs the worker about a microsecond; the
  counter write costs the submitting thread about as much, and also costs
  time on the GPU.
* ``mpix_stream_cuda_scan_window``: positive number of queued operations,
  starting with the oldest pending one, that a ``scan`` check may query,
  default ``16``.

An invalid value makes CUDA stream creation fail.

For profiling with Nsight Systems, build the extension with
``-DOMPI_MPIX_STREAM_NVTX=1`` in ``CPPFLAGS``. The worker threads then emit
NVTX marks when an operation is found ready, started, passed or completed,
and NVTX ranges around CUDA readiness queries and OPAL progress. This needs
the NVTX v3 headers shipped with the CUDA toolkit, and is off by default.

Ordinary worker execution, completion delivery and cross-queue gates do not
acquire a shared stream mutex. A separate control lock protects submission,
descriptor reclamation and explicit capacity queries, including queries from
callbacks. The process-wide registry lock still protects worker registration
and stream lifetime.

Implemented scope
-----------------

* Standard-mode point-to-point: ``MPIX_Send_stream``, ``MPIX_Isend_stream``,
  ``MPIX_Recv_stream``, ``MPIX_Irecv_stream``.
* Dependencies, ``MPIX_Wait``, ``MPIX_Waitall``, ``MPIX_Fence_stream``, and
  ``MPIX_Ifence_stream``.
* CPU and CUDA lifecycle, CPU callback submission, capacity and sticky error queries,
  and explicit release of dependency handles.

Counts are nonnegative ``int`` values; datatypes must be predefined.
Peer and tag are fixed, with ``MPI_PROC_NULL`` supported. Wildcard receives,
derived datatypes and ``MPI_IN_PLACE`` are rejected. Argument values are
copied at acceptance; buffer contents are used when the operation executes.

Collectives, buffered sends, capture/replay, GPU-initiated MPI, Fortran bindings,
CPU-observation ``MPI_Request`` events, failure masks, agreement and an
explicit streamed revoke API remain follow-up work. Ready and synchronous
sends, wait-any/some and test APIs remain excluded from the proposal's initial
scope. This implementation does not use those operations internally to
approximate the proposed API.

Lifecycle and ownership
-----------------------

``MPIX_Stream_create(capacity, flags, &stream)`` binds submission ownership to its
calling thread. Only that thread may submit, synchronize, release tokens
or destroy the stream, even if callers from different threads would be
serialized. Multiple independent streams can be created, but a dependency
must belong to its own stream. Cross-stream matching/order is the caller's
responsibility and is not coordinated by this prototype.

Zero creation flags select asynchronous execution. The ``uint64_t`` flag
``MPIX_STREAM_CREATE_BLOCKING`` instead makes every submission execute to
completion on the calling thread, including Isend/Irecv, Ifence and Waitall with
a completion output. It creates no executor or communication worker. Native MPI
requests are progressed by the caller through the same request-completion path.
Returned tokens are already terminal, with success or error status. These
operations must be scheduled as blocking communication; an I-form on this mode
does not allow the host to post a later matching operation before it completes.
Unknown creation flags are rejected without changing the output handle.

Blocking-mode submissions return sticky execution status. Each return is also a local
synchronization point that reclaims the operation slot, so capacity one suffices
for a sequential loop even while completed tokens remain exported. Errors stay
sticky; subsequent callbacks still execute, while communications complete as
local error no-ops. Their stored error is returned without calling the handler
again. An execution error can be returned after acceptance, in which case a
requested token is valid and terminal; rejection leaves the output unchanged.
Asynchronous streams retain the submission/completion distinction below.

``MPIX_Stream_enqueue(stream, callback, context)`` adds CPU work to the
sequence. The callback has signature ``int callback(void *context)``;
``MPI_SUCCESS`` is normal completion, and any other MPI error code enters
stream error mode. Callbacks run even in error mode. They may use
``MPIX_Stream_get_error`` and ``MPIX_Stream_get_capacity``; they must not
enqueue, synchronize, destroy or release tokens on this stream, or wait for
work positioned after themselves. Context pointers are copied, not their
contents. A callback remains a completion boundary: later operations start only
after it returns. Moving MPI initiation to the shared worker does not change
that ordering rule; a nonblocking callback API is not yet implemented.
Blocking-mode callbacks run inline on the owner; recursive mutation
of that same stream is rejected, while state queries remain available.

``MPIX_Stream_synchronize`` blocks the host until every accepted operation
is terminal and every callback has returned. It reclaims all operation
slots and returns the sticky execution error, if any. It does not clear
that error. It needs no queue slot, so a full stream can always be
synchronized.

Keep communication buffers, status storage, callback contexts and MPI
objects valid through execution. ``MPIX_Stream_destroy(&stream)`` drains
the stream, joins any executor, unregisters any shared progress, and sets the handle to
``MPIX_STREAM_NULL``. All exported tokens must first be freed; otherwise
destroy returns ``MPI_ERR_REQUEST`` without destroying the stream.
After successful validation, destroy also tears down a stream with a communication
error and returns its sticky error. A native CUDA drain failure instead preserves
the wrapper and its allocations because GPU accesses may still be outstanding. Destroy all streams before ``MPI_Finalize``.

CUDA execution backend
----------------------

.. code-block:: c

   int MPIX_Stream_create_cuda(struct CUstream_st *native, size_t capacity,
                               MPIX_Stream *stream);
   int MPIX_Stream_get_cuda_error(MPIX_Stream stream, const int **device_error);

``native`` is compatible with ``cudaStream_t`` and ``CUstream``. Create it with
``cudaStreamNonBlocking`` / ``CU_STREAM_NON_BLOCKING``. The default, legacy and
per-thread default streams are rejected. The wrapper borrows the native stream
and its current CUDA context; it never destroys either. Keep that context current
on the single submitting thread for submission, capacity queries, synchronization
and destruction. CUDA streams require ``MPI_THREAD_MULTIPLE`` and have no
``CREATE_BLOCKING`` mode. They create no CPU executor.

A normal build enables this backend with CUDA-enabled Open MPI and CUDA 12 or
newer headers/libraries. Without them the constructor remains linkable and
returns ``MPI_ERR_UNSUPPORTED_OPERATION``. GPU memory operations must support
32-bit stream waits on mapped pinned host memory. Device communication buffers
must belong to the borrowed context and require Open MPI's CUDA accelerator
component; managed allocations are rejected. Host buffers are also accepted.
The backend adds no staging copies. CUDA awareness alone does not certify a
transport: its progress must not synchronize the gated application stream or
create CUDA scheduling dependencies behind that gate. Transport-specific GPU
validation is still required, particularly for staging and IPC paths.

Exchange at least one regular message (for example ``MPI_Sendrecv``) with
each peer, using the same kind of memory, before communicating with it through
a CUDA stream. UCX initializes its CUDA support lazily, on the first
communication with a peer, and that initialization allocates and frees device
memory, which waits for the whole device. If that first communication comes
from an MPIX call, the initialization runs on the shared progress worker while
a gate holds the native stream, and both ranks hang.

Launch kernels and CUDA copies directly on ``native``. The CPU callback API
``MPIX_Stream_enqueue`` is rejected for this backend. Before each accepted MPIX
call returns to the host, it records a readiness marker on ``native``: a CUDA
event, or a sequence-number write in ``counter`` mode. A point-to-point call
marked ``MPIX_STREAM_OPS_CONTIGUOUS`` records none and shares the previous
operation's marker. The shared
worker queries readiness without waiting, so it starts an operation only after
all earlier work on ``native`` has finished, applies existing request
dependencies, and initiates MPI. It services joins too, and establishes the
CUDA context during native MPI and OPAL progress. OPAL still controls
progress-worker yielding.

Only blocking operations also enqueue a gate: a mapped-memory wait and a
trailing passage event, which hold later work on ``native`` until the operation
completes. Nonblocking operations add no wait to ``native``, so later kernels
run while their communication proceeds. As with ordinary MPI, that later work
must not read a receive buffer or modify a send buffer until a wait on the
operation; a stream-side wait is the operation that holds ``native``.

.. list-table:: What holds later work on ``native``
   :header-rows: 1
   :widths: 40 60

   * - Operation
     - Later work runs once
   * - ``MPIX_Isend_stream``, ``MPIX_Irecv_stream``
     - Immediately: no gate. MPI starts after earlier work on ``native``.
   * - ``MPIX_Ifence_stream`` or ``MPIX_Waitall`` with completion output
     - Immediately: no gate. The token completes later.
   * - ``MPIX_Send_stream``, ``MPIX_Recv_stream``
     - That operation is terminal; earlier unrelated MPI work is not joined.
   * - ``MPIX_Wait``, ``MPIX_Waitall`` without completion output
     - All selected input requests are terminal.
   * - ``MPIX_Fence_stream``
     - The captured prefix of MPI communication is terminal.

A device receive completes only after native MPI completion and, where required,
a host GPUDirect RDMA write flush to the owning device. Creation rejects a device
that needs that flush but does not expose its host implementation. Receive status
is either ignored or stored in **mapped pinned host memory**, passed using its
host address; kernels can read its CUDA device alias after completion ordering.
Device-only status storage is not yet supported.

``MPIX_Stream_get_cuda_error`` returns a borrowed, read-only pointer to an
``int`` in device memory. It starts at ``MPI_SUCCESS`` and changes only when an
error is published, through one host-to-device copy on a private CUDA stream
that completes before any gate opens; error-free execution costs no transfer.
Kernels can therefore read it on every launch, or every block, at the cost of a
device memory load. A kernel may inspect it with a
volatile load for best-effort live fault observation. It is not a failure-mask
agreement or a synchronization primitive. Communication errors publish sticky
error state before opening terminal gates; later communications become local
error no-ops, while ordinary kernels can continue to a host recovery point.
CUDA context failures cannot guarantee further kernel execution. A failed native
CUDA drain leaves the wrapper allocated; it must not be treated as successfully
destroyed. Recovery from a permanently lost CUDA context is outside this version.

``MPIX_Stream_synchronize`` drains accepted MPI work **and** the borrowed CUDA
stream, including kernels after the last MPIX call. A CUDA-only synchronize does
not necessarily complete earlier nonblocking MPI communication. Gate/event
storage is bounded by capacity and reused only after MPI completion, scheduler
passage, and the trailing CUDA event. Explicit host synchronization also reclaims
slots. Exported tokens can survive this drain, as on CPU streams.

Capture is rejected before recording an MPIX operation. Graph replay needs new
MPI operation instances and generation-safe gates; neither capture nor early
matching handshakes are implemented here. All MPI initiation remains on the host
worker; GPU-initiated communication is a separate next step.

For example, the request-free halo schedule retains only a fence token:

.. code-block:: cuda

   cudaStream_t native;
   cudaStreamCreateWithFlags(&native, cudaStreamNonBlocking);
   MPIX_Stream stream;
   MPIX_Stream_create_cuda(native, capacity, &stream);
   MPI_Stream_ops_args_t args = {
       .flags = MPIX_STREAM_OPS_STREAM, .stream = stream
   };

   /* Repeat with fixed peers/tags/counts and live buffers for each step. */
   MPIX_Irecv_stream(halo, count, MPI_DOUBLE, peer, tag, comm,
                     MPIX_STREAM_STATUS_IGNORE, &args);
   pack<<<grid, block, 0, native>>>(field, outgoing);
   MPIX_Isend_stream(outgoing, count, MPI_DOUBLE, peer, tag, comm, &args);
   MPIX_Stream_request exchanged;
   MPIX_Ifence_stream(stream, &exchanged);
   interior<<<grid, block, 0, native>>>(field, next);
   MPIX_Wait(exchanged, stream);
   boundary<<<grid, block, 0, native>>>(field, halo, next);
   MPIX_Stream_request_free(&exchanged);

   MPIX_Stream_synchronize(stream);  /* Host waits only at the batch boundary. */
   MPIX_Stream_destroy(&stream);
   cudaStreamDestroy(native);

This is a schedule sketch: provision capacity for the batch, handle MPI errors
by return codes or an error handler, handle CUDA errors, and retain all buffers
through their operation lifetimes. A full stencil repeats the sends/receives for
its neighbours before the Ifence. The interior kernel overlaps the halo
exchange; only the stream-side wait holds the boundary update.

The driver-API regression in ``ompi/mpiext/stream/test/stream_cuda.c`` includes a
small embedded PTX kernel, so compiling it does not require ``nvcc``. It exercises
receive-to-send dependencies, Ifence and Waitall joins, operation-local blocking
completion, mapped status, gate reuse, contiguous operations, capture
rejection, borrowed ownership, and optional ULFM error draining. Both backend
configurations passed the CPU regressions. The GPU test passes with host
buffers, device buffers and ULFM on an 8-GPU DGX node using UCX. Other
transports, particularly staging and IPC paths, have not been validated.

The following costs were measured on that node and shape the schedules that
perform well:

* Querying a CUDA event that has completed costs the worker about 1.2
  microseconds; a pending one about 0.1. ``MPIX_STREAM_OPS_CONTIGUOUS`` lets a
  group of back-to-back operations share one marker and one successful query.
* A gate's stream wait costs about 2 microseconds of GPU time even when it is
  already satisfied, so each blocking operation or stream-side wait adds that
  much to the GPU's critical path. A timing-enabled ``cuEventRecord`` costs
  about 3 microseconds of GPU time; one recorded without timing costs
  practically nothing.
* A receive is started only when the native stream reaches its position. If
  the matching message has already arrived, UCX copies it into the device
  buffer on the shared worker while the receive is being posted, which delays
  the operations queued behind it. Submitting receives as early as their
  buffers allow, for example before a kernel that does not touch them, avoids
  this.

Driver contracts: `CUDA stream memory operations
<https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MEMOP.html>`_
and `GPUDirect RDMA memory ordering
<https://docs.nvidia.com/cuda/gpudirect-rdma/index.html#synchronization-and-memory-ordering>`_.

Ordering and completion
-----------------------

On an asynchronous stream, every communication returns host submission status after
acceptance. A blocking operation holds subsequent stream execution until
**that operation** completes. It neither waits for preceding communication
before starting nor completes the preceding prefix. A nonblocking operation
advances the execution cursor after initiation.

An explicit dependency gates the current operation's start. This initial
scheduler preserves strict issue order: an unmet start dependency holds the
stream cursor instead of allowing later operations around it. An explicit nonblocking
join, however, advances the execution cursor before its inputs complete.

Completion, successful or failed, means the operation no longer accesses
its buffers; it does not free them. Only successful completion validates
receive contents and metadata. Callback writes become visible to following
operations, and completion/status publication precedes dependent work and
host synchronization.

Versioned operation arguments
-----------------------------

.. code-block:: c

   struct stream_ops_args_v1 {
       uint64_t flags;
       MPIX_Stream stream;
       MPIX_Stream_request dependency;
       MPIX_Stream_request *completion;
   };
   typedef struct stream_ops_args_v1 MPI_Stream_ops_args_t;

``MPIX_STREAM_OPS_STREAM`` is required on all communication calls.
``MPIX_STREAM_OPS_DEPENDENCY`` selects the dependency field; an absent bit
or ``MPIX_STREAM_REQUEST_NULL`` adds no start dependency.
``MPIX_STREAM_OPS_COMPLETION`` selects a non-NULL output pointer and is
permitted only on nonblocking communication and on the join form of
``MPIX_Waitall``. Blocking communication rejects the bit even if the
pointer is NULL. ``MPIX_STREAM_OPS_CONTIGUOUS``, accepted on all four
point-to-point calls, asserts that nothing was enqueued on the native stream
since the previous operation submitted to this MPIX stream. The operation then
shares that operation's readiness marker: a CUDA stream records none for it,
and the communication worker starts it without another readiness query once
the shared position is known to be reached. The marker after a blocking
operation's gate is never shared, so such an operation records its own. A
false assertion is erroneous: the operation may start before the work enqueued
in between. CPU streams ignore the bit. Unselected fields are ignored. Unknown
flags reject submission. Validation rejection leaves outputs and the execution sequence unchanged. A CUDA
driver failure partway through recording a gate can leave native CUDA commands
queued; the wrapper retains their storage and enters error mode.

Requests, joins and fences
--------------------------

Tokens are active handles to incomplete or complete operations. Completion
does not null or inactivate them. Dependencies and waits do not consume
tokens, and a token may be used more than once or after synchronization.
``MPIX_Stream_request_free(&request)`` drops the application's reference
and nulls the handle, without cancelling the operation or invalidating
already accepted dependents. Copies of the released handle become invalid.
Exported tokens consume memory independently of the stream's slot budget.

``MPIX_Wait(request, stream)`` holds later stream execution until that
request is terminal. ``MPIX_Waitall(count, requests, stream, args)`` records
the input dependencies; NULL entries are ignored and an empty set is satisfied.
The input array can be reused after submission returns.
Only the ``COMPLETION`` flag is allowed in its optional ``args``:

* NULL ``args`` or zero flags: wait for all inputs before later execution.
* ``COMPLETION`` with a valid output pointer: return a nonblocking join
  token and allow later independent execution.

Every input must terminate before a join completes, even if another input
has already failed. ``MPIX_Fence_stream`` waits for preceding MPI
communications; ``MPIX_Ifence_stream`` returns a token for the same snapshot
without holding later independent work. ``MPIX_STREAM_REQUEST_FENCE`` as a
communication dependency takes that snapshot internally and gates its start.
The snapshot excludes the current operation, later work and CPU callbacks.
The constant is a selector, not a token accepted by wait or free.

The CPU implementation numbers accepted operations. A shared watermark advances
through an ordered list of native communications and stops at
the first unfinished communication. Each fence records the preceding sequence
boundary. Ordered fence subscriptions are satisfied as that watermark advances;
later completions cannot fill an earlier hole. This needs no temporary prefix
array and traverses each prefix entry at most once. Exact-request joins instead
count their supplied inputs, including duplicate occurrences. Errors still
require every input to become terminal before releasing a wait.
Completed inputs are validated and their final error status recorded without
retaining an edge. One unfinished input uses storage inside the operation;
two or more unfinished inputs use a separately allocated array. Duplicate
unfinished inputs still count separately. No additional input scan is needed.

Operation descriptors return to a per-stream free list only after their queue,
exported-token and dependency references are gone. Storage grows on demand and
is kept until stream destruction. Allocation and reclamation use the control
lock; neither worker needs that lock to execute or complete ordinary work.
Retained tokens can require more storage than queue capacity. Creation reserves
three capacity-sized pointer rings: two operation queues and an ordered ring of
fence subscriptions. Dependency counters and subscription closure use atomics.
Sequence numbers remain monotonic across host drains.

Capacity
--------

Capacity counts accepted operations, including callbacks and synchronization
operations, rather than bytes or native MPI requests. Completed operations
keep their slots until synchronization. A blocking wait/fence permits reclaiming
the fully completed, executed prefix through itself; an earlier unrelated
pending operation prevents reclamation beyond that point. Host synchronize
drains and reclaims the entire batch. Submission and capacity queries perform
any eligible reclamation under the control lock. Leave a slot for an in-stream fence
if one is needed. ``MPIX_Stream_get_capacity`` returns the fixed capacity
and currently available slots. Full-queue rejection is ``MPI_ERR_NO_MEM``.

Receive status
--------------

``MPIX_Stream_status`` contains ``int source``, ``int tag``, ``int type``
and ``size_t length``. On successful receive completion it reports the
matched source/tag and payload length in bytes. In this CPU prototype,
``type`` is the local receive datatype's Fortran handle, equivalent to
``MPI_Type_c2f(datatype)``; MPI does not transmit a sender datatype handle.
This encoding is provisional. ``MPIX_STREAM_STATUS_IGNORE`` suppresses
metadata. Failed/skipped receives do not update status. ``MPI_PROC_NULL``
reports MPI's empty source/tag and zero length, with the requested type.

Errors and progress
-------------------

Rejected submissions use the communication's MPI error handler, or
``MPI_COMM_SELF`` for stream controls. Invalid communicator handles use
Open MPI's no-handle error path. Rejections leave the stream healthy.
Applications may check return codes or install an appropriate error handler.

An execution error publishes sticky stream state before invoking its
communicator's error handler (``MPI_COMM_SELF`` for callbacks). A custom
handler runs on an internal worker thread, or on the caller for a blocking
stream, and must return to allow drain.
A handler running on the shared progress thread must not wait for stream
work that needs that thread.
Choose a returning handler, such as ``MPI_ERRORS_RETURN``, to exercise
recovery; MPI's default fatal handler still terminates execution.

Unstarted communication completes locally as an error no-op. Already
started operations remain pending until their underlying MPI requests are
terminal; they are never reported complete while accessing buffers.
Explicit dependencies still become terminal before a skipped dependent
operation completes, preserving buffer ordering on the error path.
Callbacks still execute and can inspect the error. Tokens and joins
therefore carry errors without permanently holding the execution cursor.

With ULFM enabled at runtime (``mpirun --with-ft ulfm``), the implementation
permanently revokes an errored operation's communicator and revokes
communicators of other outstanding and skipped operations as it drains them. This
allows an unmatched receive to terminate rather than waiting for a peer
operation that will be skipped. Without runtime ULFM, active requests
have ordinary MPI progress/failure behavior: the prototype does **not**
provide the proposal's failure-termination guarantee in that configuration.
Distributed failure masks and agreement are not implemented yet.

Example: forward after receive completion
-----------------------------------------

The source and destination post the corresponding matching operations.
No CPU synchronization is needed between the receive and the forwarding
send. The final synchronization is for host access and teardown.

.. code-block:: c

   MPIX_Stream stream;
   MPIX_Stream_request received;
   MPIX_Stream_create(8, 0, &stream);
   MPI_Stream_ops_args_t args = {
       .flags = MPIX_STREAM_OPS_STREAM | MPIX_STREAM_OPS_COMPLETION,
       .stream = stream,
       .completion = &received
   };
   MPIX_Irecv_stream(buffer, count, MPI_DOUBLE, source, tag, comm,
                     MPIX_STREAM_STATUS_IGNORE, &args);
   args.flags = MPIX_STREAM_OPS_STREAM | MPIX_STREAM_OPS_DEPENDENCY;
   args.dependency = received;
   MPIX_Send_stream(buffer, count, MPI_DOUBLE, destination, tag, comm, &args);
   MPIX_Stream_request_free(&received);
   MPIX_Stream_synchronize(stream);
   MPIX_Stream_destroy(&stream);

Example: 2D Jacobi with overlapped halo exchange
------------------------------------------------

``ompi/mpiext/stream/examples/jacobi.c`` is a runnable stencil with a 2D
Cartesian decomposition, packed faces and ping-pong grids. With ``--ifence``,
``enqueue_steps_ifence`` posts four receives, packs and posts four sends,
and takes an ``MPIX_Ifence_stream`` snapshot without requesting any individual
communication tokens. It then enqueues interior computation, a stream-side
``MPIX_Wait`` on the snapshot, and boundary computation. Interior computation
can overlap communication; the boundary update waits for all preceding
receives and sends. Only the aggregate snapshot token is tracked.

The ``enqueue_steps`` schedule instead joins individual current receive tokens
with the previous iteration's send tokens. Double-buffered send storage lets
current sends overlap boundary computation and the next iteration's work.
Both schedules use one local in-stream completion gate per iteration and
one final host synchronization per batch.

The example runs both schedules and a traditional MPI baseline by default.
The baseline posts ordinary ``MPI_Irecv``/``MPI_Isend`` operations, waits in
``MPI_Waitall`` before calling interior and boundary computation directly on
the host. It creates no stream and performs no extension bookkeeping or
stream-state queries. Each case has its
own warmup (``--warmup N``, default ten iterations) and resets to identical
initial data before measurement. Select an individual case with ``--requests``,
``--ifence`` or ``--traditional``.

Stream callbacks timestamp each boundary update without adding per-step host
synchronization to the streamed cases. After the measured batch, the example
reports the mean and population standard deviation of per-step maximum
rank-local intervals, plus the maximum rank-local batch time per step including
the final drain. Barriers precede the timed batches; reductions and optional
serial verification follow them.

All callback contexts remain immutable during execution. Provisioning capacity
for the full schedule avoids host waits for queue space. The optional
``--check`` compares the result with a serial reference after execution; see
the example's ``README.rst`` for usage.

CUDA Jacobi uses the same communication schedules with ``--cuda`` in the optional
``jacobi_stream_cuda`` executable. Both grids and all packed halos are device
allocations. All three cases launch identical CUDA kernels for packing, interior
and boundary work. Requests and Ifence use the CUDA-backed MPIX stream;
Traditional uses ordinary MPI with a native CUDA stream and no MPIX worker.
Traditional synchronizes packing before MPI sends and waits for all requests
before launching updates. The streamed cases retain one completion gate per step
and one host drain per batch.

CUDA events record completion intervals after boundary updates; mean and
population standard deviation are computed after the batch. Host ``MPI_Wtime``
still measures batch throughput including final sends/drain. Allocation,
initialization, module loading, warmup and serial-reference transfers are outside
timing. ``--device N`` selects a visible device; otherwise node-local rank selects
modulo the visible count. The example requires CUDA-aware Open MPI and the
``cuda`` query extension as well as ``stream``.

The kernels compile to embedded PTX using NVRTC, without nvcc or GPU hardware;
the generated executable links the CUDA driver. CPU reference checks and CPU
execution of kernel arithmetic passed, including ASan/UBSan. On 8 GPUs of a DGX
node with UCX, all three CUDA cases match the serial reference. The streamed
cases are about 15% faster than Traditional on a 4096 x 4096 grid, where the
interior kernel hides the exchange, but about 6 to 9 microseconds per step
slower on small grids, where per-operation worker and GPU costs dominate.
See ``ompi/mpiext/stream/examples/README.rst`` for build/run
commands, timing definitions and synchronization details.
