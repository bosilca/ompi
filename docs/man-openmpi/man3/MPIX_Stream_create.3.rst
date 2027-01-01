.. _mpix_stream_create:

MPIX_Stream_create
==================
.. include_body

CPU/CUDA stream lifecycle, CPU callback submission and state queries.

SYNTAX
------

.. code-block:: c

   #include <mpi.h>
   #include <mpi-ext.h>

   int MPIX_Stream_create(size_t capacity, uint64_t flags, MPIX_Stream *stream);
   int MPIX_Stream_create_cuda(struct CUstream_st *native, size_t capacity,
                               MPIX_Stream *stream);
   int MPIX_Stream_get_cuda_error(MPIX_Stream stream, const int **device_error);
   int MPIX_Stream_get_capacity(MPIX_Stream stream, size_t *capacity,
                               size_t *available);
   int MPIX_Stream_get_error(MPIX_Stream stream, int *error);
   int MPIX_Stream_enqueue(MPIX_Stream stream,
                           MPIX_Stream_callback_fn *callback, void *context);
   int MPIX_Stream_synchronize(MPIX_Stream stream);
   int MPIX_Stream_destroy(MPIX_Stream *stream);
   int MPIX_Stream_request_free(MPIX_Stream_request *request);

   typedef int MPIX_Stream_callback_fn(void *context);

DESCRIPTION
-----------

Create requires a positive operation capacity, pthreads and initialized MPI.
Zero flags select an asynchronous executor and require ``MPI_THREAD_MULTIPLE``.
Its first accepted communication registers with one shared progress thread.
That worker initiates communications whose start dependencies and stream-order
constraints are satisfied, and progresses their native MPI requests. It polls
until its last registered stream is destroyed; OPAL controls yielding. The
executor handles callbacks and local joins, sleeping when it has no ready CPU
work. Idle streams are skipped without taking their mutex. Streams used only
for callbacks do not register.

``MPIX_STREAM_CREATE_BLOCKING`` executes every operation to completion on the
caller, creates no worker threads, and also supports ``MPI_THREAD_SINGLE``.
I-forms complete before returning and any output token is already terminal.
The caller drives native MPI progress when needed. The application's MPI calls
must obey its provided thread level. Every submission reclaims its slot before
return, so capacity one is sufficient for a sequential loop. Unknown flags are
rejected. The creating thread owns all mutating calls in either mode.
The two query functions may also be called from a callback.

Enqueue copies the callback and context pointers. The callback executes in
sequence, on the executor or blocking stream's caller, including in error mode,
and returns ``MPI_SUCCESS`` or an MPI
error code. Later operations wait for that callback to return; this API does
not provide a nonblocking callback submission. It must not submit or synchronize
work on its own stream.

Synchronize waits on the host for all accepted work, reclaims operation
slots and returns sticky error state. It needs no free slot. A query returns
the fixed capacity and currently available slots; completion alone does
not reclaim a slot on an asynchronous stream. A full queue rejects submission
with ``MPI_ERR_NO_MEM``. Blocking-mode submissions automatically drain/reclaim.

Request_free releases the application token, setting it to
``MPIX_STREAM_REQUEST_NULL``, without cancelling work or existing dependents.
A NULL token is accepted. Destroy rejects outstanding exported tokens with
``MPI_ERR_REQUEST``; otherwise it synchronizes, joins any executor, unregisters
any shared progress and nulls the stream, including on a communication error. A native CUDA drain failure leaves the handle
and allocations intact. The
last registered stream stops and joins the shared progress worker. Destroy before
``MPI_Finalize``. Keep buffers, statuses, contexts and MPI objects valid
through execution.

CUDA STREAMS
------------

``MPIX_Stream_create_cuda`` borrows a nondefault, nonblocking ``cudaStream_t``
(or driver ``CUstream``) in the caller's current context. CUDA 12+ and
``MPI_THREAD_MULTIPLE`` are required. It creates no CPU executor. Launch kernels
directly on the native stream; ``MPIX_Stream_enqueue`` is unsupported. The shared
MPI worker observes readiness markers on the native stream (see the
``mpix_stream_cuda_readiness`` MCA parameter) and starts each operation once the
stream reaches it. Only blocking forms and stream-side waits and fences put a
mapped-memory gate on the native stream, which holds later kernels until that
operation is terminal; I-forms add no gate. Waits and fences retain their
CPU-backend completion sets.

Device buffers require CUDA-aware Open MPI and a transport compatible with
stream gates. Managed buffers are rejected; no staging is added by this backend.
Receive status must be ignored or use the host address of mapped pinned memory.
The CUDA context must be current on the submitting thread. It and the native
stream outlive the wrapper. Neither is destroyed by ``MPIX_Stream_destroy``.

``MPIX_Stream_get_cuda_error`` returns a read-only device alias of the sticky
MPI error word, valid until wrapper destruction. Kernels may poll it using
volatile loads for best-effort observation. Communication errors allow gates to
open and subsequent communication to complete as error no-ops. Native CUDA
context failures cannot promise continued kernel execution.

Synchronize waits for both MPI and native CUDA work. A failed native CUDA drain
preserves the wrapper and its allocations, including when called by destroy.
A CUDA-only synchronization need not complete nonblocking MPI operations.
Capture/replay and GPU-initiated MPI are not implemented. Capture submissions are
rejected. Full constraints and the hardware validation status are described in
:ref:`ompi-stream-extension`.

ERRORS
------

Rejected controls invoke the error handler on ``MPI_COMM_SELF`` and leave
outputs unchanged. Asynchronous creation without thread-multiple support, or submission
from another thread, returns ``MPI_ERR_OTHER``. Bad arguments return
``MPI_ERR_ARG``; allocation/capacity failure returns ``MPI_ERR_NO_MEM``.
Execution errors invoke their MPI handler when discovered; synchronize and
destroy return the stored error without invoking it a second time. Blocking-mode
submissions also return execution errors without a second handler invocation.
Recursive control/submission from an inline callback or handler is rejected;
queries remain permitted.

SEE ALSO
--------

:ref:`ompi-stream-extension` describes the complete experimental contract,
versioned arguments, supported scope and current limitations. Fortran
bindings are not available in this first implementation.
