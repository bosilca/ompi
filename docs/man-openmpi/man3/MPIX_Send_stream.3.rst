.. _mpix_send_stream:

MPIX_Send_stream
================
.. include_body

Submit a standard-mode send or receive to a CPU or CUDA stream.

SYNTAX
------

.. code-block:: c

   #include <mpi.h>
   #include <mpi-ext.h>

   int MPIX_Send_stream(const void *buf, int count, MPI_Datatype datatype,
                        int dest, int tag, MPI_Comm comm,
                        const MPI_Stream_ops_args_t *args);
   int MPIX_Isend_stream(const void *buf, int count, MPI_Datatype datatype,
                         int dest, int tag, MPI_Comm comm,
                         const MPI_Stream_ops_args_t *args);
   int MPIX_Recv_stream(void *buf, int count, MPI_Datatype datatype,
                        int source, int tag, MPI_Comm comm,
                        MPIX_Stream_status *status,
                        const MPI_Stream_ops_args_t *args);
   int MPIX_Irecv_stream(void *buf, int count, MPI_Datatype datatype,
                         int source, int tag, MPI_Comm comm,
                         MPIX_Stream_status *status,
                         const MPI_Stream_ops_args_t *args);

DESCRIPTION
-----------

On asynchronous streams, every function returns host submission status. Send/Recv hold later stream
execution until their own operation completes; Isend/Irecv allow later
execution after initiation. A blocking call does not complete preceding
unrelated communication. An optional dependency gates the current start.

``args`` must select ``MPIX_STREAM_OPS_STREAM``. All four operations allow
``MPIX_STREAM_OPS_DEPENDENCY``. Only Isend/Irecv allow
``MPIX_STREAM_OPS_COMPLETION``, with a non-NULL output pointer. All four
allow ``MPIX_STREAM_OPS_CONTIGUOUS``, which asserts that nothing was enqueued
on the underlying native stream since the previous operation on this MPIX
stream; a CUDA stream then reuses that operation's readiness marker instead of
recording one. A false assertion is erroneous, and CPU streams ignore the bit.
Unselected fields are ignored; unknown flags and a completion flag on a
blocking call are errors. The stream and selected values are copied at acceptance. A
completion token is written at acceptance; on asynchronous streams its operation
can complete later.
Rejection leaves output handles unchanged.

A stream created with ``MPIX_STREAM_CREATE_BLOCKING`` executes on the caller
without worker threads. All four functions complete before returning execution
status; output tokens and receive metadata are terminal on return. I-forms in
this mode must be scheduled as blocking communications. Each call reclaims its
operation slot, while exported tokens remain valid until freed.

Predefined datatypes, nonnegative integer counts, fixed peers and fixed tags
are supported. Wildcards, derived datatypes and ``MPI_IN_PLACE`` are rejected.
The standard MPI communicator and matching rules apply at initiation.
``MPI_PROC_NULL`` is supported.

Successful receives publish source, tag, local receive datatype identifier
and byte length to optional ``MPIX_Stream_status`` storage. Its ``type`` is
currently the predefined datatype's Fortran handle. Pass
``MPIX_STREAM_STATUS_IGNORE`` to suppress status. A failed receive does not
update it. Completion, including failure, means buffer access has ended;
it does not free the buffer. Only success validates payload and status.

ERRORS
------

Submission errors invoke the communicator error handler. Errors during
execution publish sticky stream state and invoke that handler from a worker,
or from the caller in blocking mode. Blocking-mode submissions return the
execution error without invoking the handler a second time.
Later communication is skipped with an error. Active requests are drained
before reporting completion. Runtime ULFM enables automatic communicator
revocation to terminate unmatched operations. Without ULFM, ordinary MPI
failure/progress limitations still apply.

SEE ALSO
--------

:ref:`ompi-stream-extension` describes the complete experimental contract,
versioned arguments, supported scope and current limitations. Fortran
bindings are not available in this first implementation.
