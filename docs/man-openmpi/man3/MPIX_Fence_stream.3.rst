.. _mpix_fence_stream:

MPIX_Fence_stream
=================
.. include_body

Stream completion boundaries and nonblocking dependency joins.

SYNTAX
------

.. code-block:: c

   #include <mpi.h>
   #include <mpi-ext.h>

   int MPIX_Fence_stream(MPIX_Stream stream);
   int MPIX_Ifence_stream(MPIX_Stream stream, MPIX_Stream_request *request);
   int MPIX_Wait(MPIX_Stream_request request, MPIX_Stream stream);
   int MPIX_Waitall(int count, const MPIX_Stream_request requests[],
                   MPIX_Stream stream, const MPI_Stream_ops_args_t *args);

DESCRIPTION
-----------

On asynchronous streams these submissions do not wait on the host. Fence holds
later stream execution until all earlier MPI communication is terminal.
Ifence snapshots the same set and returns a nonblocking join token. Its
snapshot excludes itself, future operations and CPU callbacks.
``MPIX_STREAM_REQUEST_FENCE`` as a communication dependency creates the same
snapshot internally and gates that communication's start.

Wait holds later execution until its input is terminal. Waitall copies its
array and, by default, holds later execution until every listed request is
terminal. Its optional args accepts only ``MPIX_STREAM_OPS_COMPLETION``;
with that bit and a non-NULL output pointer, it returns a nonblocking join
and allows later independent work. NULL args or zero flags select a wait.
An empty list is satisfied and NULL entries are ignored.

Inputs must be live exported tokens from the same stream. They are not
consumed, and duplicates are allowed. The FENCE selector is not a valid
input token. Completion errors do not end a join before all inputs are
terminal. Blocking waits/fences reclaim the fully terminal, executed prefix
through themselves, stopping at any preceding outstanding operation.

On a stream created with ``MPIX_STREAM_CREATE_BLOCKING``, all submissions execute
to completion on the caller. These operations return execution status, and any
output token is already terminal. Earlier submissions have already completed;
each call reclaims its queue slot without consuming exported input tokens.

ERRORS
------

Controls invoke the ``MPI_COMM_SELF`` error handler. Invalid tokens return
``MPI_ERR_REQUEST``; invalid flags, array arguments or output pointers return
``MPI_ERR_ARG``. Capacity/allocation failure returns ``MPI_ERR_NO_MEM``.
Rejection leaves outputs and the sequence unchanged.

SEE ALSO
--------

:ref:`ompi-stream-extension` describes the complete experimental contract,
versioned arguments, supported scope and current limitations. Fortran
bindings are not available in this first implementation.
