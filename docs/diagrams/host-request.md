# Host request

**Combo Bee** validates and publishes a request; the host decides whether and how to execute it and reports the outcome. Events flow to the host on a one-way queue, and the host answers by reporting back through the runtime, which applies the report at once. The agent waits for a settled record before continuing.

```mermaid
sequenceDiagram
    participant Agent
    participant Broker as Request broker
    participant Queue as Host event queue
    participant Host as Host dispatcher
    participant Ops as Host operation
    participant Inspector
    Agent->>Broker: Publish proposal with turn, causation, and timeout
    Broker->>Broker: Validate input schema and size limit
    alt Invalid input
        Broker-->>Agent: Validation error (never reaches the host)
    else Valid
        Broker->>Inspector: Record request as published
        Broker->>Queue: Check for room, then push CapabilityRequest
        Queue-->>Host: "Wake callback, outside Combo Bee locks"
        Host->>Queue: try_recv / drain / recv / poll_recv
        Host->>Host: Check application state, references, and policy
        alt Host declines
            Host->>Broker: Runtime::report or Responder.rejected
        else Host accepts
            Host->>Broker: Responder.accepted (optional host operation ID)
            Host->>Ops: Dispatch on the host's own thread or worker, with the Responder
            opt Long-running work
                Ops->>Broker: Responder.running, Responder.progress
            end
            Ops-->>Host: Domain result
            Ops->>Broker: Responder.completed or Responder.failed
        end
        Broker->>Broker: Apply the report at once: check lifecycle and the output size limit
        opt Report refused
            Broker-->>Host: ReportError (request unchanged, except oversized output fails it)
        end
        Broker->>Inspector: Record each lifecycle change
        Broker-->>Agent: Settled record
    end
    Note over Broker,Host: When the deadline passes, the request is timed_out and the host receives CancelRequested
    Note over Broker,Host: A later terminal report is still recorded and marked late
```

## Cooperative cancellation

```mermaid
sequenceDiagram
    participant Agent
    participant Broker as Request broker
    participant Queue as Host event queue
    participant Host as Host dispatcher
    Agent->>Broker: Cancel (turn cancelled, session closed, or shutdown)
    Broker->>Broker: Status cancel_requested, cancel the request token
    Broker->>Queue: Push CancelRequested (same queue that delivered the request)
    Queue-->>Host: Wake callback or blocked receive
    alt Host stops the operation
        Host->>Broker: Responder.cancelled
    else Host finishes anyway
        Host->>Broker: Responder.completed or Responder.failed
    end
    Broker->>Broker: Applies the report at once
    Note over Agent,Broker: A cancelled turn waits a bounded grace period for confirmation, then ends
```
