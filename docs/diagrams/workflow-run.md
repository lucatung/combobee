# Workflow run

The desktop application evaluates a workflow on the engine's worker thread, never on the UI thread. A run can start from the toolbar or from the agent's `workflow.run` capability; both go through the same workbench. The agent's request is the one host operation that does not finish instantly, so the dispatcher answers it in two steps.

```mermaid
sequenceDiagram
    participant Agent
    participant Dispatcher as Dispatcher (UI thread)
    participant Bench as Workbench (UI thread)
    participant Engine as Engine worker thread
    participant Window as Window loop
    Agent->>Dispatcher: CapabilityRequest workflow.run (via the host event queue)
    Dispatcher->>Bench: state is idle and the workflow has nodes?
    alt Busy, live, or empty
        Dispatcher->>Agent: Rejected (not_applicable) with the reason
    else Idle
        Dispatcher->>Bench: run_once
        Bench->>Engine: Snapshot of the workflow and a ticket
        Dispatcher->>Agent: Responder.accepted and Responder.running
        Dispatcher->>Dispatcher: Keep the Responder with the ticket
        loop Every node in topological order
            Engine->>Engine: Pull the next frame (source) or run the operator
        end
        Engine->>Bench: Publish the report to the single slot
        Engine-->>Window: Wake callback, outside any lock
        Window->>Bench: poll collects the report
        Window->>Dispatcher: complete_run
        Dispatcher->>Agent: Responder.completed with per-node status, size, and statistics
    end
    Note over Engine,Bench: A live run publishes the newest report in the same slot, so an older report that nobody collected is replaced, but a requested run keeps its ticket
    Note over Agent,Dispatcher: A cancellation request does not stop the engine, so the request completes when the run does
```

## Live mode and edits

While a live run is active, the workbench forwards each edit to the engine at the next frame, and the engine swaps the workflow in before its next evaluation. A source whose parameters did not change keeps its position in the stream; a changed source restarts its sequence.

```mermaid
sequenceDiagram
    participant UI as Canvas, inspector, or dispatcher
    participant Bench as Workbench
    participant Engine as Engine worker thread
    UI->>Bench: Edit the workflow (revision increases)
    Bench->>Bench: poll sees a newer revision than the one sent
    Bench->>Engine: update with a fresh snapshot
    Engine->>Engine: Next evaluation uses the new graph and reopens changed sources
    Engine->>Bench: Publish the report, and the workbench marks it fresh
```
