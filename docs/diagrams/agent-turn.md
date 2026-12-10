# Agent turn, repair, and cancellation

```mermaid
sequenceDiagram
    participant Host
    participant Agent
    participant Provider
    participant Broker as Request broker
    participant Inspector
    Host->>Agent: create_session and start_turn with the user's text
    Agent-->>Host: TurnHandle
    Agent->>Inspector: turn.started, message.user
    loop Within model, action, repair, and time budgets
        Agent->>Agent: Snapshot session Responses API transcript
        Agent->>Provider: stream(instructions, input, tools, cancellation, timeout)
        Provider-->>Agent: Text and reasoning deltas, tool fragments
        Agent->>Inspector: Partial transcript and deltas
        Provider-->>Agent: Authoritative completed response
        Agent->>Inspector: assistant.message_completed
        alt Completed action
            Agent->>Inspector: action.proposed
            alt Unknown tool or invalid arguments
                Agent->>Inspector: action.updated(failed), agent.repair
                Agent->>Agent: Append function_call_output feedback
            else Built-in tool (manage_context, describe_capability, list_pending_requests)
                Agent->>Agent: Apply built-in action (e.g. compact/prune/reset earlier transcript)
                Agent->>Inspector: action.updated(succeeded, result)
                Agent->>Agent: Append function_call_output result
            else Capability tool
                Agent->>Broker: Publish request
                Agent->>Inspector: action.updated(published, request_id)
                Agent->>Broker: Wait until the host settles it
                Broker-->>Agent: Completed, rejected, failed, cancelled, or timed out
                Agent->>Inspector: action.updated(status, result)
                Agent->>Agent: Append function_call_output feedback and count repair unless completed
            end
        else Reply with no action
            Agent->>Agent: Finish turn
        end
    end
    Agent->>Inspector: Commit final transcript and release turn admission atomically
    Agent-->>Inspector: Wake outside locks, turn.finished
    Agent-->>Host: TurnOutcome
    Note over Host,Broker: Dropping or cancelling a turn stops the stream and asks the host to cancel its request
    Host->>Agent: close_session or shutdown
    Agent->>Broker: Ask the host to cancel the session's outstanding requests
    Note over Agent,Inspector: Persistent history remains queryable, while in-memory history is removed on close
```

All `Agent` and `Provider` steps above run as tasks on the runtime's shared worker pool, so turns from many sessions run concurrently while each turn's own sequence stays as shown. That pool is either **Combo Bee**'s own Tokio runtime or, when the host calls `RuntimeBuilder::with_tokio_handle`, the host's Tokio runtime.
