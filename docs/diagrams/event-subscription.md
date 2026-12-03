# Subscription and resynchronization

Subscription and resync capture a snapshot and the start of its live tail together. Matching events after that snapshot enter the bounded queue. After `Lagged`, delivery pauses until the consumer resynchronizes.

```mermaid
sequenceDiagram
    participant Producer
    participant Hub as Event hub
    participant Consumer
    Consumer->>Hub: Subscribe with topics, scope, and limits
    Hub-->>Consumer: Snapshot at sequence S and subscription
    Producer->>Hub: Update state and queue matching event S+1
    Note over Hub: Release lock before wake callback
    Consumer->>Hub: Drain queue
    Hub-->>Consumer: Event S+1
    Producer->>Hub: Publish faster than consumer drains
    Hub->>Hub: Coalesce if possible, otherwise mark lag when limits are exceeded
    Consumer->>Hub: Drain queue
    Hub-->>Consumer: Lagged with missed sequence range
    Consumer->>Hub: Resync
    Hub->>Hub: Clear old queue and capture current state
    Hub-->>Consumer: Fresh snapshot at sequence T with new live tail
    Producer->>Hub: Update state and publish event T+1
    Consumer->>Hub: Drain queue
    Hub-->>Consumer: Event T+1
```
