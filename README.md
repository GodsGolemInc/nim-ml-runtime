# nim-ml-runtime

ML Runtime for distributed tensor management, scheduling, and observability.

## Overview

nim-ml-runtime provides runtime infrastructure for ML workloads:

- **Tensor Store** - Content-addressed storage with eviction policies
- **Scheduler** - Locality-aware task scheduling
- **Observability** - Metrics, tracing, and audit logging
- **Collectives** - Distributed collective operations

## Installation

```bash
nimble install ml_runtime
```

## Modules

| Module | Description | Tests |
|--------|-------------|-------|
| tensor_store | CAS storage and directory service | 39 |
| scheduler | ML task scheduling with locality | 41 |
| observability | Metrics, tracing, audit logs | 36 |
| collectives | AllReduce, AllGather, Broadcast | 36 |

**Total: 152 tests passing**

## Usage

### Tensor Store

```nim
import ml_runtime

# Create tensor store
let store = newTensorStore(maxSize = 1024 * 1024 * 1024)  # 1GB

# Store tensor
let tensorRef = store.store(tensorData)

# Retrieve tensor
let data = store.get(tensorRef)

# Register location
store.directory.register(tensorRef.hash, workerId, isPrimary = true)
```

### Scheduler

```nim
# Create scheduler
let scheduler = newScheduler(policy = spLocalityAware)

# Register workers
scheduler.registerWorker(WorkerConfig(id: "w1", deviceId: 0))

# Submit task
let task = MLTask(
  requirements: TaskRequirements(
    memoryBytes: 1024 * 1024,
    gpuPreferred: true
  ),
  inputTensors: @[hash1, hash2]
)
scheduler.submit(task)

# Workers claim tasks
let claimed = scheduler.claim("w1")
```

### Observability

```nim
# Create observer
let obs = newObserver()

# Record metrics
obs.counter("requests_total").inc()
obs.gauge("memory_used").set(1024.0)
obs.histogram("latency_ms").observe(42.5)

# Create spans
let span = obs.startSpan("inference")
defer: span.finish()

# Export Prometheus format
echo obs.exportPrometheus()
```

### Collectives

```nim
# Create collective operation
let op = newAllReduceOp(
  participants = @["w1", "w2", "w3", "w4"],
  syncMode = smStrict,
  strategy = asRing
)

# Contribute data
op.contribute("w1", data, weight = 1.0)

# Check completion
if op.isComplete():
  let result = op.getResult()
```

## License

Apache-2.0
