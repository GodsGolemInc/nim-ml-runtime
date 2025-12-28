# nim-ml-runtime Specification

## Overview

ML Runtimeは分散ML環境でのテンソル管理、集約操作、スケジューリングを提供する。
nindaのcoordinationプリミティブを活用し、ML固有の意味論を実装。

---

## Module Structure

```
nim-ml-runtime/
├── src/
│   ├── nimml_runtime.nim        # エントリポイント
│   └── nimml_runtime/
│       ├── tensor_store.nim     # TensorRef CAS, directory
│       ├── collectives.nim      # AllReduce (sum/mean)
│       ├── scheduler.nim        # ML task scheduling
│       └── observability.nim    # ログ、メトリクス
└── nimml_runtime.nimble
```

---

## 1. TensorStore Module (`nimml_runtime/tensor_store.nim`)

### Purpose

TensorRefのContent-Addressed Storage（CAS）とディレクトリサービス。
分散環境でのテンソルデータ参照と転送を管理。

### Types

```nim
type
  TensorLocation* = object
    tensorRef*: TensorRef
    workerId*: string
    deviceId*: string
    cachedUntil*: Option[Time]
    isPrimary*: bool          # Primary copy or cache

  TensorStore* = ref object
    space*: TupleSpace
    localStorage*: Table[Hash256, TensorData]
    locationCache*: Table[Hash256, seq[TensorLocation]]
    maxLocalStorage*: uint64
    evictionPolicy*: EvictionPolicy

  EvictionPolicy* = enum
    epLRU           # Least Recently Used
    epLFU           # Least Frequently Used
    epFIFO          # First In First Out
    epPriority      # Priority-based (keep primary copies)

  TransferRequest* = object
    tensorRef*: TensorRef
    fromWorker*: string
    toWorker*: string
    priority*: int
    requestedAt*: Time

  TransferResult* = object
    success*: bool
    tensorData*: Option[TensorData]
    durationMs*: float
    bytesTransferred*: uint64
    error*: Option[string]
```

### Tuple Patterns

```
# テンソル位置登録
(TensorLoc, hash: string, worker_id: string, device_id: string,
 cached_until: int64, is_primary: bool)

# テンソル要求
(TensorRequest, hash: string, requester_id: string, priority: int,
 timestamp: int64)

# テンソルデータ提供
(TensorProvide, hash: string, provider_id: string, chunk_index: int,
 total_chunks: int, data: seq[byte])

# テンソル削除通知
(TensorEvict, hash: string, worker_id: string, reason: string)
```

### API

```nim
proc newTensorStore*(space: TupleSpace,
                     maxLocalStorage: uint64 = 10 * 1024 * 1024 * 1024,
                     evictionPolicy: EvictionPolicy = epLRU): TensorStore

# Local storage
proc store*(ts: TensorStore, data: TensorData): TensorRef
  ## Store tensor data locally and return its reference.

proc get*(ts: TensorStore, ref: TensorRef): Option[TensorData]
  ## Get tensor data if available locally.

proc has*(ts: TensorStore, ref: TensorRef): bool
  ## Check if tensor is available locally.

proc evict*(ts: TensorStore, ref: TensorRef): bool
  ## Evict tensor from local storage.

# Directory service
proc registerLocation*(ts: TensorStore, loc: TensorLocation): Future[void]
  ## Register tensor location in distributed directory.

proc findLocations*(ts: TensorStore, ref: TensorRef): Future[seq[TensorLocation]]
  ## Find all locations of a tensor.

proc findNearestLocation*(ts: TensorStore, ref: TensorRef,
                          preferWorker: string = ""): Future[Option[TensorLocation]]
  ## Find nearest location (by locality/bandwidth).

# Transfer
proc fetch*(ts: TensorStore, ref: TensorRef,
            fromLocation: TensorLocation): Future[TransferResult]
  ## Fetch tensor from remote location.

proc prefetch*(ts: TensorStore, refs: seq[TensorRef]): Future[void]
  ## Prefetch tensors in background.

proc ensureLocal*(ts: TensorStore, ref: TensorRef): Future[TensorData]
  ## Ensure tensor is available locally (fetch if needed).

# Garbage collection
proc collectGarbage*(ts: TensorStore, keepRefs: set[Hash256]): int
  ## Collect unused tensors. Returns number evicted.

proc usage*(ts: TensorStore): tuple[used, total: uint64]
  ## Current storage usage.
```

### Chunked Transfer

```nim
const ChunkSize* = 1024 * 1024  # 1MB chunks

proc sendChunked*(ts: TensorStore, data: TensorData,
                  toWorker: string): Future[void]
  ## Send tensor data in chunks.

proc receiveChunked*(ts: TensorStore, ref: TensorRef,
                     fromWorker: string): Future[TensorData]
  ## Receive chunked tensor data.
```

---

## 2. Collectives Module (`nimml_runtime/collectives.nim`)

### Purpose

分散集約操作（AllReduce, AllGather等）のML意味論を実装。
nindaのBarrier/Rendezvousを使用して同期。

### Types

```nim
type
  CollectiveKind* = enum
    ckAllReduceSum
    ckAllReduceMean
    ckAllGather
    ckReduceScatter
    ckBroadcast

  CollectiveSpec* = object
    id*: string
    kind*: CollectiveKind
    participants*: seq[string]     # Worker IDs
    inputRefs*: seq[TensorRef]     # One per participant
    outputRef*: TensorRef
    dtype*: DType                  # Aggregation dtype (usually fp32)
    syncMode*: SyncMode

  SyncMode* = enum
    smStrict        # All must participate (sync SGD)
    smElastic       # Allow dropout (elastic training)
    smBestEffort    # No guarantees (clustering)

  CollectiveResult* = object
    success*: bool
    outputRef*: TensorRef
    actualParticipants*: seq[string]
    durationMs*: float
    error*: Option[string]

  CollectiveManager* = ref object
    space*: TupleSpace
    tensorStore*: TensorStore
    workerId*: string
    barrierManager*: BarrierManager
    rendezvousManager*: RendezvousManager
```

### Tuple Patterns

```
# 集約リクエスト
(AllReduceRequest, agg_id: string, kind: string, participants: seq[string],
 output_ref_hash: string, dtype: string, sync_mode: string)

# 部分データ提供
(AllReducePart, agg_id: string, worker_id: string, input_ref_hash: string,
 weight: float, timestamp: int64)

# 集約結果
(AllReduceResult, agg_id: string, output_ref_hash: string,
 actual_participants: seq[string], status: string)
```

### API

```nim
proc newCollectiveManager*(space: TupleSpace,
                           tensorStore: TensorStore,
                           workerId: string): CollectiveManager

# AllReduce
proc allReduceSum*(cm: CollectiveManager, spec: CollectiveSpec,
                   localInput: TensorData): Future[CollectiveResult]
  ## Sum all inputs.

proc allReduceMean*(cm: CollectiveManager, spec: CollectiveSpec,
                    localInput: TensorData): Future[CollectiveResult]
  ## Mean of all inputs.

# AllGather
proc allGather*(cm: CollectiveManager, spec: CollectiveSpec,
                localInput: TensorData): Future[CollectiveResult]
  ## Gather all inputs to all participants.

# ReduceScatter
proc reduceScatter*(cm: CollectiveManager, spec: CollectiveSpec,
                    localInput: TensorData): Future[CollectiveResult]
  ## Reduce and scatter result.

# Broadcast
proc broadcast*(cm: CollectiveManager, spec: CollectiveSpec,
                root: string, data: TensorData): Future[CollectiveResult]
  ## Broadcast from root to all.

# Helper
proc participate*(cm: CollectiveManager, aggId: string,
                  inputRef: TensorRef, weight: float = 1.0): Future[void]
  ## Submit participation in collective.

proc waitForResult*(cm: CollectiveManager, aggId: string,
                    timeout: Duration): Future[CollectiveResult]
  ## Wait for collective result.
```

### AllReduce Implementation Strategies

```nim
type
  AllReduceStrategy* = enum
    arsParameterServer  # Central aggregator
    arsRing             # Ring-based (bandwidth optimal)
    arsTree             # Tree-based (latency optimal)
    arsHierarchical     # Two-level (intra-node + inter-node)

proc selectStrategy*(cm: CollectiveManager,
                     spec: CollectiveSpec): AllReduceStrategy
  ## Auto-select best strategy based on topology.

# Parameter Server implementation (initial)
proc allReducePS*(cm: CollectiveManager, spec: CollectiveSpec,
                  localInput: TensorData): Future[CollectiveResult]

# Ring AllReduce (future optimization)
proc allReduceRing*(cm: CollectiveManager, spec: CollectiveSpec,
                    localInput: TensorData): Future[CollectiveResult]
```

---

## 3. Scheduler Module (`nimml_runtime/scheduler.nim`)

### Purpose

MLタスクのスケジューリング。ワーカー能力とデータ局所性を考慮。

### Types

```nim
type
  MLTask* = object
    taskId*: string
    op*: OpKind
    modelRef*: TensorRef
    dataRef*: TensorRef
    shardSpec*: ShardSpec
    requirements*: TaskRequirements
    outputRef*: TensorRef
    priority*: int
    createdAt*: Time

  ScheduleResult* = object
    taskId*: string
    assignedWorker*: string
    estimatedDurationMs*: float
    queuePosition*: int

  MLScheduler* = ref object
    space*: TupleSpace
    leaseManager*: LeaseManager
    capRegistry*: CapabilityRegistry
    tensorStore*: TensorStore
    pendingTasks*: seq[MLTask]
    runningTasks*: Table[string, MLTask]
    schedulingPolicy*: SchedulingPolicy

  SchedulingPolicy* = enum
    spFIFO            # First In First Out
    spPriority        # Priority-based
    spShortestFirst   # Shortest job first
    spLocalityAware   # Maximize data locality
    spLoadBalancing   # Balance load across workers
```

### API

```nim
proc newMLScheduler*(space: TupleSpace,
                     leaseManager: LeaseManager,
                     capRegistry: CapabilityRegistry,
                     tensorStore: TensorStore,
                     policy: SchedulingPolicy = spLocalityAware): MLScheduler

# Task submission
proc submit*(s: MLScheduler, task: MLTask): Future[ScheduleResult]
  ## Submit a task for scheduling.

proc submitBatch*(s: MLScheduler, tasks: seq[MLTask]): Future[seq[ScheduleResult]]
  ## Submit multiple tasks.

proc cancel*(s: MLScheduler, taskId: string): Future[bool]
  ## Cancel a pending task.

# Task execution (worker side)
proc claimTask*(s: MLScheduler, workerId: string): Future[Option[MLTask]]
  ## Claim next available task for worker.

proc completeTask*(s: MLScheduler, taskId: string, success: bool,
                   outputRef: TensorRef): Future[void]
  ## Report task completion.

proc failTask*(s: MLScheduler, taskId: string, error: string): Future[void]
  ## Report task failure.

# Monitoring
proc getPendingCount*(s: MLScheduler): int
proc getRunningCount*(s: MLScheduler): int
proc getTaskStatus*(s: MLScheduler, taskId: string): Option[TaskStatus]
proc getWorkerLoad*(s: MLScheduler, workerId: string): int

# Policy
proc setPolicy*(s: MLScheduler, policy: SchedulingPolicy): void
proc rebalance*(s: MLScheduler): Future[int]
  ## Rebalance tasks across workers. Returns number moved.
```

### Locality-Aware Scheduling

```nim
proc computeLocalityScore*(s: MLScheduler, task: MLTask,
                           worker: WorkerState): float
  ## Score how well task data is local to worker (0.0 - 1.0).

proc findBestWorker*(s: MLScheduler, task: MLTask): Option[string]
  ## Find worker with best locality + capability match.
```

---

## 4. Observability Module (`nimml_runtime/observability.nim`)

### Purpose

ログ、メトリクス、トレーシングを提供。監査ログ対応。

### Types

```nim
type
  MetricKind* = enum
    mkCounter       # Monotonically increasing
    mkGauge         # Point-in-time value
    mkHistogram     # Distribution
    mkSummary       # Quantiles

  Metric* = object
    name*: string
    kind*: MetricKind
    labels*: Table[string, string]
    value*: float
    timestamp*: Time

  TraceSpan* = object
    traceId*: string
    spanId*: string
    parentSpanId*: Option[string]
    operationName*: string
    startTime*: Time
    endTime*: Option[Time]
    tags*: Table[string, string]
    logs*: seq[SpanLog]

  SpanLog* = object
    timestamp*: Time
    fields*: Table[string, string]

  AuditEntry* = object
    entryId*: string
    timestamp*: Time
    actor*: string            # Worker or user ID
    action*: string           # e.g., "task_complete", "collective_start"
    resource*: string         # e.g., "task:123", "tensor:abc"
    inputDigest*: string
    outputDigest*: string
    metadata*: Table[string, string]

  Observability* = ref object
    space*: TupleSpace
    metricsBuffer*: seq[Metric]
    activeSpans*: Table[string, TraceSpan]
    auditLog*: seq[AuditEntry]
    flushInterval*: Duration
```

### API

```nim
proc newObservability*(space: TupleSpace,
                       flushInterval: Duration = initDuration(seconds = 10)): Observability

# Metrics
proc counter*(o: Observability, name: string, value: float = 1.0,
              labels: Table[string, string] = initTable()): void
proc gauge*(o: Observability, name: string, value: float,
            labels: Table[string, string] = initTable()): void
proc histogram*(o: Observability, name: string, value: float,
                labels: Table[string, string] = initTable()): void

proc getMetric*(o: Observability, name: string): Option[Metric]
proc getAllMetrics*(o: Observability): seq[Metric]

# Tracing
proc startSpan*(o: Observability, operationName: string,
                parentSpanId: Option[string] = none(string)): TraceSpan
proc endSpan*(o: Observability, span: var TraceSpan): void
proc logToSpan*(o: Observability, span: var TraceSpan,
                fields: Table[string, string]): void

template withSpan*(o: Observability, name: string, body: untyped): untyped
  ## Convenience template for span lifetime.

# Audit
proc audit*(o: Observability, actor, action, resource: string,
            inputDigest, outputDigest: string,
            metadata: Table[string, string] = initTable()): void

proc getAuditLog*(o: Observability, since: Time,
                  actor: Option[string] = none(string),
                  action: Option[string] = none(string)): seq[AuditEntry]

# Export
proc flush*(o: Observability): Future[void]
  ## Flush metrics/traces to storage.

proc exportPrometheus*(o: Observability): string
  ## Export metrics in Prometheus format.

proc exportJaeger*(o: Observability): JsonNode
  ## Export traces in Jaeger format.
```

### Predefined Metrics

```nim
const
  MetricTasksSubmitted* = "ml_tasks_submitted_total"
  MetricTasksCompleted* = "ml_tasks_completed_total"
  MetricTasksFailed* = "ml_tasks_failed_total"
  MetricTaskDuration* = "ml_task_duration_seconds"

  MetricCollectivesStarted* = "ml_collectives_started_total"
  MetricCollectivesCompleted* = "ml_collectives_completed_total"
  MetricCollectiveDuration* = "ml_collective_duration_seconds"
  MetricCollectiveBytes* = "ml_collective_bytes_total"

  MetricTensorStoreUsage* = "ml_tensor_store_bytes"
  MetricTensorTransfers* = "ml_tensor_transfers_total"
  MetricTensorTransferBytes* = "ml_tensor_transfer_bytes_total"

  MetricWorkerLoad* = "ml_worker_load_tasks"
  MetricWorkerMemory* = "ml_worker_memory_bytes"
```

---

## Dependencies

```nim
# nimml_runtime.nimble
requires "nim >= 2.0.0"
requires "ninda >= 0.1.0"
requires "nimml_core >= 0.1.0"
```

---

## Error Handling

```nim
type
  RuntimeError* = object of CatchableError

  TensorStoreError* = object of RuntimeError
  TensorNotFoundError* = object of TensorStoreError
  TransferFailedError* = object of TensorStoreError
  StorageFullError* = object of TensorStoreError

  CollectiveError* = object of RuntimeError
  CollectiveTimeoutError* = object of CollectiveError
  ParticipantDroppedError* = object of CollectiveError
  AggregationError* = object of CollectiveError

  SchedulerError* = object of RuntimeError
  NoAvailableWorkerError* = object of SchedulerError
  TaskNotFoundError* = object of SchedulerError
```

---

## Usage Example

```nim
import ninda
import nimml_runtime
import nimml_core

# Initialize
let space = newTupleSpace("ml-cluster")
let tensorStore = newTensorStore(space)
let collectiveMgr = newCollectiveManager(space, tensorStore, "worker-1")
let scheduler = newMLScheduler(space, leaseManager, capRegistry, tensorStore)
let obs = newObservability(space)

# Store gradient tensor
let gradData = TensorData(...)
let gradRef = tensorStore.store(gradData)

# Participate in AllReduce
let spec = CollectiveSpec(
  id: "grad-sync-step-100",
  kind: ckAllReduceMean,
  participants: @["worker-1", "worker-2", "worker-3"],
  dtype: dtFloat32,
  syncMode: smStrict
)

obs.withSpan("allreduce"):
  let result = await collectiveMgr.allReduceMean(spec, gradData)
  if result.success:
    obs.counter(MetricCollectivesCompleted, labels = {"kind": "allreduce_mean"}.toTable)
    let avgGrad = await tensorStore.ensureLocal(result.outputRef)
    # Apply averaged gradient...

# Submit training task
let task = MLTask(
  taskId: "train-batch-42",
  op: opMatMul,
  dataRef: batchRef,
  modelRef: weightsRef,
  priority: 1
)
let scheduleResult = await scheduler.submit(task)
obs.audit("worker-1", "task_submit", "task:" & task.taskId, "", "")
```
