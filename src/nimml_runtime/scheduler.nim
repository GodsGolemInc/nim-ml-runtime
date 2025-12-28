## ML Task Scheduler Module
##
## Provides ML task scheduling with locality-aware placement.
## Considers worker capabilities and data locality.

import std/[tables, options, times, hashes, algorithm, sequtils, strutils]
import nimml_core
import ./tensor_store

type
  SchedulerError* = object of CatchableError
    ## Base error for scheduler operations

  NoAvailableWorkerError* = object of SchedulerError
    ## No worker available for task

  TaskNotFoundError* = object of SchedulerError
    ## Task not found

  SchedulingPolicy* = enum
    ## Policy for scheduling tasks
    spFIFO            ## First In First Out
    spPriority        ## Priority-based
    spShortestFirst   ## Shortest job first
    spLocalityAware   ## Maximize data locality
    spLoadBalancing   ## Balance load across workers

  TaskStatus* = enum
    ## Status of a task
    tsPending         ## Waiting to be scheduled
    tsScheduled       ## Assigned to worker
    tsRunning         ## Currently executing
    tsCompleted       ## Finished successfully
    tsFailed          ## Failed with error
    tsCancelled       ## Cancelled by user

  TaskRequirements* = object
    ## Hardware/software requirements for a task
    minMemoryBytes*: uint64
    minComputeUnits*: int
    preferGpu*: bool
    preferredDevice*: string
    estimatedDurationMs*: float

  ShardSpec* = object
    ## Specification for data sharding
    totalShards*: int
    shardIndex*: int
    shardSize*: int

  MLTask* = object
    ## A machine learning task
    taskId*: string
    op*: OpKind
    modelRef*: TensorRef
    dataRef*: TensorRef
    shardSpec*: Option[ShardSpec]
    requirements*: TaskRequirements
    outputRef*: Option[TensorRef]
    priority*: int
    createdAt*: Time
    status*: TaskStatus
    assignedWorker*: string
    error*: Option[string]

  WorkerState* = object
    ## State of a worker
    workerId*: string
    deviceId*: string
    isOnline*: bool
    currentLoad*: int
    maxLoad*: int
    capabilities*: seq[string]
    localTensors*: seq[Hash256]
    lastHeartbeat*: Time

  ScheduleResult* = object
    ## Result of scheduling a task
    taskId*: string
    assignedWorker*: string
    estimatedDurationMs*: float
    queuePosition*: int

  MLScheduler* = ref object
    ## ML task scheduler
    pendingTasks*: seq[MLTask]
    runningTasks*: Table[string, MLTask]
    completedTasks*: Table[string, MLTask]
    workers*: Table[string, WorkerState]
    tensorStore*: TensorStore
    schedulingPolicy*: SchedulingPolicy
    maxPendingTasks*: int
    taskTimeout*: Duration

# Constructors

proc newTaskRequirements*(minMemoryBytes: uint64 = 0,
                          minComputeUnits: int = 1,
                          preferGpu: bool = false,
                          preferredDevice: string = "",
                          estimatedDurationMs: float = 1000.0): TaskRequirements =
  ## Create task requirements
  TaskRequirements(
    minMemoryBytes: minMemoryBytes,
    minComputeUnits: minComputeUnits,
    preferGpu: preferGpu,
    preferredDevice: preferredDevice,
    estimatedDurationMs: estimatedDurationMs
  )

proc newShardSpec*(totalShards: int, shardIndex: int, shardSize: int): ShardSpec =
  ## Create shard specification
  ShardSpec(
    totalShards: totalShards,
    shardIndex: shardIndex,
    shardSize: shardSize
  )

proc newMLTask*(taskId: string, op: OpKind,
                modelRef: TensorRef = nil,
                dataRef: TensorRef = nil,
                priority: int = 0,
                requirements: TaskRequirements = newTaskRequirements()): MLTask =
  ## Create a new ML task
  MLTask(
    taskId: taskId,
    op: op,
    modelRef: modelRef,
    dataRef: dataRef,
    shardSpec: none(ShardSpec),
    requirements: requirements,
    outputRef: none(TensorRef),
    priority: priority,
    createdAt: getTime(),
    status: tsPending,
    assignedWorker: "",
    error: none(string)
  )

proc newWorkerState*(workerId: string, deviceId: string = "cpu",
                     maxLoad: int = 10): WorkerState =
  ## Create worker state
  WorkerState(
    workerId: workerId,
    deviceId: deviceId,
    isOnline: true,
    currentLoad: 0,
    maxLoad: maxLoad,
    capabilities: @[],
    localTensors: @[],
    lastHeartbeat: getTime()
  )

proc newScheduleResult*(taskId: string, assignedWorker: string,
                        estimatedDurationMs: float = 0.0,
                        queuePosition: int = 0): ScheduleResult =
  ## Create schedule result
  ScheduleResult(
    taskId: taskId,
    assignedWorker: assignedWorker,
    estimatedDurationMs: estimatedDurationMs,
    queuePosition: queuePosition
  )

proc newMLScheduler*(tensorStore: TensorStore = nil,
                     policy: SchedulingPolicy = spLocalityAware,
                     maxPendingTasks: int = 1000,
                     taskTimeout: Duration = initDuration(minutes = 30)): MLScheduler =
  ## Create new ML scheduler
  MLScheduler(
    pendingTasks: @[],
    runningTasks: initTable[string, MLTask](),
    completedTasks: initTable[string, MLTask](),
    workers: initTable[string, WorkerState](),
    tensorStore: tensorStore,
    schedulingPolicy: policy,
    maxPendingTasks: maxPendingTasks,
    taskTimeout: taskTimeout
  )

# Worker management

proc registerWorker*(s: MLScheduler, worker: WorkerState) =
  ## Register a worker with the scheduler
  s.workers[worker.workerId] = worker

proc unregisterWorker*(s: MLScheduler, workerId: string) =
  ## Unregister a worker
  if workerId in s.workers:
    s.workers.del(workerId)

proc updateWorkerHeartbeat*(s: MLScheduler, workerId: string) =
  ## Update worker heartbeat time
  if workerId in s.workers:
    s.workers[workerId].lastHeartbeat = getTime()
    s.workers[workerId].isOnline = true

proc markWorkerOffline*(s: MLScheduler, workerId: string) =
  ## Mark a worker as offline
  if workerId in s.workers:
    s.workers[workerId].isOnline = false

proc getOnlineWorkers*(s: MLScheduler): seq[WorkerState] =
  ## Get all online workers
  for worker in s.workers.values:
    if worker.isOnline:
      result.add(worker)

proc getAvailableWorkers*(s: MLScheduler): seq[WorkerState] =
  ## Get workers with available capacity
  for worker in s.workers.values:
    if worker.isOnline and worker.currentLoad < worker.maxLoad:
      result.add(worker)

proc addLocalTensor*(s: MLScheduler, workerId: string, tensorHash: Hash256) =
  ## Record that a worker has a tensor locally
  if workerId in s.workers:
    if tensorHash notin s.workers[workerId].localTensors:
      s.workers[workerId].localTensors.add(tensorHash)

proc removeLocalTensor*(s: MLScheduler, workerId: string, tensorHash: Hash256) =
  ## Record that a worker no longer has a tensor locally
  if workerId in s.workers:
    s.workers[workerId].localTensors = s.workers[workerId].localTensors.filterIt(it != tensorHash)

# Locality scoring

proc computeLocalityScore*(s: MLScheduler, task: MLTask, worker: WorkerState): float =
  ## Compute locality score (0.0 - 1.0) for assigning task to worker
  ## Higher score = better locality
  var score = 0.0
  var factors = 0

  # Check if model is local
  if not task.modelRef.isNil:
    factors.inc
    if task.modelRef.hash in worker.localTensors:
      score += 1.0

  # Check if data is local
  if not task.dataRef.isNil:
    factors.inc
    if task.dataRef.hash in worker.localTensors:
      score += 1.0

  if factors == 0:
    return 0.5  # Neutral if no tensors to check

  score / float(factors)

proc computeLoadScore*(s: MLScheduler, worker: WorkerState): float =
  ## Compute load score (0.0 - 1.0), lower is better (more available)
  if worker.maxLoad == 0:
    return 1.0
  float(worker.currentLoad) / float(worker.maxLoad)

proc computeCapabilityScore*(s: MLScheduler, task: MLTask, worker: WorkerState): float =
  ## Compute capability match score (0.0 - 1.0)
  # Check if preferred device matches
  if task.requirements.preferredDevice.len > 0:
    if worker.deviceId == task.requirements.preferredDevice:
      return 1.0
    else:
      return 0.5

  # Check GPU preference
  if task.requirements.preferGpu:
    if "gpu" in worker.deviceId.toLowerAscii:
      return 1.0
    else:
      return 0.3

  1.0  # No specific requirement

# Task finding

proc findBestWorker*(s: MLScheduler, task: MLTask): Option[string] =
  ## Find best worker for task based on scheduling policy
  let available = s.getAvailableWorkers()
  if available.len == 0:
    return none(string)

  case s.schedulingPolicy
  of spFIFO, spPriority, spShortestFirst:
    # Just pick first available
    return some(available[0].workerId)

  of spLocalityAware:
    # Score by locality and capability
    var bestScore = -1.0
    var bestWorker = ""

    for worker in available:
      let localityScore = s.computeLocalityScore(task, worker)
      let loadScore = 1.0 - s.computeLoadScore(worker)  # Invert so lower load = higher score
      let capScore = s.computeCapabilityScore(task, worker)

      # Weighted combination
      let totalScore = 0.5 * localityScore + 0.3 * loadScore + 0.2 * capScore

      if totalScore > bestScore:
        bestScore = totalScore
        bestWorker = worker.workerId

    if bestWorker.len > 0:
      return some(bestWorker)
    none(string)

  of spLoadBalancing:
    # Pick worker with lowest load
    var minLoad = high(int)
    var bestWorker = ""

    for worker in available:
      if worker.currentLoad < minLoad:
        minLoad = worker.currentLoad
        bestWorker = worker.workerId

    if bestWorker.len > 0:
      return some(bestWorker)
    none(string)

# Task submission

proc submit*(s: MLScheduler, task: MLTask): ScheduleResult =
  ## Submit a task for scheduling
  if s.pendingTasks.len >= s.maxPendingTasks:
    raise newException(SchedulerError, "Maximum pending tasks reached")

  var taskToAdd = task
  taskToAdd.createdAt = getTime()
  taskToAdd.status = tsPending

  # Try to assign immediately
  let workerOpt = s.findBestWorker(taskToAdd)
  if workerOpt.isSome:
    let workerId = workerOpt.get
    taskToAdd.status = tsScheduled
    taskToAdd.assignedWorker = workerId

    s.runningTasks[taskToAdd.taskId] = taskToAdd
    s.workers[workerId].currentLoad.inc

    return newScheduleResult(
      taskId = taskToAdd.taskId,
      assignedWorker = workerId,
      estimatedDurationMs = taskToAdd.requirements.estimatedDurationMs,
      queuePosition = 0
    )

  # Add to pending queue
  s.pendingTasks.add(taskToAdd)

  # Sort pending tasks based on policy
  case s.schedulingPolicy
  of spPriority:
    s.pendingTasks.sort do (a, b: MLTask) -> int:
      cmp(b.priority, a.priority)  # Higher priority first
  of spShortestFirst:
    s.pendingTasks.sort do (a, b: MLTask) -> int:
      cmp(a.requirements.estimatedDurationMs, b.requirements.estimatedDurationMs)
  else:
    discard  # Keep FIFO order

  # Find queue position
  var position = 0
  for i, t in s.pendingTasks:
    if t.taskId == taskToAdd.taskId:
      position = i + 1
      break

  newScheduleResult(
    taskId = taskToAdd.taskId,
    assignedWorker = "",
    estimatedDurationMs = taskToAdd.requirements.estimatedDurationMs,
    queuePosition = position
  )

proc submitBatch*(s: MLScheduler, tasks: seq[MLTask]): seq[ScheduleResult] =
  ## Submit multiple tasks
  for task in tasks:
    result.add(s.submit(task))

proc cancel*(s: MLScheduler, taskId: string): bool =
  ## Cancel a pending task
  # Check pending tasks
  for i, task in s.pendingTasks:
    if task.taskId == taskId:
      var cancelled = s.pendingTasks[i]
      cancelled.status = tsCancelled
      s.completedTasks[taskId] = cancelled
      s.pendingTasks.delete(i)
      return true

  # Check running tasks (can't really cancel, but mark for cancellation)
  if taskId in s.runningTasks:
    var task = s.runningTasks[taskId]
    task.status = tsCancelled
    s.completedTasks[taskId] = task
    s.runningTasks.del(taskId)
    return true

  false

# Task execution (worker side)

proc claimTask*(s: MLScheduler, workerId: string): Option[MLTask] =
  ## Claim next available task for worker
  if workerId notin s.workers:
    return none(MLTask)

  let worker = s.workers[workerId]
  if not worker.isOnline or worker.currentLoad >= worker.maxLoad:
    return none(MLTask)

  # Find best task for this worker
  var bestIdx = -1
  var bestScore = -1.0

  for i, task in s.pendingTasks:
    if task.status != tsPending:
      continue

    let score = s.computeLocalityScore(task, worker)
    if score > bestScore:
      bestScore = score
      bestIdx = i

  if bestIdx >= 0:
    var task = s.pendingTasks[bestIdx]
    task.status = tsRunning
    task.assignedWorker = workerId
    s.pendingTasks.delete(bestIdx)
    s.runningTasks[task.taskId] = task
    s.workers[workerId].currentLoad.inc
    return some(task)

  none(MLTask)

proc completeTask*(s: MLScheduler, taskId: string, success: bool,
                   outputRef: TensorRef = nil) =
  ## Report task completion
  if taskId notin s.runningTasks:
    raise newException(TaskNotFoundError, "Task not found: " & taskId)

  var task = s.runningTasks[taskId]

  if success:
    task.status = tsCompleted
    if not outputRef.isNil:
      task.outputRef = some(outputRef)
  else:
    task.status = tsFailed

  # Update worker load
  if task.assignedWorker in s.workers:
    s.workers[task.assignedWorker].currentLoad.dec

  s.completedTasks[taskId] = task
  s.runningTasks.del(taskId)

proc failTask*(s: MLScheduler, taskId: string, error: string) =
  ## Report task failure
  if taskId notin s.runningTasks:
    raise newException(TaskNotFoundError, "Task not found: " & taskId)

  var task = s.runningTasks[taskId]
  task.status = tsFailed
  task.error = some(error)

  # Update worker load
  if task.assignedWorker in s.workers:
    s.workers[task.assignedWorker].currentLoad.dec

  s.completedTasks[taskId] = task
  s.runningTasks.del(taskId)

# Monitoring

proc getPendingCount*(s: MLScheduler): int =
  ## Get number of pending tasks
  s.pendingTasks.len

proc getRunningCount*(s: MLScheduler): int =
  ## Get number of running tasks
  s.runningTasks.len

proc getCompletedCount*(s: MLScheduler): int =
  ## Get number of completed tasks
  s.completedTasks.len

proc getTaskStatus*(s: MLScheduler, taskId: string): Option[TaskStatus] =
  ## Get status of a task
  # Check pending
  for task in s.pendingTasks:
    if task.taskId == taskId:
      return some(task.status)

  # Check running
  if taskId in s.runningTasks:
    return some(s.runningTasks[taskId].status)

  # Check completed
  if taskId in s.completedTasks:
    return some(s.completedTasks[taskId].status)

  none(TaskStatus)

proc getTask*(s: MLScheduler, taskId: string): Option[MLTask] =
  ## Get task by ID
  # Check pending
  for task in s.pendingTasks:
    if task.taskId == taskId:
      return some(task)

  # Check running
  if taskId in s.runningTasks:
    return some(s.runningTasks[taskId])

  # Check completed
  if taskId in s.completedTasks:
    return some(s.completedTasks[taskId])

  none(MLTask)

proc getWorkerLoad*(s: MLScheduler, workerId: string): int =
  ## Get current load of a worker
  if workerId in s.workers:
    return s.workers[workerId].currentLoad
  0

proc getTotalLoad*(s: MLScheduler): int =
  ## Get total load across all workers
  for worker in s.workers.values:
    result += worker.currentLoad

# Policy management

proc setPolicy*(s: MLScheduler, policy: SchedulingPolicy) =
  ## Set scheduling policy
  s.schedulingPolicy = policy

proc rebalance*(s: MLScheduler): int =
  ## Rebalance tasks across workers
  ## Returns number of tasks requeued
  # This would move tasks from overloaded workers to underloaded ones
  # For now, just return 0 as placeholder
  0

# Cleanup

proc cleanupCompletedTasks*(s: MLScheduler, olderThan: Duration): int =
  ## Remove completed tasks older than specified duration
  let cutoff = getTime() - olderThan
  var toRemove: seq[string] = @[]

  for taskId, task in s.completedTasks.pairs:
    if task.createdAt < cutoff:
      toRemove.add(taskId)

  for taskId in toRemove:
    s.completedTasks.del(taskId)

  toRemove.len

proc checkTimeouts*(s: MLScheduler): seq[string] =
  ## Check for timed out tasks and fail them
  let cutoff = getTime() - s.taskTimeout

  for taskId, task in s.runningTasks.pairs:
    if task.createdAt < cutoff:
      result.add(taskId)

  for taskId in result:
    s.failTask(taskId, "Task timed out")

# Statistics

proc getStats*(s: MLScheduler): tuple[pending, running, completed, workers: int] =
  ## Get scheduler statistics
  (s.pendingTasks.len, s.runningTasks.len, s.completedTasks.len, s.workers.len)
