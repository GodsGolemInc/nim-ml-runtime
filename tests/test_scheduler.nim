## Tests for scheduler module

import unittest
import std/[options, times, tables]
import nimml_core
import ../src/nimml_runtime/tensor_store
import ../src/nimml_runtime/scheduler

# Helper to create TensorData with unique content
var tensorCounter {.global.} = 0

proc newUniqueTensorData(shape: Shape, dtype: DType): TensorData =
  inc tensorCounter
  result = newTensorData(shape, dtype)
  let counter = tensorCounter
  if result.data.len >= 4:
    result.data[0] = byte(counter and 0xFF)
    result.data[1] = byte((counter shr 8) and 0xFF)
    result.data[2] = byte((counter shr 16) and 0xFF)
    result.data[3] = byte((counter shr 24) and 0xFF)

proc newUniqueTensorRef(shape: Shape, dtype: DType): TensorRef =
  let data = newUniqueTensorData(shape, dtype)
  newTensorRef(data)

suite "MLScheduler Creation":
  test "create default scheduler":
    let scheduler = newMLScheduler()
    check scheduler.schedulingPolicy == spLocalityAware
    check scheduler.getPendingCount() == 0
    check scheduler.getRunningCount() == 0

  test "create with custom policy":
    let scheduler = newMLScheduler(policy = spPriority)
    check scheduler.schedulingPolicy == spPriority

  test "create with tensor store":
    let store = newTensorStore()
    let scheduler = newMLScheduler(tensorStore = store)
    check scheduler.tensorStore == store

suite "Worker Management":
  test "register worker":
    let scheduler = newMLScheduler()
    let worker = newWorkerState("worker-1", "gpu:0", 10)

    scheduler.registerWorker(worker)
    check scheduler.getOnlineWorkers().len == 1

  test "unregister worker":
    let scheduler = newMLScheduler()
    let worker = newWorkerState("worker-1")

    scheduler.registerWorker(worker)
    check scheduler.getOnlineWorkers().len == 1

    scheduler.unregisterWorker("worker-1")
    check scheduler.getOnlineWorkers().len == 0

  test "update worker heartbeat":
    let scheduler = newMLScheduler()
    let worker = newWorkerState("worker-1")
    scheduler.registerWorker(worker)

    scheduler.markWorkerOffline("worker-1")
    check scheduler.getOnlineWorkers().len == 0

    scheduler.updateWorkerHeartbeat("worker-1")
    check scheduler.getOnlineWorkers().len == 1

  test "get available workers":
    let scheduler = newMLScheduler()

    let worker1 = newWorkerState("worker-1", maxLoad = 2)
    let worker2 = newWorkerState("worker-2", maxLoad = 1)

    scheduler.registerWorker(worker1)
    scheduler.registerWorker(worker2)

    check scheduler.getAvailableWorkers().len == 2

  test "add local tensor to worker":
    let scheduler = newMLScheduler()
    let worker = newWorkerState("worker-1")
    scheduler.registerWorker(worker)

    let tensorRef = newUniqueTensorRef(newShape(10), dtFloat32)
    scheduler.addLocalTensor("worker-1", tensorRef.hash)

    check tensorRef.hash in scheduler.workers["worker-1"].localTensors

  test "remove local tensor from worker":
    let scheduler = newMLScheduler()
    let worker = newWorkerState("worker-1")
    scheduler.registerWorker(worker)

    let tensorRef = newUniqueTensorRef(newShape(10), dtFloat32)
    scheduler.addLocalTensor("worker-1", tensorRef.hash)
    scheduler.removeLocalTensor("worker-1", tensorRef.hash)

    check tensorRef.hash notin scheduler.workers["worker-1"].localTensors

suite "Task Creation":
  test "create ML task":
    let task = newMLTask("task-1", opAdd)
    check task.taskId == "task-1"
    check task.op == opAdd
    check task.status == tsPending
    check task.priority == 0

  test "create task with requirements":
    let reqs = newTaskRequirements(
      minMemoryBytes = 1024'u64,
      preferGpu = true,
      estimatedDurationMs = 5000.0
    )
    let task = newMLTask("task-1", opMatMul, requirements = reqs)

    check task.requirements.minMemoryBytes == 1024'u64
    check task.requirements.preferGpu
    check task.requirements.estimatedDurationMs == 5000.0

  test "create task with tensors":
    let modelRef = newUniqueTensorRef(newShape(100, 100), dtFloat32)
    let dataRef = newUniqueTensorRef(newShape(100, 10), dtFloat32)

    let task = newMLTask("task-1", opMatMul, modelRef, dataRef)
    check task.modelRef == modelRef
    check task.dataRef == dataRef

  test "create shard spec":
    let shard = newShardSpec(totalShards = 4, shardIndex = 1, shardSize = 1000)
    check shard.totalShards == 4
    check shard.shardIndex == 1
    check shard.shardSize == 1000

suite "Task Submission":
  test "submit task without workers":
    let scheduler = newMLScheduler()
    let task = newMLTask("task-1", opAdd)

    let result = scheduler.submit(task)
    check result.taskId == "task-1"
    check result.assignedWorker == ""
    check result.queuePosition == 1

  test "submit task with available worker":
    let scheduler = newMLScheduler()
    let worker = newWorkerState("worker-1")
    scheduler.registerWorker(worker)

    let task = newMLTask("task-1", opAdd)
    let result = scheduler.submit(task)

    check result.taskId == "task-1"
    check result.assignedWorker == "worker-1"
    check result.queuePosition == 0

  test "submit multiple tasks":
    let scheduler = newMLScheduler()
    let worker = newWorkerState("worker-1", maxLoad = 2)
    scheduler.registerWorker(worker)

    let results = scheduler.submitBatch(@[
      newMLTask("task-1", opAdd),
      newMLTask("task-2", opMul),
      newMLTask("task-3", opSub)
    ])

    check results.len == 3
    # First two should be assigned (maxLoad = 2)
    check results[0].assignedWorker == "worker-1"
    check results[1].assignedWorker == "worker-1"
    # Third goes to pending
    check results[2].assignedWorker == ""

  test "submit with priority ordering":
    let scheduler = newMLScheduler(policy = spPriority)

    let task1 = newMLTask("task-low", opAdd, priority = 1)
    let task2 = newMLTask("task-high", opAdd, priority = 10)

    discard scheduler.submit(task1)
    discard scheduler.submit(task2)

    # High priority should be first in queue
    check scheduler.pendingTasks[0].taskId == "task-high"
    check scheduler.pendingTasks[1].taskId == "task-low"

suite "Task Cancellation":
  test "cancel pending task":
    let scheduler = newMLScheduler()
    let task = newMLTask("task-1", opAdd)
    discard scheduler.submit(task)

    let cancelled = scheduler.cancel("task-1")
    check cancelled
    check scheduler.getPendingCount() == 0
    check scheduler.getCompletedCount() == 1

  test "cancel running task":
    let scheduler = newMLScheduler()
    let worker = newWorkerState("worker-1")
    scheduler.registerWorker(worker)

    let task = newMLTask("task-1", opAdd)
    discard scheduler.submit(task)

    let cancelled = scheduler.cancel("task-1")
    check cancelled
    check scheduler.getRunningCount() == 0
    check scheduler.getCompletedCount() == 1

  test "cancel non-existent task":
    let scheduler = newMLScheduler()
    let cancelled = scheduler.cancel("non-existent")
    check not cancelled

suite "Task Claiming":
  test "claim task as worker":
    let scheduler = newMLScheduler()
    let worker = newWorkerState("worker-1", maxLoad = 5)
    scheduler.registerWorker(worker)

    let task = newMLTask("task-1", opAdd)
    discard scheduler.submit(task)

    # Task should already be assigned, so pending is empty
    let claimed = scheduler.claimTask("worker-1")
    check claimed.isNone  # Already assigned when submitted

  test "claim from pending queue":
    let scheduler = newMLScheduler()

    # Add task when no workers available
    let task = newMLTask("task-1", opAdd)
    discard scheduler.submit(task)

    # Now add worker and claim
    let worker = newWorkerState("worker-1")
    scheduler.registerWorker(worker)

    let claimed = scheduler.claimTask("worker-1")
    check claimed.isSome
    check claimed.get.taskId == "task-1"

  test "claim respects worker capacity":
    let scheduler = newMLScheduler()
    let worker = newWorkerState("worker-1", maxLoad = 1)
    scheduler.registerWorker(worker)

    # Fill capacity
    let task1 = newMLTask("task-1", opAdd)
    discard scheduler.submit(task1)

    # Add another task to pending
    let task2 = newMLTask("task-2", opMul)
    discard scheduler.submit(task2)

    # Worker at capacity, can't claim more
    let claimed = scheduler.claimTask("worker-1")
    check claimed.isNone

suite "Task Completion":
  test "complete task successfully":
    let scheduler = newMLScheduler()
    let worker = newWorkerState("worker-1")
    scheduler.registerWorker(worker)

    let task = newMLTask("task-1", opAdd)
    discard scheduler.submit(task)

    let outputRef = newUniqueTensorRef(newShape(10), dtFloat32)
    scheduler.completeTask("task-1", true, outputRef)

    check scheduler.getRunningCount() == 0
    check scheduler.getCompletedCount() == 1

    let status = scheduler.getTaskStatus("task-1")
    check status.isSome
    check status.get == tsCompleted

  test "complete task with failure":
    let scheduler = newMLScheduler()
    let worker = newWorkerState("worker-1")
    scheduler.registerWorker(worker)

    let task = newMLTask("task-1", opAdd)
    discard scheduler.submit(task)

    scheduler.completeTask("task-1", false)

    let status = scheduler.getTaskStatus("task-1")
    check status.isSome
    check status.get == tsFailed

  test "fail task with error message":
    let scheduler = newMLScheduler()
    let worker = newWorkerState("worker-1")
    scheduler.registerWorker(worker)

    let task = newMLTask("task-1", opAdd)
    discard scheduler.submit(task)

    scheduler.failTask("task-1", "Out of memory")

    let taskOpt = scheduler.getTask("task-1")
    check taskOpt.isSome
    check taskOpt.get.error.isSome
    check taskOpt.get.error.get == "Out of memory"

  test "completion updates worker load":
    let scheduler = newMLScheduler()
    let worker = newWorkerState("worker-1", maxLoad = 5)
    scheduler.registerWorker(worker)

    let task = newMLTask("task-1", opAdd)
    discard scheduler.submit(task)

    check scheduler.getWorkerLoad("worker-1") == 1

    scheduler.completeTask("task-1", true)

    check scheduler.getWorkerLoad("worker-1") == 0

suite "Locality-Aware Scheduling":
  test "prefer worker with local data":
    let scheduler = newMLScheduler(policy = spLocalityAware)

    let worker1 = newWorkerState("worker-1")
    let worker2 = newWorkerState("worker-2")
    scheduler.registerWorker(worker1)
    scheduler.registerWorker(worker2)

    # Add tensor to worker-2
    let dataRef = newUniqueTensorRef(newShape(100), dtFloat32)
    scheduler.addLocalTensor("worker-2", dataRef.hash)

    # Submit task needing that data
    let task = newMLTask("task-1", opAdd, dataRef = dataRef)
    let result = scheduler.submit(task)

    # Should prefer worker-2 due to locality
    check result.assignedWorker == "worker-2"

  test "compute locality score":
    let scheduler = newMLScheduler()
    let worker = newWorkerState("worker-1")
    scheduler.registerWorker(worker)

    let modelRef = newUniqueTensorRef(newShape(100), dtFloat32)
    let dataRef = newUniqueTensorRef(newShape(100), dtFloat32)

    # Add model to worker
    scheduler.addLocalTensor("worker-1", modelRef.hash)

    let task = newMLTask("task-1", opMatMul, modelRef, dataRef)
    let score = scheduler.computeLocalityScore(task, scheduler.workers["worker-1"])

    # Should be 0.5 (1 of 2 tensors local)
    check score == 0.5

  test "compute capability score with GPU preference":
    let scheduler = newMLScheduler()

    let cpuWorker = newWorkerState("cpu-worker", "cpu")
    let gpuWorker = newWorkerState("gpu-worker", "gpu:0")
    scheduler.registerWorker(cpuWorker)
    scheduler.registerWorker(gpuWorker)

    let reqs = newTaskRequirements(preferGpu = true)
    let task = newMLTask("task-1", opMatMul, requirements = reqs)

    let cpuScore = scheduler.computeCapabilityScore(task, scheduler.workers["cpu-worker"])
    let gpuScore = scheduler.computeCapabilityScore(task, scheduler.workers["gpu-worker"])

    check gpuScore > cpuScore

suite "Load Balancing":
  test "distribute tasks across workers":
    let scheduler = newMLScheduler(policy = spLoadBalancing)

    let worker1 = newWorkerState("worker-1", maxLoad = 5)
    let worker2 = newWorkerState("worker-2", maxLoad = 5)
    scheduler.registerWorker(worker1)
    scheduler.registerWorker(worker2)

    # Submit 4 tasks
    for i in 1..4:
      discard scheduler.submit(newMLTask("task-" & $i, opAdd))

    # Both workers should have 2 tasks each
    check scheduler.getWorkerLoad("worker-1") == 2
    check scheduler.getWorkerLoad("worker-2") == 2

  test "get total load":
    let scheduler = newMLScheduler()

    let worker1 = newWorkerState("worker-1", maxLoad = 5)
    let worker2 = newWorkerState("worker-2", maxLoad = 5)
    scheduler.registerWorker(worker1)
    scheduler.registerWorker(worker2)

    for i in 1..3:
      discard scheduler.submit(newMLTask("task-" & $i, opAdd))

    check scheduler.getTotalLoad() == 3

suite "Monitoring":
  test "get task status":
    let scheduler = newMLScheduler()
    let worker = newWorkerState("worker-1")
    scheduler.registerWorker(worker)

    let task = newMLTask("task-1", opAdd)
    discard scheduler.submit(task)

    let status = scheduler.getTaskStatus("task-1")
    check status.isSome
    check status.get == tsScheduled

  test "get task details":
    let scheduler = newMLScheduler()
    let task = newMLTask("task-1", opAdd, priority = 5)
    discard scheduler.submit(task)

    let taskOpt = scheduler.getTask("task-1")
    check taskOpt.isSome
    check taskOpt.get.priority == 5

  test "get scheduler stats":
    let scheduler = newMLScheduler()
    let worker = newWorkerState("worker-1", maxLoad = 2)
    scheduler.registerWorker(worker)

    discard scheduler.submit(newMLTask("task-1", opAdd))
    discard scheduler.submit(newMLTask("task-2", opMul))
    discard scheduler.submit(newMLTask("task-3", opSub))

    let (pending, running, completed, workers) = scheduler.getStats()
    check pending == 1
    check running == 2
    check completed == 0
    check workers == 1

suite "Policy Management":
  test "change scheduling policy":
    let scheduler = newMLScheduler(policy = spFIFO)
    check scheduler.schedulingPolicy == spFIFO

    scheduler.setPolicy(spPriority)
    check scheduler.schedulingPolicy == spPriority

suite "Cleanup":
  test "cleanup completed tasks":
    let scheduler = newMLScheduler()
    let worker = newWorkerState("worker-1")
    scheduler.registerWorker(worker)

    # Submit and complete task
    let task = newMLTask("task-1", opAdd)
    discard scheduler.submit(task)
    scheduler.completeTask("task-1", true)

    check scheduler.getCompletedCount() == 1

    # Cleanup with future cutoff (keeps tasks)
    let cleaned = scheduler.cleanupCompletedTasks(initDuration(hours = 24))
    check cleaned == 0  # Task is too recent

suite "Worker State":
  test "create worker state":
    let worker = newWorkerState("worker-1", "gpu:0", 10)
    check worker.workerId == "worker-1"
    check worker.deviceId == "gpu:0"
    check worker.maxLoad == 10
    check worker.isOnline

  test "default worker state":
    let worker = newWorkerState("worker-1")
    check worker.deviceId == "cpu"
    check worker.maxLoad == 10
