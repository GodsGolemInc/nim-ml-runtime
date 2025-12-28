## Tests for collectives module

import unittest
import std/[options, times]
import nimml_core
import ../src/nimml_runtime/tensor_store
import ../src/nimml_runtime/collectives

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

suite "CollectiveManager Creation":
  test "create default manager":
    let cm = newCollectiveManager()
    check cm.workerId == "default"
    check cm.defaultStrategy == arsParameterServer
    let (active, completed) = cm.getStats()
    check active == 0
    check completed == 0

  test "create with custom settings":
    let store = newTensorStore()
    let cm = newCollectiveManager(
      tensorStore = store,
      workerId = "worker-1",
      defaultTimeout = initDuration(seconds = 120),
      defaultStrategy = arsRing
    )
    check cm.workerId == "worker-1"
    check cm.defaultStrategy == arsRing

suite "CollectiveSpec Creation":
  test "create AllReduce spec":
    let spec = newCollectiveSpec(
      ckAllReduceSum,
      @["worker-1", "worker-2", "worker-3"],
      dtFloat32,
      smStrict
    )
    check spec.kind == ckAllReduceSum
    check spec.participants.len == 3
    check spec.syncMode == smStrict
    check spec.id.len > 0

  test "create spec with custom id":
    let spec = newCollectiveSpec(
      ckAllReduceMean,
      @["w1", "w2"],
      id = "custom-collective-1"
    )
    check spec.id == "custom-collective-1"

  test "create broadcast spec":
    let spec = newCollectiveSpec(ckBroadcast, @["w1", "w2", "w3"])
    check spec.kind == ckBroadcast

suite "Participant Management":
  test "create participant":
    let tensorRef = newUniqueTensorRef(newShape(100), dtFloat32)
    let p = newParticipant("worker-1", tensorRef, 1.0)
    check p.workerId == "worker-1"
    check p.weight == 1.0
    check not p.ready

  test "participant with custom weight":
    let tensorRef = newUniqueTensorRef(newShape(100), dtFloat32)
    let p = newParticipant("worker-1", tensorRef, 0.5)
    check p.weight == 0.5

suite "Collective Initiation":
  test "initiate collective":
    let cm = newCollectiveManager(workerId = "worker-1")
    let spec = newCollectiveSpec(ckAllReduceSum, @["worker-1", "worker-2"])
    let collectiveId = cm.initiate(spec)

    check collectiveId == spec.id
    check cm.getActiveCollectives().len == 1

  test "participate in collective":
    let cm = newCollectiveManager(workerId = "worker-1")
    let spec = newCollectiveSpec(ckAllReduceSum, @["worker-1", "worker-2"])
    let collectiveId = cm.initiate(spec)

    let tensorRef = newUniqueTensorRef(newShape(100), dtFloat32)
    let joined = cm.participate(collectiveId, tensorRef)

    check joined
    check cm.getParticipantCount(collectiveId) == 1

  test "participate with weight":
    let cm = newCollectiveManager(workerId = "worker-1")
    let spec = newCollectiveSpec(ckAllReduceSum, @["worker-1"])
    let collectiveId = cm.initiate(spec)

    let tensorRef = newUniqueTensorRef(newShape(100), dtFloat32)
    let joined = cm.participate(collectiveId, tensorRef, 0.75)
    check joined

  test "cannot participate in non-existent collective":
    let cm = newCollectiveManager(workerId = "worker-1")
    let tensorRef = newUniqueTensorRef(newShape(100), dtFloat32)
    let joined = cm.participate("non-existent", tensorRef)
    check not joined

suite "Readiness Checking":
  test "strict mode requires all participants":
    let cm = newCollectiveManager(workerId = "worker-1")
    let spec = newCollectiveSpec(ckAllReduceSum, @["worker-1", "worker-2"], syncMode = smStrict)
    let collectiveId = cm.initiate(spec)

    let tensorRef = newUniqueTensorRef(newShape(100), dtFloat32)
    discard cm.participate(collectiveId, tensorRef)

    # Only one of two participants joined
    check not cm.checkReady(collectiveId)

  test "elastic mode allows partial participation":
    let cm = newCollectiveManager(workerId = "worker-1")
    let spec = newCollectiveSpec(ckAllReduceSum, @["worker-1", "worker-2"], syncMode = smElastic)
    let collectiveId = cm.initiate(spec)

    let tensorRef = newUniqueTensorRef(newShape(100), dtFloat32)
    discard cm.participate(collectiveId, tensorRef)

    # One of two is enough for elastic (50%)
    check cm.checkReady(collectiveId)

  test "best effort mode accepts any participation":
    let cm = newCollectiveManager(workerId = "worker-1")
    let spec = newCollectiveSpec(ckAllReduceSum, @["worker-1", "worker-2", "worker-3"],
                                 syncMode = smBestEffort)
    let collectiveId = cm.initiate(spec)

    let tensorRef = newUniqueTensorRef(newShape(100), dtFloat32)
    discard cm.participate(collectiveId, tensorRef)

    check cm.checkReady(collectiveId)

suite "Collective Execution":
  test "execute AllReduceSum":
    let cm = newCollectiveManager(workerId = "worker-1")
    let tensorRef = newUniqueTensorRef(newShape(100), dtFloat32)

    let result = cm.allReduceSum(@["worker-1"], tensorRef)
    check result.success
    check result.actualParticipants.len == 1
    check result.durationMs >= 0.0

  test "execute AllReduceMean":
    let cm = newCollectiveManager(workerId = "worker-1")
    let tensorRef = newUniqueTensorRef(newShape(100), dtFloat32)

    let result = cm.allReduceMean(@["worker-1"], tensorRef)
    check result.success

  test "execute AllGather":
    let cm = newCollectiveManager(workerId = "worker-1")
    let tensorRef = newUniqueTensorRef(newShape(100), dtFloat32)

    let result = cm.allGather(@["worker-1"], tensorRef)
    check result.success

  test "execute Broadcast":
    let cm = newCollectiveManager(workerId = "worker-1")
    let tensorRef = newUniqueTensorRef(newShape(100), dtFloat32)

    let result = cm.broadcast(@["worker-1"], "worker-1", tensorRef)
    check result.success

  test "execute ReduceScatter":
    let cm = newCollectiveManager(workerId = "worker-1")
    let tensorRef = newUniqueTensorRef(newShape(100), dtFloat32)

    let result = cm.reduceScatter(@["worker-1"], tensorRef)
    check result.success

  test "execute with multiple participants":
    let cm = newCollectiveManager(workerId = "worker-1")
    let spec = newCollectiveSpec(ckAllReduceSum, @["worker-1", "worker-2"],
                                 syncMode = smBestEffort)  # Use best effort for single worker test
    let collectiveId = cm.initiate(spec)

    let tensorRef = newUniqueTensorRef(newShape(100), dtFloat32)
    discard cm.participate(collectiveId, tensorRef)

    let result = cm.executeCollective(collectiveId)
    check result.success
    check result.actualParticipants.len == 1
    check result.droppedParticipants.len == 1  # worker-2 didn't join

suite "Collective State":
  test "get collective state":
    let cm = newCollectiveManager(workerId = "worker-1")
    let spec = newCollectiveSpec(ckAllReduceSum, @["worker-1"])
    let collectiveId = cm.initiate(spec)

    let state = cm.getCollectiveState(collectiveId)
    check state.isSome
    check state.get == csInitializing

  test "state transitions during execution":
    let cm = newCollectiveManager(workerId = "worker-1")
    let tensorRef = newUniqueTensorRef(newShape(100), dtFloat32)

    let result = cm.allReduceSum(@["worker-1"], tensorRef)

    # After completion, should be completed state
    # Note: The collectiveId from allReduceSum is internal
    check result.success

  test "get completed state":
    let cm = newCollectiveManager(workerId = "worker-1")
    let tensorRef = newUniqueTensorRef(newShape(100), dtFloat32)
    let spec = newCollectiveSpec(ckAllReduceSum, @["worker-1"])
    let collectiveId = cm.initiate(spec)
    discard cm.participate(collectiveId, tensorRef)
    discard cm.executeCollective(collectiveId)

    let state = cm.getCollectiveState(collectiveId)
    check state.isSome
    check state.get == csCompleted

suite "Collective Results":
  test "get result after completion":
    let cm = newCollectiveManager(workerId = "worker-1")
    let tensorRef = newUniqueTensorRef(newShape(100), dtFloat32)
    let spec = newCollectiveSpec(ckAllReduceSum, @["worker-1"])
    let collectiveId = cm.initiate(spec)
    discard cm.participate(collectiveId, tensorRef)
    discard cm.executeCollective(collectiveId)

    let result = cm.getCollectiveResult(collectiveId)
    check result.isSome
    check result.get.success

  test "result contains output ref":
    let cm = newCollectiveManager(workerId = "worker-1")
    let tensorRef = newUniqueTensorRef(newShape(100), dtFloat32)

    let result = cm.allReduceSum(@["worker-1"], tensorRef)
    check result.outputRef != nil

  test "result tracks dropped participants":
    let cm = newCollectiveManager(workerId = "worker-1")
    let spec = newCollectiveSpec(ckAllReduceSum, @["worker-1", "worker-2", "worker-3"],
                                 syncMode = smBestEffort)
    let collectiveId = cm.initiate(spec)

    let tensorRef = newUniqueTensorRef(newShape(100), dtFloat32)
    discard cm.participate(collectiveId, tensorRef)

    let result = cm.executeCollective(collectiveId)
    check result.droppedParticipants.len == 2  # worker-2 and worker-3

suite "Collective Cancellation":
  test "cancel active collective":
    let cm = newCollectiveManager(workerId = "worker-1")
    let spec = newCollectiveSpec(ckAllReduceSum, @["worker-1", "worker-2"])
    let collectiveId = cm.initiate(spec)

    let cancelled = cm.cancel(collectiveId)
    check cancelled
    check cm.getActiveCollectives().len == 0

    let result = cm.getCollectiveResult(collectiveId)
    check result.isSome
    check not result.get.success

  test "cannot cancel non-existent collective":
    let cm = newCollectiveManager(workerId = "worker-1")
    let cancelled = cm.cancel("non-existent")
    check not cancelled

suite "Strategy Selection":
  test "select parameter server for small groups":
    let cm = newCollectiveManager()
    let spec = newCollectiveSpec(ckAllReduceSum, @["w1", "w2", "w3"])
    let strategy = cm.selectStrategy(spec)
    check strategy == arsParameterServer

  test "select ring for medium groups":
    let cm = newCollectiveManager()
    var participants: seq[string] = @[]
    for i in 1..8:
      participants.add("w" & $i)
    let spec = newCollectiveSpec(ckAllReduceSum, participants)
    let strategy = cm.selectStrategy(spec)
    check strategy == arsRing

  test "select hierarchical for large groups":
    let cm = newCollectiveManager()
    var participants: seq[string] = @[]
    for i in 1..32:
      participants.add("w" & $i)
    let spec = newCollectiveSpec(ckAllReduceSum, participants)
    let strategy = cm.selectStrategy(spec)
    check strategy == arsHierarchical

suite "Cleanup and Statistics":
  test "get stats":
    let cm = newCollectiveManager(workerId = "worker-1")
    let spec1 = newCollectiveSpec(ckAllReduceSum, @["worker-1"])
    let spec2 = newCollectiveSpec(ckAllReduceMean, @["worker-1"])

    discard cm.initiate(spec1)
    discard cm.initiate(spec2)

    let (active, completed) = cm.getStats()
    check active == 2
    check completed == 0

  test "cleanup completed collectives":
    let cm = newCollectiveManager(workerId = "worker-1")
    let tensorRef = newUniqueTensorRef(newShape(100), dtFloat32)

    discard cm.allReduceSum(@["worker-1"], tensorRef)

    let (_, completed1) = cm.getStats()
    check completed1 == 1

    let cleaned = cm.cleanup(initDuration(seconds = 0))
    check cleaned == 1

    let (_, completed2) = cm.getStats()
    check completed2 == 0

suite "Error Handling":
  test "execute non-existent collective":
    let cm = newCollectiveManager(workerId = "worker-1")
    let result = cm.executeCollective("non-existent")
    check not result.success
    check result.error.isSome

  test "strict mode fails without all participants":
    let cm = newCollectiveManager(workerId = "worker-1")
    let spec = newCollectiveSpec(ckAllReduceSum, @["worker-1", "worker-2"], syncMode = smStrict)
    let collectiveId = cm.initiate(spec)

    # Only one participant
    let tensorRef = newUniqueTensorRef(newShape(100), dtFloat32)
    discard cm.participate(collectiveId, tensorRef)

    let result = cm.executeCollective(collectiveId)
    check not result.success
    check result.error.isSome
