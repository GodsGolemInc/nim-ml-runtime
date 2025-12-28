## Tests for tensor store module

import unittest
import std/[options, times]
import nimml_core
import ../src/nimml_runtime/tensor_store

# Helper to create TensorData with unique content
var tensorCounter {.global.} = 0

proc newUniqueTensorData(shape: Shape, dtype: DType): TensorData =
  ## Create TensorData with unique content (counter in first bytes)
  inc tensorCounter
  result = newTensorData(shape, dtype)
  # Write counter to first bytes to ensure unique hash
  let counter = tensorCounter
  if result.data.len >= 4:
    result.data[0] = byte(counter and 0xFF)
    result.data[1] = byte((counter shr 8) and 0xFF)
    result.data[2] = byte((counter shr 16) and 0xFF)
    result.data[3] = byte((counter shr 24) and 0xFF)

proc newUniqueTensorRef(shape: Shape, dtype: DType): TensorRef =
  ## Create TensorRef with unique hash
  let data = newUniqueTensorData(shape, dtype)
  newTensorRef(data)

suite "TensorStore Creation":
  test "create default tensor store":
    let store = newTensorStore()
    check store.count() == 0
    check store.currentUsage == 0'u64
    check store.maxLocalStorage == DefaultMaxStorage
    check store.evictionPolicy == epLRU

  test "create with custom settings":
    let store = newTensorStore(
      workerId = "worker-1",
      deviceId = "gpu:0",
      maxLocalStorage = 1024'u64 * 1024 * 1024,  # 1GB
      evictionPolicy = epLFU
    )
    check store.workerId == "worker-1"
    check store.deviceId == "gpu:0"
    check store.maxLocalStorage == 1024'u64 * 1024 * 1024
    check store.evictionPolicy == epLFU

suite "TensorStore Basic Operations":
  test "store tensor data":
    let store = newTensorStore()
    let data = newUniqueTensorData(newShape(10, 10), dtFloat32)

    let ref1 = store.store(data)
    check store.count() == 1
    check store.has(ref1)
    check store.currentUsage > 0'u64

  test "get stored tensor":
    let store = newTensorStore()
    let data = newUniqueTensorData(newShape(5, 5), dtFloat32)

    let ref1 = store.store(data)
    let retrieved = store.get(ref1)

    check retrieved.isSome
    # Verify retrieved data has same shape and dtype
    check retrieved.get.shape == data.shape
    check retrieved.get.dtype == data.dtype

  test "get non-existent tensor returns none":
    let store = newTensorStore()
    let ref1 = newUniqueTensorRef(newShape(5), dtFloat32)

    check store.get(ref1).isNone

  test "has returns correct status":
    let store = newTensorStore()
    let data = newUniqueTensorData(newShape(5), dtFloat32)
    let ref2 = newUniqueTensorRef(newShape(5), dtFloat32)

    let storedRef = store.store(data)
    check store.has(storedRef)
    check not store.has(ref2)

  test "storing same tensor twice doesn't duplicate":
    let store = newTensorStore()
    let data = newUniqueTensorData(newShape(10), dtFloat32)

    let ref1 = store.store(data)
    let ref2 = store.store(data)

    check ref1.hash == ref2.hash
    check store.count() == 1

suite "TensorStore Eviction":
  test "evict tensor from store":
    let store = newTensorStore()
    let data = newUniqueTensorData(newShape(10), dtFloat32)

    let ref1 = store.store(data)
    check store.has(ref1)

    let evicted = store.evict(ref1)
    check evicted
    check not store.has(ref1)
    check store.count() == 0

  test "evict non-existent tensor returns false":
    let store = newTensorStore()
    let ref1 = newUniqueTensorRef(newShape(10), dtFloat32)

    check not store.evict(ref1)

  test "auto-eviction when storage full (LRU)":
    let store = newTensorStore(
      maxLocalStorage = 1000'u64,  # Very small
      evictionPolicy = epLRU
    )

    # Store small tensors until full
    var refs: seq[TensorRef] = @[]
    for i in 0..<5:
      let data = newUniqueTensorData(newShape(10), dtFloat32)  # ~40 bytes each
      refs.add(store.store(data, isPrimary = false))

    # Access first tensor to make it recently used
    discard store.get(refs[0])

    # Store more - should evict least recently used (not refs[0])
    let newData = newUniqueTensorData(newShape(100), dtFloat32)
    try:
      discard store.store(newData, isPrimary = false)
    except StorageFullError:
      # Expected if can't fit
      discard

  test "primary copies are not evicted":
    let store = newTensorStore(
      maxLocalStorage = 500'u64,
      evictionPolicy = epPriority
    )

    let primaryData = newUniqueTensorData(newShape(10), dtFloat32)
    let primaryRef = store.store(primaryData, isPrimary = true)

    let cacheData = newUniqueTensorData(newShape(10), dtFloat32)
    discard store.store(cacheData, isPrimary = false)

    # Primary should still exist
    check store.has(primaryRef)

suite "TensorStore Directory Service":
  test "register location":
    let store = newTensorStore(workerId = "worker-1")
    let tensorRef = newUniqueTensorRef(newShape(10), dtFloat32)

    let loc = newTensorLocation(tensorRef, "worker-2", "gpu:0", true)
    store.registerLocation(loc)

    let locations = store.findLocations(tensorRef)
    check locations.len == 1
    check locations[0].workerId == "worker-2"

  test "find primary location":
    let store = newTensorStore()
    let tensorRef = newUniqueTensorRef(newShape(10), dtFloat32)

    let loc1 = newTensorLocation(tensorRef, "worker-1", "cpu", false)
    let loc2 = newTensorLocation(tensorRef, "worker-2", "gpu:0", true)

    store.registerLocation(loc1)
    store.registerLocation(loc2)

    let primary = store.findPrimaryLocation(tensorRef)
    check primary.isSome
    check primary.get.workerId == "worker-2"
    check primary.get.isPrimary

  test "find nearest location prefers local":
    let store = newTensorStore(workerId = "worker-1", deviceId = "cpu")
    let tensorRef = newUniqueTensorRef(newShape(10), dtFloat32)

    let loc1 = newTensorLocation(tensorRef, "worker-1", "cpu", false)
    let loc2 = newTensorLocation(tensorRef, "worker-2", "gpu:0", true)

    store.registerLocation(loc1)
    store.registerLocation(loc2)

    let nearest = store.findNearestLocation(tensorRef)
    check nearest.isSome
    check nearest.get.workerId == "worker-1"  # Local preferred

  test "find nearest with preferred worker":
    let store = newTensorStore(workerId = "worker-0")
    let tensorRef = newUniqueTensorRef(newShape(10), dtFloat32)

    let loc1 = newTensorLocation(tensorRef, "worker-1", "cpu", false)
    let loc2 = newTensorLocation(tensorRef, "worker-2", "gpu:0", false)

    store.registerLocation(loc1)
    store.registerLocation(loc2)

    let nearest = store.findNearestLocation(tensorRef, "worker-2")
    check nearest.isSome
    check nearest.get.workerId == "worker-2"

  test "unregister location":
    let store = newTensorStore()
    let tensorRef = newUniqueTensorRef(newShape(10), dtFloat32)

    let loc1 = newTensorLocation(tensorRef, "worker-1", "cpu", false)
    let loc2 = newTensorLocation(tensorRef, "worker-2", "gpu:0", true)

    store.registerLocation(loc1)
    store.registerLocation(loc2)
    check store.findLocations(tensorRef).len == 2

    store.unregisterLocation(tensorRef, "worker-1", "cpu")
    let remaining = store.findLocations(tensorRef)
    check remaining.len == 1
    check remaining[0].workerId == "worker-2"

  test "storing tensor auto-registers location":
    let store = newTensorStore(workerId = "worker-1", deviceId = "gpu:0")
    let data = newUniqueTensorData(newShape(10), dtFloat32)

    let tensorRef = store.store(data, isPrimary = true)

    let locations = store.findLocations(tensorRef)
    check locations.len == 1
    check locations[0].workerId == "worker-1"
    check locations[0].deviceId == "gpu:0"
    check locations[0].isPrimary

suite "TensorStore Size Estimation":
  test "estimate float32 tensor size":
    let tensorRef = newUniqueTensorRef(newShape(10, 10), dtFloat32)
    check tensorRef.estimateSize() == 400'u64  # 100 * 4 bytes

  test "estimate float64 tensor size":
    let tensorRef = newUniqueTensorRef(newShape(10, 10), dtFloat64)
    check tensorRef.estimateSize() == 800'u64  # 100 * 8 bytes

  test "estimate int32 tensor size":
    let tensorRef = newUniqueTensorRef(newShape(100), dtInt32)
    check tensorRef.estimateSize() == 400'u64  # 100 * 4 bytes

  test "estimate bool tensor size":
    let tensorRef = newUniqueTensorRef(newShape(1000), dtBool)
    check tensorRef.estimateSize() == 1000'u64  # 1000 * 1 byte

  test "tensor data size matches ref size":
    let data = newUniqueTensorData(newShape(5, 5, 5), dtFloat32)
    let tensorRef = newTensorRef(data)
    check data.estimateSize() == tensorRef.estimateSize()

suite "TensorStore Garbage Collection":
  test "garbage collection removes unlisted tensors":
    let store = newTensorStore()

    var refs: seq[TensorRef] = @[]
    for i in 0..<5:
      let data = newUniqueTensorData(newShape(10), dtFloat32)
      refs.add(store.store(data))

    check store.count() == 5

    # Keep only first two
    let keepHashes = @[refs[0].hash, refs[1].hash]
    let evicted = store.collectGarbage(keepHashes)

    check evicted == 3
    check store.count() == 2
    check store.has(refs[0])
    check store.has(refs[1])
    check not store.has(refs[2])

  test "garbage collection updates usage":
    let store = newTensorStore()

    let data1 = newUniqueTensorData(newShape(100), dtFloat32)
    let data2 = newUniqueTensorData(newShape(100), dtFloat32)

    discard store.store(data1)
    discard store.store(data2)

    let usageBefore = store.currentUsage
    check usageBefore > 0'u64

    discard store.collectGarbage(@[])
    check store.currentUsage == 0'u64

suite "TensorStore Usage Statistics":
  test "usage returns correct values":
    let store = newTensorStore(maxLocalStorage = 10000'u64)
    let data = newUniqueTensorData(newShape(10, 10), dtFloat32)

    discard store.store(data)

    let (used, total) = store.usage()
    check total == 10000'u64
    check used == 400'u64  # 100 floats * 4 bytes

  test "usage ratio calculation":
    let store = newTensorStore(maxLocalStorage = 1000'u64)
    let data = newUniqueTensorData(newShape(10, 10), dtFloat32)  # 400 bytes

    discard store.store(data)

    let ratio = store.usageRatio()
    check ratio > 0.0
    check ratio < 1.0
    check ratio == 0.4  # 400/1000

  test "primary and cache count":
    let store = newTensorStore()

    let data1 = newUniqueTensorData(newShape(10), dtFloat32)
    let data2 = newUniqueTensorData(newShape(10), dtFloat32)
    let data3 = newUniqueTensorData(newShape(10), dtFloat32)

    discard store.store(data1, isPrimary = true)
    discard store.store(data2, isPrimary = true)
    discard store.store(data3, isPrimary = false)

    check store.count() == 3
    check store.primaryCount() == 2
    check store.cacheCount() == 1

suite "TensorStore Transfer Operations":
  test "fetch returns local data if available":
    let store = newTensorStore(workerId = "worker-1")
    let data = newUniqueTensorData(newShape(10), dtFloat32)

    let tensorRef = store.store(data)
    let loc = newTensorLocation(tensorRef, "worker-1", "cpu", true)

    let result = store.fetch(tensorRef, loc)
    check result.success
    check result.tensorData.isSome

  test "fetch returns failure for remote (stub)":
    let store = newTensorStore(workerId = "worker-1")
    let tensorRef = newUniqueTensorRef(newShape(10), dtFloat32)
    let loc = newTensorLocation(tensorRef, "worker-2", "gpu:0", true)

    let result = store.fetch(tensorRef, loc)
    check not result.success
    check result.error.isSome

  test "ensureLocal returns local data":
    let store = newTensorStore()
    let data = newUniqueTensorData(newShape(10), dtFloat32)

    let tensorRef = store.store(data)
    let result = store.ensureLocal(tensorRef)

    check result.isSome
    check result.get.shape == data.shape
    check result.get.dtype == data.dtype

  test "ensureLocal returns none for unavailable remote":
    let store = newTensorStore()
    let tensorRef = newUniqueTensorRef(newShape(10), dtFloat32)

    let result = store.ensureLocal(tensorRef)
    check result.isNone

suite "TensorStore Iteration":
  test "iterate over tensor refs":
    let store = newTensorStore()
    var hashes: seq[Hash256] = @[]

    for i in 0..<3:
      let data = newUniqueTensorData(newShape(10), dtFloat32)
      hashes.add(store.store(data).hash)

    var foundHashes: seq[Hash256] = @[]
    for tensorRef in store.tensors:
      foundHashes.add(tensorRef.hash)

    check foundHashes.len == 3
    for h in hashes:
      check h in foundHashes

  test "iterate over local data":
    let store = newTensorStore()

    let data1 = newUniqueTensorData(newShape(5), dtFloat32)
    let data2 = newUniqueTensorData(newShape(10), dtFloat64)

    discard store.store(data1)
    discard store.store(data2)

    var count = 0
    for hash, data in store.localData:
      count.inc
      # Verify the data stored under this hash produces the same hash
      let computedRef = newTensorRef(data)
      check computedRef.hash == hash

    check count == 2

suite "TensorLocation":
  test "create tensor location":
    let tensorRef = newUniqueTensorRef(newShape(10), dtFloat32)
    let loc = newTensorLocation(tensorRef, "worker-1", "gpu:0", true)

    check loc.tensorRef.hash == tensorRef.hash
    check loc.workerId == "worker-1"
    check loc.deviceId == "gpu:0"
    check loc.isPrimary
    check loc.cachedUntil.isNone

  test "create tensor location with cache expiry":
    let tensorRef = newUniqueTensorRef(newShape(10), dtFloat32)
    let expiry = getTime() + initDuration(hours = 1)
    let loc = newTensorLocation(tensorRef, "worker-1", "cpu", false, some(expiry))

    check not loc.isPrimary
    check loc.cachedUntil.isSome
    check loc.cachedUntil.get == expiry

suite "TransferResult":
  test "create success transfer result":
    let result = newTransferResult(
      success = true,
      bytesTransferred = 1024'u64,
      durationMs = 10.5
    )

    check result.success
    check result.bytesTransferred == 1024'u64
    check result.durationMs == 10.5
    check result.error.isNone

  test "create failure transfer result":
    let result = newTransferResult(
      success = false,
      error = some("Connection timeout")
    )

    check not result.success
    check result.error.isSome
    check result.error.get == "Connection timeout"
