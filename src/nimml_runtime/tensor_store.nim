## Tensor Store Module
##
## Content-Addressed Storage (CAS) and directory service for TensorRef.
## Manages tensor data storage, location tracking, and transfer.

import std/[tables, options, times, hashes, sequtils]
import nimml_core

type
  TensorStoreError* = object of CatchableError
    ## Base error for tensor store operations

  TensorNotFoundError* = object of TensorStoreError
    ## Tensor not found in store

  StorageFullError* = object of TensorStoreError
    ## Local storage is full

  TransferFailedError* = object of TensorStoreError
    ## Tensor transfer failed

  EvictionPolicy* = enum
    ## Policy for evicting tensors when storage is full
    epLRU           ## Least Recently Used
    epLFU           ## Least Frequently Used
    epFIFO          ## First In First Out
    epPriority      ## Priority-based (keep primary copies)

  TensorLocation* = object
    ## Location of a tensor in the distributed system
    tensorRef*: TensorRef
    workerId*: string
    deviceId*: string
    cachedUntil*: Option[Time]
    isPrimary*: bool

  TransferRequest* = object
    ## Request to transfer a tensor
    tensorRef*: TensorRef
    fromWorker*: string
    toWorker*: string
    priority*: int
    requestedAt*: Time

  TransferResult* = object
    ## Result of a tensor transfer operation
    success*: bool
    tensorData*: Option[TensorData]
    durationMs*: float
    bytesTransferred*: uint64
    error*: Option[string]

  TensorMetadata* = object
    ## Metadata for stored tensors
    tensorRef*: TensorRef
    storedAt*: Time
    lastAccessed*: Time
    accessCount*: int
    sizeBytes*: uint64
    isPrimary*: bool

  TensorStore* = ref object
    ## Content-addressed storage for tensors
    localStorage*: Table[Hash256, TensorData]
    metadata*: Table[Hash256, TensorMetadata]
    locationCache*: Table[Hash256, seq[TensorLocation]]
    maxLocalStorage*: uint64
    currentUsage*: uint64
    evictionPolicy*: EvictionPolicy
    workerId*: string
    deviceId*: string

const
  ChunkSize* = 1024 * 1024  ## 1MB chunks for transfer
  DefaultMaxStorage* = 10'u64 * 1024 * 1024 * 1024  ## 10GB

# Constructors

proc newTensorStore*(workerId: string = "local",
                     deviceId: string = "cpu",
                     maxLocalStorage: uint64 = DefaultMaxStorage,
                     evictionPolicy: EvictionPolicy = epLRU): TensorStore =
  ## Create a new tensor store
  TensorStore(
    localStorage: initTable[Hash256, TensorData](),
    metadata: initTable[Hash256, TensorMetadata](),
    locationCache: initTable[Hash256, seq[TensorLocation]](),
    maxLocalStorage: maxLocalStorage,
    currentUsage: 0'u64,
    evictionPolicy: evictionPolicy,
    workerId: workerId,
    deviceId: deviceId
  )

proc newTensorLocation*(tensorRef: TensorRef, workerId, deviceId: string,
                        isPrimary: bool = false,
                        cachedUntil: Option[Time] = none(Time)): TensorLocation =
  ## Create a new tensor location
  TensorLocation(
    tensorRef: tensorRef,
    workerId: workerId,
    deviceId: deviceId,
    cachedUntil: cachedUntil,
    isPrimary: isPrimary
  )

proc newTransferResult*(success: bool,
                        tensorData: Option[TensorData] = none(TensorData),
                        durationMs: float = 0.0,
                        bytesTransferred: uint64 = 0,
                        error: Option[string] = none(string)): TransferResult =
  ## Create a transfer result
  TransferResult(
    success: success,
    tensorData: tensorData,
    durationMs: durationMs,
    bytesTransferred: bytesTransferred,
    error: error
  )

# Size calculation

proc estimateSize*(data: TensorData): uint64 =
  ## Estimate storage size of tensor data
  var totalElements: uint64 = 1
  for dim in data.shape.dims:
    totalElements = totalElements * uint64(dim)

  let bytesPerElement = case data.dtype
    of dtFloat32: 4'u64
    of dtFloat64: 8'u64
    of dtInt32: 4'u64
    of dtInt64: 8'u64
    of dtBool: 1'u64
    of dtUint8: 1'u64
    of dtInt8: 1'u64
    of dtInt16: 2'u64
    of dtUInt16: 2'u64
    of dtUInt32: 4'u64
    of dtUInt64: 8'u64
    of dtFloat16, dtBfloat16: 2'u64
    of dtComplex64: 8'u64
    of dtComplex128: 16'u64

  totalElements * bytesPerElement

proc estimateSize*(tensorRef: TensorRef): uint64 =
  ## Estimate storage size from tensor reference
  var totalElements: uint64 = 1
  for dim in tensorRef.shape.dims:
    totalElements = totalElements * uint64(dim)

  let bytesPerElement = case tensorRef.dtype
    of dtFloat32: 4'u64
    of dtFloat64: 8'u64
    of dtInt32: 4'u64
    of dtInt64: 8'u64
    of dtBool: 1'u64
    of dtUint8: 1'u64
    of dtInt8: 1'u64
    of dtInt16: 2'u64
    of dtUInt16: 2'u64
    of dtUInt32: 4'u64
    of dtUInt64: 8'u64
    of dtFloat16, dtBfloat16: 2'u64
    of dtComplex64: 8'u64
    of dtComplex128: 16'u64

  totalElements * bytesPerElement

# Eviction

proc selectEvictionCandidate(ts: TensorStore): Option[Hash256] =
  ## Select a tensor to evict based on policy
  if ts.metadata.len == 0:
    return none(Hash256)

  var candidates: seq[(Hash256, TensorMetadata)] = @[]
  for hash, meta in ts.metadata.pairs:
    # Don't evict primary copies
    if not meta.isPrimary:
      candidates.add((hash, meta))

  if candidates.len == 0:
    return none(Hash256)

  case ts.evictionPolicy
  of epLRU:
    # Least recently used
    var oldest = candidates[0]
    for c in candidates:
      if c[1].lastAccessed < oldest[1].lastAccessed:
        oldest = c
    return some(oldest[0])

  of epLFU:
    # Least frequently used
    var leastUsed = candidates[0]
    for c in candidates:
      if c[1].accessCount < leastUsed[1].accessCount:
        leastUsed = c
    return some(leastUsed[0])

  of epFIFO:
    # First in first out
    var oldest = candidates[0]
    for c in candidates:
      if c[1].storedAt < oldest[1].storedAt:
        oldest = c
    return some(oldest[0])

  of epPriority:
    # Same as LRU for non-primary
    var oldest = candidates[0]
    for c in candidates:
      if c[1].lastAccessed < oldest[1].lastAccessed:
        oldest = c
    return some(oldest[0])

proc evictOne(ts: TensorStore): bool =
  ## Evict one tensor to make space
  let candidateOpt = ts.selectEvictionCandidate()
  if candidateOpt.isNone:
    return false

  let hash = candidateOpt.get
  if hash in ts.metadata:
    let meta = ts.metadata[hash]
    ts.currentUsage = ts.currentUsage - meta.sizeBytes
    ts.localStorage.del(hash)
    ts.metadata.del(hash)
    return true

  return false

proc makeSpace(ts: TensorStore, needed: uint64): bool =
  ## Make space for new data by evicting
  while ts.currentUsage + needed > ts.maxLocalStorage:
    if not ts.evictOne():
      return false
  return true

# Local storage operations

proc store*(ts: TensorStore, data: TensorData, isPrimary: bool = true): TensorRef =
  ## Store tensor data locally and return its reference
  let tensorRef = newTensorRef(data)  # Compute hash from data
  let size = data.estimateSize()

  # Check if already stored
  if tensorRef.hash in ts.localStorage:
    # Update access time
    if tensorRef.hash in ts.metadata:
      ts.metadata[tensorRef.hash].lastAccessed = getTime()
      ts.metadata[tensorRef.hash].accessCount.inc
    return tensorRef

  # Make space if needed
  if not ts.makeSpace(size):
    raise newException(StorageFullError, "Cannot make space for tensor")

  # Store data
  ts.localStorage[tensorRef.hash] = data
  ts.metadata[tensorRef.hash] = TensorMetadata(
    tensorRef: tensorRef,
    storedAt: getTime(),
    lastAccessed: getTime(),
    accessCount: 1,
    sizeBytes: size,
    isPrimary: isPrimary
  )
  ts.currentUsage = ts.currentUsage + size

  # Register location
  let loc = newTensorLocation(tensorRef, ts.workerId, ts.deviceId, isPrimary)
  if tensorRef.hash notin ts.locationCache:
    ts.locationCache[tensorRef.hash] = @[]
  ts.locationCache[tensorRef.hash].add(loc)

  tensorRef

proc get*(ts: TensorStore, tensorRef: TensorRef): Option[TensorData] =
  ## Get tensor data if available locally
  if tensorRef.hash in ts.localStorage:
    # Update access metadata
    if tensorRef.hash in ts.metadata:
      ts.metadata[tensorRef.hash].lastAccessed = getTime()
      ts.metadata[tensorRef.hash].accessCount.inc
    return some(ts.localStorage[tensorRef.hash])
  none(TensorData)

proc has*(ts: TensorStore, tensorRef: TensorRef): bool =
  ## Check if tensor is available locally
  tensorRef.hash in ts.localStorage

proc evict*(ts: TensorStore, tensorRef: TensorRef): bool =
  ## Evict tensor from local storage
  if tensorRef.hash in ts.localStorage:
    if tensorRef.hash in ts.metadata:
      let meta = ts.metadata[tensorRef.hash]
      ts.currentUsage = ts.currentUsage - meta.sizeBytes
      ts.metadata.del(tensorRef.hash)
    ts.localStorage.del(tensorRef.hash)

    # Remove from location cache
    if tensorRef.hash in ts.locationCache:
      ts.locationCache[tensorRef.hash] = ts.locationCache[tensorRef.hash].filterIt(
        it.workerId != ts.workerId or it.deviceId != ts.deviceId
      )
    return true
  false

# Directory service

proc registerLocation*(ts: TensorStore, loc: TensorLocation) =
  ## Register tensor location in directory
  if loc.tensorRef.hash notin ts.locationCache:
    ts.locationCache[loc.tensorRef.hash] = @[]

  # Check for duplicate
  for existing in ts.locationCache[loc.tensorRef.hash]:
    if existing.workerId == loc.workerId and existing.deviceId == loc.deviceId:
      return  # Already registered

  ts.locationCache[loc.tensorRef.hash].add(loc)

proc findLocations*(ts: TensorStore, tensorRef: TensorRef): seq[TensorLocation] =
  ## Find all locations of a tensor
  if tensorRef.hash in ts.locationCache:
    return ts.locationCache[tensorRef.hash]
  @[]

proc findPrimaryLocation*(ts: TensorStore, tensorRef: TensorRef): Option[TensorLocation] =
  ## Find the primary location of a tensor
  for loc in ts.findLocations(tensorRef):
    if loc.isPrimary:
      return some(loc)
  none(TensorLocation)

proc findNearestLocation*(ts: TensorStore, tensorRef: TensorRef,
                          preferWorker: string = ""): Option[TensorLocation] =
  ## Find nearest location of a tensor
  let locations = ts.findLocations(tensorRef)
  if locations.len == 0:
    return none(TensorLocation)

  # Prefer local
  for loc in locations:
    if loc.workerId == ts.workerId:
      return some(loc)

  # Prefer specified worker
  if preferWorker.len > 0:
    for loc in locations:
      if loc.workerId == preferWorker:
        return some(loc)

  # Prefer primary
  for loc in locations:
    if loc.isPrimary:
      return some(loc)

  # Return first available
  some(locations[0])

proc unregisterLocation*(ts: TensorStore, tensorRef: TensorRef,
                         workerId: string, deviceId: string) =
  ## Unregister a tensor location
  if tensorRef.hash in ts.locationCache:
    ts.locationCache[tensorRef.hash] = ts.locationCache[tensorRef.hash].filterIt(
      it.workerId != workerId or it.deviceId != deviceId
    )

# Transfer operations (stub implementations - would need actual network)

proc fetch*(ts: TensorStore, tensorRef: TensorRef,
            fromLocation: TensorLocation): TransferResult =
  ## Fetch tensor from remote location (stub)
  ## In real implementation, this would use network transport

  # Check if already local
  let localData = ts.get(tensorRef)
  if localData.isSome:
    return newTransferResult(
      success = true,
      tensorData = localData,
      bytesTransferred = tensorRef.estimateSize()
    )

  # Stub: return failure for remote fetch
  newTransferResult(
    success = false,
    error = some("Remote fetch not implemented - location: " & fromLocation.workerId)
  )

proc prefetch*(ts: TensorStore, refs: seq[TensorRef]) =
  ## Prefetch tensors in background (stub)
  ## Would trigger async fetches for missing tensors
  discard

proc ensureLocal*(ts: TensorStore, tensorRef: TensorRef): Option[TensorData] =
  ## Ensure tensor is available locally (fetch if needed)
  let localData = ts.get(tensorRef)
  if localData.isSome:
    return localData

  # Try to fetch from remote
  let locOpt = ts.findNearestLocation(tensorRef)
  if locOpt.isSome:
    let fetchResult = ts.fetch(tensorRef, locOpt.get)
    if fetchResult.success and fetchResult.tensorData.isSome:
      return fetchResult.tensorData

  none(TensorData)

# Garbage collection

proc collectGarbage*(ts: TensorStore, keepHashes: seq[Hash256]): int =
  ## Collect unused tensors. Returns number evicted.
  var evicted = 0
  var toRemove: seq[Hash256] = @[]

  for hash in ts.localStorage.keys:
    if hash notin keepHashes:
      toRemove.add(hash)

  for hash in toRemove:
    if hash in ts.metadata:
      let meta = ts.metadata[hash]
      ts.currentUsage = ts.currentUsage - meta.sizeBytes
      ts.metadata.del(hash)
    ts.localStorage.del(hash)
    evicted.inc

  evicted

proc usage*(ts: TensorStore): tuple[used, total: uint64] =
  ## Current storage usage
  (ts.currentUsage, ts.maxLocalStorage)

proc usageRatio*(ts: TensorStore): float =
  ## Current storage usage as ratio (0.0 - 1.0)
  if ts.maxLocalStorage == 0:
    return 0.0
  float(ts.currentUsage) / float(ts.maxLocalStorage)

# Statistics

proc count*(ts: TensorStore): int =
  ## Number of tensors stored
  ts.localStorage.len

proc primaryCount*(ts: TensorStore): int =
  ## Number of primary tensors
  var count = 0
  for meta in ts.metadata.values:
    if meta.isPrimary:
      count.inc
  count

proc cacheCount*(ts: TensorStore): int =
  ## Number of cached (non-primary) tensors
  ts.count() - ts.primaryCount()

# Iteration

iterator tensors*(ts: TensorStore): TensorRef =
  ## Iterate over stored tensor references
  for meta in ts.metadata.values:
    yield meta.tensorRef

iterator localData*(ts: TensorStore): (Hash256, TensorData) =
  ## Iterate over stored tensor data
  for hash, data in ts.localStorage.pairs:
    yield (hash, data)
