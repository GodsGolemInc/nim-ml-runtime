## Collectives Module
##
## Distributed collective operations for ML training.
## Provides AllReduce, AllGather, ReduceScatter, Broadcast.

import std/[tables, options, times, hashes]
import nimml_core
import ./tensor_store

type
  CollectiveError* = object of CatchableError
    ## Base error for collective operations

  CollectiveTimeoutError* = object of CollectiveError
    ## Collective operation timed out

  ParticipantDroppedError* = object of CollectiveError
    ## A participant dropped from the collective

  AggregationError* = object of CollectiveError
    ## Error during aggregation

  CollectiveKind* = enum
    ## Type of collective operation
    ckAllReduceSum      ## Sum all inputs
    ckAllReduceMean     ## Mean of all inputs
    ckAllGather         ## Gather all inputs to all
    ckReduceScatter     ## Reduce and scatter
    ckBroadcast         ## Broadcast from root

  SyncMode* = enum
    ## Synchronization mode for collectives
    smStrict        ## All must participate (sync SGD)
    smElastic       ## Allow dropout (elastic training)
    smBestEffort    ## No guarantees (clustering)

  AllReduceStrategy* = enum
    ## Strategy for AllReduce implementation
    arsParameterServer  ## Central aggregator
    arsRing             ## Ring-based (bandwidth optimal)
    arsTree             ## Tree-based (latency optimal)
    arsHierarchical     ## Two-level (intra-node + inter-node)

  Participant* = object
    ## A participant in a collective operation
    workerId*: string
    inputRef*: TensorRef
    weight*: float
    joinedAt*: Time
    ready*: bool

  CollectiveSpec* = object
    ## Specification for a collective operation
    id*: string
    kind*: CollectiveKind
    participants*: seq[string]
    inputRefs*: seq[TensorRef]
    outputRef*: Option[TensorRef]
    dtype*: DType
    syncMode*: SyncMode
    timeout*: Duration
    strategy*: AllReduceStrategy

  CollectiveResult* = object
    ## Result of a collective operation
    success*: bool
    outputRef*: TensorRef
    actualParticipants*: seq[string]
    durationMs*: float
    error*: Option[string]
    droppedParticipants*: seq[string]

  CollectiveState* = enum
    ## State of a collective operation
    csInitializing    ## Waiting for participants
    csGathering       ## Gathering inputs
    csAggregating     ## Performing aggregation
    csDistributing    ## Distributing results
    csCompleted       ## Successfully completed
    csFailed          ## Failed with error
    csTimedOut        ## Timed out

  ActiveCollective* = ref object
    ## An active collective operation
    spec*: CollectiveSpec
    participants*: Table[string, Participant]
    state*: CollectiveState
    startTime*: Time
    aggregatedRef*: Option[TensorRef]
    error*: Option[string]

  CollectiveManager* = ref object
    ## Manager for collective operations
    tensorStore*: TensorStore
    workerId*: string
    activeCollectives*: Table[string, ActiveCollective]
    completedCollectives*: Table[string, CollectiveResult]
    defaultTimeout*: Duration
    defaultStrategy*: AllReduceStrategy

# ID generation
var collectiveCounter {.global.} = 0

proc generateCollectiveId(): string =
  inc collectiveCounter
  "collective-" & $collectiveCounter

# Constructors

proc newParticipant*(workerId: string, inputRef: TensorRef,
                     weight: float = 1.0): Participant =
  ## Create a new participant
  Participant(
    workerId: workerId,
    inputRef: inputRef,
    weight: weight,
    joinedAt: getTime(),
    ready: false
  )

proc newCollectiveSpec*(kind: CollectiveKind,
                        participants: seq[string],
                        dtype: DType = dtFloat32,
                        syncMode: SyncMode = smStrict,
                        timeout: Duration = initDuration(seconds = 60),
                        strategy: AllReduceStrategy = arsParameterServer,
                        id: string = ""): CollectiveSpec =
  ## Create a collective specification
  CollectiveSpec(
    id: if id.len > 0: id else: generateCollectiveId(),
    kind: kind,
    participants: participants,
    inputRefs: @[],
    outputRef: none(TensorRef),
    dtype: dtype,
    syncMode: syncMode,
    timeout: timeout,
    strategy: strategy
  )

proc newCollectiveResult*(success: bool,
                          outputRef: TensorRef = nil,
                          actualParticipants: seq[string] = @[],
                          durationMs: float = 0.0,
                          error: Option[string] = none(string),
                          droppedParticipants: seq[string] = @[]): CollectiveResult =
  ## Create a collective result
  CollectiveResult(
    success: success,
    outputRef: outputRef,
    actualParticipants: actualParticipants,
    durationMs: durationMs,
    error: error,
    droppedParticipants: droppedParticipants
  )

proc newActiveCollective*(spec: CollectiveSpec): ActiveCollective =
  ## Create a new active collective
  ActiveCollective(
    spec: spec,
    participants: initTable[string, Participant](),
    state: csInitializing,
    startTime: getTime(),
    aggregatedRef: none(TensorRef),
    error: none(string)
  )

proc newCollectiveManager*(tensorStore: TensorStore = nil,
                           workerId: string = "default",
                           defaultTimeout: Duration = initDuration(seconds = 60),
                           defaultStrategy: AllReduceStrategy = arsParameterServer): CollectiveManager =
  ## Create a new collective manager
  CollectiveManager(
    tensorStore: tensorStore,
    workerId: workerId,
    activeCollectives: initTable[string, ActiveCollective](),
    completedCollectives: initTable[string, CollectiveResult](),
    defaultTimeout: defaultTimeout,
    defaultStrategy: defaultStrategy
  )

# Collective lifecycle

proc initiate*(cm: CollectiveManager, spec: CollectiveSpec): string =
  ## Initiate a new collective operation
  let collective = newActiveCollective(spec)
  cm.activeCollectives[spec.id] = collective
  spec.id

proc participate*(cm: CollectiveManager, collectiveId: string,
                  inputRef: TensorRef, weight: float = 1.0): bool =
  ## Join a collective as a participant
  if collectiveId notin cm.activeCollectives:
    return false

  let collective = cm.activeCollectives[collectiveId]

  if collective.state != csInitializing and collective.state != csGathering:
    return false

  # Check if this worker should participate
  if cm.workerId notin collective.spec.participants:
    if collective.spec.syncMode != smBestEffort:
      return false

  collective.participants[cm.workerId] = newParticipant(cm.workerId, inputRef, weight)
  collective.participants[cm.workerId].ready = true

  # Transition to gathering if first participant
  if collective.state == csInitializing:
    collective.state = csGathering

  true

proc checkReady*(cm: CollectiveManager, collectiveId: string): bool =
  ## Check if all expected participants have joined
  if collectiveId notin cm.activeCollectives:
    return false

  let collective = cm.activeCollectives[collectiveId]

  case collective.spec.syncMode
  of smStrict:
    # All participants must be ready
    for workerId in collective.spec.participants:
      if workerId notin collective.participants or
         not collective.participants[workerId].ready:
        return false
    true

  of smElastic:
    # At least half must be ready
    var readyCount = 0
    for p in collective.participants.values:
      if p.ready:
        readyCount.inc
    readyCount >= (collective.spec.participants.len + 1) div 2

  of smBestEffort:
    # At least one ready
    for p in collective.participants.values:
      if p.ready:
        return true
    false

proc checkTimeout*(cm: CollectiveManager, collectiveId: string): bool =
  ## Check if collective has timed out
  if collectiveId notin cm.activeCollectives:
    return false

  let collective = cm.activeCollectives[collectiveId]
  getTime() - collective.startTime > collective.spec.timeout

# Aggregation operations (stubs - would need actual tensor math)

proc aggregateSum(inputs: seq[TensorRef], weights: seq[float]): TensorRef =
  ## Sum tensors (stub)
  if inputs.len > 0:
    return inputs[0]  # Placeholder
  nil

proc aggregateMean(inputs: seq[TensorRef], weights: seq[float]): TensorRef =
  ## Mean of tensors (stub)
  if inputs.len > 0:
    return inputs[0]  # Placeholder
  nil

proc concatenate(inputs: seq[TensorRef]): TensorRef =
  ## Concatenate tensors (stub)
  if inputs.len > 0:
    return inputs[0]  # Placeholder
  nil

# Strategy selection

proc selectStrategy*(cm: CollectiveManager, spec: CollectiveSpec): AllReduceStrategy =
  ## Auto-select best strategy based on conditions
  # Simple heuristic
  if spec.participants.len <= 4:
    arsParameterServer
  elif spec.participants.len <= 16:
    arsRing
  else:
    arsHierarchical

# Execution

proc executeCollective*(cm: CollectiveManager, collectiveId: string): CollectiveResult =
  ## Execute a collective operation
  if collectiveId notin cm.activeCollectives:
    return newCollectiveResult(false, error = some("Collective not found"))

  let collective = cm.activeCollectives[collectiveId]
  let startTime = getTime()

  # Check if ready or timed out
  if cm.checkTimeout(collectiveId):
    if collective.spec.syncMode == smStrict:
      collective.state = csTimedOut
      collective.error = some("Collective timed out waiting for participants")
      let timeoutResult = newCollectiveResult(
        false,
        error = collective.error,
        durationMs = (getTime() - startTime).inMilliseconds.float
      )
      cm.completedCollectives[collectiveId] = timeoutResult
      cm.activeCollectives.del(collectiveId)
      return timeoutResult

  if not cm.checkReady(collectiveId):
    if collective.spec.syncMode == smStrict:
      return newCollectiveResult(false, error = some("Not all participants ready"))

  # Gather inputs
  collective.state = csAggregating
  var inputs: seq[TensorRef] = @[]
  var weights: seq[float] = @[]
  var actualParticipants: seq[string] = @[]
  var droppedParticipants: seq[string] = @[]

  for workerId in collective.spec.participants:
    if workerId in collective.participants and collective.participants[workerId].ready:
      let p = collective.participants[workerId]
      inputs.add(p.inputRef)
      weights.add(p.weight)
      actualParticipants.add(workerId)
    else:
      droppedParticipants.add(workerId)

  # Perform aggregation
  var outputRef: TensorRef = nil
  case collective.spec.kind
  of ckAllReduceSum:
    outputRef = aggregateSum(inputs, weights)
  of ckAllReduceMean:
    outputRef = aggregateMean(inputs, weights)
  of ckAllGather:
    outputRef = concatenate(inputs)
  of ckReduceScatter:
    outputRef = aggregateSum(inputs, weights)  # Simplified
  of ckBroadcast:
    if inputs.len > 0:
      outputRef = inputs[0]

  # Distribute result
  collective.state = csDistributing
  collective.aggregatedRef = if outputRef.isNil: none(TensorRef) else: some(outputRef)

  # Complete
  collective.state = csCompleted
  let duration = (getTime() - startTime).inMilliseconds.float

  let finalResult = newCollectiveResult(
    success = true,
    outputRef = outputRef,
    actualParticipants = actualParticipants,
    durationMs = duration,
    droppedParticipants = droppedParticipants
  )

  cm.completedCollectives[collectiveId] = finalResult
  cm.activeCollectives.del(collectiveId)
  finalResult

# High-level API

proc allReduceSum*(cm: CollectiveManager, participants: seq[string],
                   localInput: TensorRef, weight: float = 1.0): CollectiveResult =
  ## Perform sum AllReduce
  let spec = newCollectiveSpec(ckAllReduceSum, participants, dtFloat32, smStrict,
                               cm.defaultTimeout, cm.defaultStrategy)
  let collectiveId = cm.initiate(spec)
  discard cm.participate(collectiveId, localInput, weight)
  cm.executeCollective(collectiveId)

proc allReduceMean*(cm: CollectiveManager, participants: seq[string],
                    localInput: TensorRef, weight: float = 1.0): CollectiveResult =
  ## Perform mean AllReduce
  let spec = newCollectiveSpec(ckAllReduceMean, participants, dtFloat32, smStrict,
                               cm.defaultTimeout, cm.defaultStrategy)
  let collectiveId = cm.initiate(spec)
  discard cm.participate(collectiveId, localInput, weight)
  cm.executeCollective(collectiveId)

proc allGather*(cm: CollectiveManager, participants: seq[string],
                localInput: TensorRef): CollectiveResult =
  ## Perform AllGather
  let spec = newCollectiveSpec(ckAllGather, participants)
  let collectiveId = cm.initiate(spec)
  discard cm.participate(collectiveId, localInput)
  cm.executeCollective(collectiveId)

proc broadcast*(cm: CollectiveManager, participants: seq[string],
                root: string, data: TensorRef): CollectiveResult =
  ## Broadcast from root to all
  let spec = newCollectiveSpec(ckBroadcast, participants)
  let collectiveId = cm.initiate(spec)
  if cm.workerId == root:
    discard cm.participate(collectiveId, data)
  cm.executeCollective(collectiveId)

proc reduceScatter*(cm: CollectiveManager, participants: seq[string],
                    localInput: TensorRef): CollectiveResult =
  ## Perform ReduceScatter
  let spec = newCollectiveSpec(ckReduceScatter, participants)
  let collectiveId = cm.initiate(spec)
  discard cm.participate(collectiveId, localInput)
  cm.executeCollective(collectiveId)

# Status and monitoring

proc getCollectiveState*(cm: CollectiveManager, collectiveId: string): Option[CollectiveState] =
  ## Get state of a collective
  if collectiveId in cm.activeCollectives:
    return some(cm.activeCollectives[collectiveId].state)
  if collectiveId in cm.completedCollectives:
    if cm.completedCollectives[collectiveId].success:
      return some(csCompleted)
    else:
      return some(csFailed)
  none(CollectiveState)

proc getCollectiveResult*(cm: CollectiveManager, collectiveId: string): Option[CollectiveResult] =
  ## Get result of a completed collective
  if collectiveId in cm.completedCollectives:
    return some(cm.completedCollectives[collectiveId])
  none(CollectiveResult)

proc getActiveCollectives*(cm: CollectiveManager): seq[string] =
  ## Get IDs of active collectives
  for id in cm.activeCollectives.keys:
    result.add(id)

proc getParticipantCount*(cm: CollectiveManager, collectiveId: string): int =
  ## Get number of participants in a collective
  if collectiveId in cm.activeCollectives:
    return cm.activeCollectives[collectiveId].participants.len
  0

proc cancel*(cm: CollectiveManager, collectiveId: string): bool =
  ## Cancel an active collective
  if collectiveId notin cm.activeCollectives:
    return false

  let collective = cm.activeCollectives[collectiveId]
  collective.state = csFailed
  collective.error = some("Cancelled")

  let cancelResult = newCollectiveResult(
    success = false,
    error = some("Cancelled")
  )
  cm.completedCollectives[collectiveId] = cancelResult
  cm.activeCollectives.del(collectiveId)
  true

# Cleanup

proc cleanup*(cm: CollectiveManager, olderThan: Duration): int {.used.} =
  ## Clean up old completed collectives
  # Note: olderThan is reserved for future filtering by completion time
  discard olderThan
  var toRemove: seq[string] = @[]

  for id in cm.completedCollectives.keys:
    toRemove.add(id)

  for id in toRemove:
    cm.completedCollectives.del(id)

  toRemove.len

proc getStats*(cm: CollectiveManager): tuple[active, completed: int] =
  ## Get collective statistics
  (cm.activeCollectives.len, cm.completedCollectives.len)
