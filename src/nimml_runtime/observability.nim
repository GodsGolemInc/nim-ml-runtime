## Observability Module
##
## Provides logging, metrics, tracing, and audit functionality.
## Supports Prometheus-compatible metrics export.

import std/[tables, options, times, strutils, strformat, sequtils, json]

type
  MetricKind* = enum
    ## Type of metric
    mkCounter       ## Monotonically increasing
    mkGauge         ## Point-in-time value
    mkHistogram     ## Distribution
    mkSummary       ## Quantiles

  Metric* = object
    ## A single metric observation
    name*: string
    kind*: MetricKind
    labels*: Table[string, string]
    value*: float
    timestamp*: Time

  MetricDefinition* = object
    ## Definition of a metric
    name*: string
    kind*: MetricKind
    help*: string
    labelNames*: seq[string]

  TraceSpan* = object
    ## A span in a distributed trace
    traceId*: string
    spanId*: string
    parentSpanId*: Option[string]
    operationName*: string
    startTime*: Time
    endTime*: Option[Time]
    tags*: Table[string, string]
    logs*: seq[SpanLog]
    status*: SpanStatus

  SpanLog* = object
    ## Log entry within a span
    timestamp*: Time
    fields*: Table[string, string]

  SpanStatus* = enum
    ## Status of a span
    ssActive        ## Currently executing
    ssCompleted     ## Finished successfully
    ssFailed        ## Finished with error

  AuditEntry* = object
    ## Audit log entry
    entryId*: string
    timestamp*: Time
    actor*: string            ## Worker or user ID
    action*: string           ## e.g., "task_complete", "collective_start"
    resource*: string         ## e.g., "task:123", "tensor:abc"
    inputDigest*: string
    outputDigest*: string
    metadata*: Table[string, string]

  Observability* = ref object
    ## Central observability manager
    metricsBuffer*: seq[Metric]
    metricDefinitions*: Table[string, MetricDefinition]
    currentValues*: Table[string, float]  ## For counters/gauges
    histogramBuckets*: Table[string, seq[float]]
    activeSpans*: Table[string, TraceSpan]
    completedSpans*: seq[TraceSpan]
    auditLog*: seq[AuditEntry]
    flushInterval*: Duration
    maxBufferSize*: int
    lastFlush*: Time
    workerId*: string

# Predefined metric names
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

# ID generation
var spanCounter {.global.} = 0
var traceCounter {.global.} = 0
var auditCounter {.global.} = 0

proc generateSpanId(): string =
  inc spanCounter
  fmt"span-{spanCounter:08d}"

proc generateTraceId(): string =
  inc traceCounter
  fmt"trace-{traceCounter:08d}"

proc generateAuditId(): string =
  inc auditCounter
  fmt"audit-{auditCounter:08d}"

# Constructors

proc newObservability*(workerId: string = "default",
                       flushInterval: Duration = initDuration(seconds = 10),
                       maxBufferSize: int = 10000): Observability =
  ## Create new observability manager
  Observability(
    metricsBuffer: @[],
    metricDefinitions: initTable[string, MetricDefinition](),
    currentValues: initTable[string, float](),
    histogramBuckets: initTable[string, seq[float]](),
    activeSpans: initTable[string, TraceSpan](),
    completedSpans: @[],
    auditLog: @[],
    flushInterval: flushInterval,
    maxBufferSize: maxBufferSize,
    lastFlush: getTime(),
    workerId: workerId
  )

proc newMetric*(name: string, kind: MetricKind, value: float,
                labels: Table[string, string] = initTable[string, string]()): Metric =
  ## Create a new metric
  Metric(
    name: name,
    kind: kind,
    labels: labels,
    value: value,
    timestamp: getTime()
  )

proc newSpanLog*(fields: Table[string, string]): SpanLog =
  ## Create a new span log
  SpanLog(
    timestamp: getTime(),
    fields: fields
  )

# Metric definitions

proc defineMetric*(o: Observability, name: string, kind: MetricKind,
                   help: string, labelNames: seq[string] = @[]) =
  ## Define a metric type
  o.metricDefinitions[name] = MetricDefinition(
    name: name,
    kind: kind,
    help: help,
    labelNames: labelNames
  )

proc defineHistogram*(o: Observability, name: string, help: string,
                      buckets: seq[float] = @[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]) =
  ## Define a histogram metric with bucket boundaries
  o.defineMetric(name, mkHistogram, help)
  o.histogramBuckets[name] = buckets

# Metrics recording

proc labelKey(name: string, labels: Table[string, string]): string =
  ## Generate unique key for metric with labels
  var parts: seq[string] = @[name]
  for k, v in labels.pairs:
    parts.add(fmt"{k}={v}")
  parts.join(";")

proc counter*(o: Observability, name: string, value: float = 1.0,
              labels: Table[string, string] = initTable[string, string]()) =
  ## Increment a counter
  let key = labelKey(name, labels)
  if key notin o.currentValues:
    o.currentValues[key] = 0.0
  o.currentValues[key] += value

  o.metricsBuffer.add(newMetric(name, mkCounter, o.currentValues[key], labels))

  # Trim buffer if too large
  if o.metricsBuffer.len > o.maxBufferSize:
    o.metricsBuffer = o.metricsBuffer[o.metricsBuffer.len - o.maxBufferSize .. ^1]

proc gauge*(o: Observability, name: string, value: float,
            labels: Table[string, string] = initTable[string, string]()) =
  ## Set a gauge value
  let key = labelKey(name, labels)
  o.currentValues[key] = value

  o.metricsBuffer.add(newMetric(name, mkGauge, value, labels))

proc histogram*(o: Observability, name: string, value: float,
                labels: Table[string, string] = initTable[string, string]()) =
  ## Record a histogram observation
  o.metricsBuffer.add(newMetric(name, mkHistogram, value, labels))

proc summary*(o: Observability, name: string, value: float,
              labels: Table[string, string] = initTable[string, string]()) =
  ## Record a summary observation
  o.metricsBuffer.add(newMetric(name, mkSummary, value, labels))

# Metric retrieval

proc getMetric*(o: Observability, name: string,
                labels: Table[string, string] = initTable[string, string]()): Option[float] =
  ## Get current value of a counter/gauge
  let key = labelKey(name, labels)
  if key in o.currentValues:
    some(o.currentValues[key])
  else:
    none(float)

proc getAllMetrics*(o: Observability): seq[Metric] =
  ## Get all recorded metrics
  o.metricsBuffer

proc getRecentMetrics*(o: Observability, since: Time): seq[Metric] =
  ## Get metrics since a given time
  o.metricsBuffer.filterIt(it.timestamp >= since)

# Tracing

proc startSpan*(o: Observability, operationName: string,
                parentSpanId: Option[string] = none(string),
                traceId: string = ""): TraceSpan =
  ## Start a new trace span
  let spanId = generateSpanId()
  let actualTraceId = if traceId.len > 0: traceId else: generateTraceId()

  result = TraceSpan(
    traceId: actualTraceId,
    spanId: spanId,
    parentSpanId: parentSpanId,
    operationName: operationName,
    startTime: getTime(),
    endTime: none(Time),
    tags: initTable[string, string](),
    logs: @[],
    status: ssActive
  )

  o.activeSpans[spanId] = result

proc endSpan*(o: Observability, spanId: string, status: SpanStatus = ssCompleted) =
  ## End a trace span
  if spanId in o.activeSpans:
    var span = o.activeSpans[spanId]
    span.endTime = some(getTime())
    span.status = status
    o.completedSpans.add(span)
    o.activeSpans.del(spanId)

proc tagSpan*(o: Observability, spanId: string, key, value: string) =
  ## Add a tag to a span
  if spanId in o.activeSpans:
    o.activeSpans[spanId].tags[key] = value

proc logToSpan*(o: Observability, spanId: string,
                fields: Table[string, string]) =
  ## Add a log entry to a span
  if spanId in o.activeSpans:
    o.activeSpans[spanId].logs.add(newSpanLog(fields))

proc getSpan*(o: Observability, spanId: string): Option[TraceSpan] =
  ## Get a span by ID
  if spanId in o.activeSpans:
    return some(o.activeSpans[spanId])

  for span in o.completedSpans:
    if span.spanId == spanId:
      return some(span)

  none(TraceSpan)

proc getActiveSpans*(o: Observability): seq[TraceSpan] =
  ## Get all active spans
  for span in o.activeSpans.values:
    result.add(span)

proc getCompletedSpans*(o: Observability): seq[TraceSpan] =
  ## Get all completed spans
  o.completedSpans

# Convenience template for span lifetime
template withSpan*(o: Observability, name: string, body: untyped): untyped =
  ## Execute body within a traced span
  let span = o.startSpan(name)
  try:
    body
    o.endSpan(span.spanId, ssCompleted)
  except:
    o.endSpan(span.spanId, ssFailed)
    raise

# Audit logging

proc audit*(o: Observability, actor, action, resource: string,
            inputDigest: string = "", outputDigest: string = "",
            metadata: Table[string, string] = initTable[string, string]()) =
  ## Record an audit entry
  o.auditLog.add(AuditEntry(
    entryId: generateAuditId(),
    timestamp: getTime(),
    actor: actor,
    action: action,
    resource: resource,
    inputDigest: inputDigest,
    outputDigest: outputDigest,
    metadata: metadata
  ))

proc getAuditLog*(o: Observability, since: Time = fromUnix(0),
                  actor: Option[string] = none(string),
                  action: Option[string] = none(string)): seq[AuditEntry] =
  ## Get filtered audit log
  for entry in o.auditLog:
    if entry.timestamp < since:
      continue
    if actor.isSome and entry.actor != actor.get:
      continue
    if action.isSome and entry.action != action.get:
      continue
    result.add(entry)

proc getAuditEntry*(o: Observability, entryId: string): Option[AuditEntry] =
  ## Get audit entry by ID
  for entry in o.auditLog:
    if entry.entryId == entryId:
      return some(entry)
  none(AuditEntry)

# Export formats

proc exportPrometheus*(o: Observability): string =
  ## Export metrics in Prometheus text format
  var lines: seq[string] = @[]
  var seenMetrics: Table[string, bool] = initTable[string, bool]()

  for metric in o.metricsBuffer:
    # Add HELP and TYPE for first occurrence
    if metric.name notin seenMetrics:
      seenMetrics[metric.name] = true
      if metric.name in o.metricDefinitions:
        let def = o.metricDefinitions[metric.name]
        lines.add(fmt"# HELP {metric.name} {def.help}")
        case def.kind
        of mkCounter:
          lines.add(fmt"# TYPE {metric.name} counter")
        of mkGauge:
          lines.add(fmt"# TYPE {metric.name} gauge")
        of mkHistogram:
          lines.add(fmt"# TYPE {metric.name} histogram")
        of mkSummary:
          lines.add(fmt"# TYPE {metric.name} summary")
      else:
        case metric.kind
        of mkCounter:
          lines.add(fmt"# TYPE {metric.name} counter")
        of mkGauge:
          lines.add(fmt"# TYPE {metric.name} gauge")
        of mkHistogram:
          lines.add(fmt"# TYPE {metric.name} histogram")
        of mkSummary:
          lines.add(fmt"# TYPE {metric.name} summary")

    # Format labels
    var labelStr = ""
    if metric.labels.len > 0:
      var labelParts: seq[string] = @[]
      for k, v in metric.labels.pairs:
        labelParts.add(k & "=\"" & v & "\"")
      labelStr = "{" & labelParts.join(",") & "}"

    lines.add(metric.name & labelStr & " " & $metric.value)

  lines.join("\n")

proc exportJson*(o: Observability): JsonNode =
  ## Export metrics as JSON
  var metricsArray = newJArray()

  for metric in o.metricsBuffer:
    var metricObj = %*{
      "name": metric.name,
      "kind": $metric.kind,
      "value": metric.value,
      "timestamp": metric.timestamp.toUnix()
    }

    if metric.labels.len > 0:
      var labelsObj = newJObject()
      for k, v in metric.labels.pairs:
        labelsObj[k] = %v
      metricObj["labels"] = labelsObj

    metricsArray.add(metricObj)

  result = %*{
    "metrics": metricsArray,
    "worker_id": o.workerId
  }

proc exportSpansJson*(o: Observability): JsonNode =
  ## Export traces as JSON (Jaeger-compatible format)
  var spansArray = newJArray()

  proc spanToJson(span: TraceSpan): JsonNode =
    var spanObj = %*{
      "traceID": span.traceId,
      "spanID": span.spanId,
      "operationName": span.operationName,
      "startTime": span.startTime.toUnix(),
      "status": $span.status
    }

    if span.parentSpanId.isSome:
      spanObj["parentSpanID"] = %span.parentSpanId.get

    if span.endTime.isSome:
      spanObj["endTime"] = %span.endTime.get.toUnix()
      spanObj["duration"] = %(span.endTime.get.toUnix() - span.startTime.toUnix())

    if span.tags.len > 0:
      var tagsObj = newJObject()
      for k, v in span.tags.pairs:
        tagsObj[k] = %v
      spanObj["tags"] = tagsObj

    if span.logs.len > 0:
      var logsArray = newJArray()
      for log in span.logs:
        var logObj = %*{"timestamp": log.timestamp.toUnix()}
        var fieldsObj = newJObject()
        for k, v in log.fields.pairs:
          fieldsObj[k] = %v
        logObj["fields"] = fieldsObj
        logsArray.add(logObj)
      spanObj["logs"] = logsArray

    spanObj

  for span in o.activeSpans.values:
    spansArray.add(spanToJson(span))

  for span in o.completedSpans:
    spansArray.add(spanToJson(span))

  %*{
    "spans": spansArray,
    "worker_id": o.workerId
  }

proc exportAuditJson*(o: Observability): JsonNode =
  ## Export audit log as JSON
  var entriesArray = newJArray()

  for entry in o.auditLog:
    var entryObj = %*{
      "entry_id": entry.entryId,
      "timestamp": entry.timestamp.toUnix(),
      "actor": entry.actor,
      "action": entry.action,
      "resource": entry.resource
    }

    if entry.inputDigest.len > 0:
      entryObj["input_digest"] = %entry.inputDigest

    if entry.outputDigest.len > 0:
      entryObj["output_digest"] = %entry.outputDigest

    if entry.metadata.len > 0:
      var metaObj = newJObject()
      for k, v in entry.metadata.pairs:
        metaObj[k] = %v
      entryObj["metadata"] = metaObj

    entriesArray.add(entryObj)

  %*{
    "audit_log": entriesArray,
    "worker_id": o.workerId
  }

# Flushing

proc shouldFlush*(o: Observability): bool =
  ## Check if buffer should be flushed
  getTime() - o.lastFlush > o.flushInterval or
    o.metricsBuffer.len >= o.maxBufferSize

proc flush*(o: Observability) =
  ## Flush metrics buffer (stub - would send to backend)
  o.lastFlush = getTime()
  # In real implementation, would send to metrics backend
  # For now, just clear old completed spans
  if o.completedSpans.len > o.maxBufferSize:
    o.completedSpans = o.completedSpans[o.completedSpans.len - o.maxBufferSize div 2 .. ^1]

proc clear*(o: Observability) =
  ## Clear all buffers
  o.metricsBuffer = @[]
  o.currentValues.clear()
  o.activeSpans.clear()
  o.completedSpans = @[]
  o.auditLog = @[]

# Statistics

proc getStats*(o: Observability): tuple[metrics, spans, audit: int] =
  ## Get observability statistics
  (o.metricsBuffer.len, o.activeSpans.len + o.completedSpans.len, o.auditLog.len)
