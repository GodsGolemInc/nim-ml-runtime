## Tests for observability module

import unittest
import std/[options, times, tables, json, strutils]
import ../src/nimml_runtime/observability

suite "Observability Creation":
  test "create default observability":
    let obs = newObservability()
    check obs.workerId == "default"
    let (metrics, spans, audit) = obs.getStats()
    check metrics == 0
    check spans == 0
    check audit == 0

  test "create with custom settings":
    let obs = newObservability(
      workerId = "worker-1",
      flushInterval = initDuration(seconds = 30),
      maxBufferSize = 5000
    )
    check obs.workerId == "worker-1"
    check obs.maxBufferSize == 5000

suite "Counter Metrics":
  test "increment counter":
    let obs = newObservability()
    obs.counter(MetricTasksSubmitted)
    obs.counter(MetricTasksSubmitted)
    obs.counter(MetricTasksSubmitted)

    let value = obs.getMetric(MetricTasksSubmitted)
    check value.isSome
    check value.get == 3.0

  test "increment counter with labels":
    let obs = newObservability()
    obs.counter(MetricTasksCompleted, labels = {"op": "matmul"}.toTable)
    obs.counter(MetricTasksCompleted, labels = {"op": "add"}.toTable)
    obs.counter(MetricTasksCompleted, labels = {"op": "matmul"}.toTable)

    let matmulValue = obs.getMetric(MetricTasksCompleted, {"op": "matmul"}.toTable)
    let addValue = obs.getMetric(MetricTasksCompleted, {"op": "add"}.toTable)

    check matmulValue.isSome
    check matmulValue.get == 2.0
    check addValue.isSome
    check addValue.get == 1.0

  test "increment counter with value":
    let obs = newObservability()
    obs.counter(MetricTensorTransferBytes, 1024.0)
    obs.counter(MetricTensorTransferBytes, 2048.0)

    let value = obs.getMetric(MetricTensorTransferBytes)
    check value.isSome
    check value.get == 3072.0

suite "Gauge Metrics":
  test "set gauge value":
    let obs = newObservability()
    obs.gauge(MetricWorkerLoad, 5.0)

    let value = obs.getMetric(MetricWorkerLoad)
    check value.isSome
    check value.get == 5.0

  test "update gauge value":
    let obs = newObservability()
    obs.gauge(MetricTensorStoreUsage, 1000.0)
    obs.gauge(MetricTensorStoreUsage, 2000.0)
    obs.gauge(MetricTensorStoreUsage, 1500.0)

    let value = obs.getMetric(MetricTensorStoreUsage)
    check value.isSome
    check value.get == 1500.0  # Last value wins

  test "gauge with labels":
    let obs = newObservability()
    obs.gauge(MetricWorkerMemory, 1000.0, {"device": "gpu:0"}.toTable)
    obs.gauge(MetricWorkerMemory, 2000.0, {"device": "gpu:1"}.toTable)

    let gpu0 = obs.getMetric(MetricWorkerMemory, {"device": "gpu:0"}.toTable)
    let gpu1 = obs.getMetric(MetricWorkerMemory, {"device": "gpu:1"}.toTable)

    check gpu0.isSome
    check gpu0.get == 1000.0
    check gpu1.isSome
    check gpu1.get == 2000.0

suite "Histogram Metrics":
  test "record histogram observation":
    let obs = newObservability()
    obs.defineHistogram(MetricTaskDuration, "Task duration in seconds")

    obs.histogram(MetricTaskDuration, 0.5)
    obs.histogram(MetricTaskDuration, 1.2)
    obs.histogram(MetricTaskDuration, 0.8)

    let metrics = obs.getAllMetrics()
    check metrics.len == 3
    check metrics[0].kind == mkHistogram

  test "histogram with labels":
    let obs = newObservability()
    obs.histogram(MetricCollectiveDuration, 1.5, {"kind": "allreduce"}.toTable)

    let metrics = obs.getAllMetrics()
    check metrics.len == 1
    check "kind" in metrics[0].labels
    check metrics[0].labels["kind"] == "allreduce"

suite "Metric Definitions":
  test "define counter metric":
    let obs = newObservability()
    obs.defineMetric(MetricTasksSubmitted, mkCounter, "Total tasks submitted")

    check MetricTasksSubmitted in obs.metricDefinitions
    check obs.metricDefinitions[MetricTasksSubmitted].kind == mkCounter

  test "define metric with labels":
    let obs = newObservability()
    obs.defineMetric(MetricTasksCompleted, mkCounter, "Tasks completed", @["op", "worker"])

    let def = obs.metricDefinitions[MetricTasksCompleted]
    check def.labelNames.len == 2
    check "op" in def.labelNames

suite "Trace Spans":
  test "start span":
    let obs = newObservability()
    let span = obs.startSpan("process_data")

    check span.operationName == "process_data"
    check span.status == ssActive
    check span.spanId.len > 0
    check span.traceId.len > 0

  test "end span":
    let obs = newObservability()
    let span = obs.startSpan("process_data")

    obs.endSpan(span.spanId)

    check span.spanId notin obs.activeSpans
    check obs.getCompletedSpans().len == 1

  test "span with parent":
    let obs = newObservability()
    let parentSpan = obs.startSpan("parent_op")
    let childSpan = obs.startSpan("child_op", some(parentSpan.spanId), parentSpan.traceId)

    check childSpan.parentSpanId.isSome
    check childSpan.parentSpanId.get == parentSpan.spanId
    check childSpan.traceId == parentSpan.traceId

  test "tag span":
    let obs = newObservability()
    let span = obs.startSpan("process_data")

    obs.tagSpan(span.spanId, "batch_size", "32")
    obs.tagSpan(span.spanId, "model", "resnet50")

    let updated = obs.getSpan(span.spanId)
    check updated.isSome
    check updated.get.tags["batch_size"] == "32"
    check updated.get.tags["model"] == "resnet50"

  test "log to span":
    let obs = newObservability()
    let span = obs.startSpan("process_data")

    obs.logToSpan(span.spanId, {"event": "start_processing", "items": "100"}.toTable)
    obs.logToSpan(span.spanId, {"event": "end_processing", "items": "100"}.toTable)

    let updated = obs.getSpan(span.spanId)
    check updated.isSome
    check updated.get.logs.len == 2

  test "end span with failure":
    let obs = newObservability()
    let span = obs.startSpan("failing_op")

    obs.endSpan(span.spanId, ssFailed)

    let completed = obs.getCompletedSpans()
    check completed.len == 1
    check completed[0].status == ssFailed

  test "get active spans":
    let obs = newObservability()
    discard obs.startSpan("span1")
    discard obs.startSpan("span2")
    let span3 = obs.startSpan("span3")
    obs.endSpan(span3.spanId)

    check obs.getActiveSpans().len == 2
    check obs.getCompletedSpans().len == 1

suite "Audit Logging":
  test "record audit entry":
    let obs = newObservability()
    obs.audit("worker-1", "task_complete", "task:123")

    let log = obs.getAuditLog()
    check log.len == 1
    check log[0].actor == "worker-1"
    check log[0].action == "task_complete"
    check log[0].resource == "task:123"

  test "audit with digests":
    let obs = newObservability()
    obs.audit("worker-1", "transform", "tensor:abc",
              inputDigest = "sha256:input123",
              outputDigest = "sha256:output456")

    let log = obs.getAuditLog()
    check log[0].inputDigest == "sha256:input123"
    check log[0].outputDigest == "sha256:output456"

  test "audit with metadata":
    let obs = newObservability()
    obs.audit("worker-1", "task_complete", "task:123",
              metadata = {"duration_ms": "1500", "status": "success"}.toTable)

    let log = obs.getAuditLog()
    check log[0].metadata["duration_ms"] == "1500"
    check log[0].metadata["status"] == "success"

  test "filter audit by actor":
    let obs = newObservability()
    obs.audit("worker-1", "action1", "resource1")
    obs.audit("worker-2", "action2", "resource2")
    obs.audit("worker-1", "action3", "resource3")

    let filtered = obs.getAuditLog(actor = some("worker-1"))
    check filtered.len == 2
    for entry in filtered:
      check entry.actor == "worker-1"

  test "filter audit by action":
    let obs = newObservability()
    obs.audit("worker-1", "task_start", "task:1")
    obs.audit("worker-1", "task_complete", "task:1")
    obs.audit("worker-2", "task_start", "task:2")

    let filtered = obs.getAuditLog(action = some("task_start"))
    check filtered.len == 2
    for entry in filtered:
      check entry.action == "task_start"

  test "get audit entry by id":
    let obs = newObservability()
    obs.audit("worker-1", "action1", "resource1")

    let log = obs.getAuditLog()
    let entry = obs.getAuditEntry(log[0].entryId)

    check entry.isSome
    check entry.get.action == "action1"

suite "Prometheus Export":
  test "export counter to prometheus format":
    let obs = newObservability()
    obs.defineMetric(MetricTasksSubmitted, mkCounter, "Total tasks submitted")
    obs.counter(MetricTasksSubmitted)
    obs.counter(MetricTasksSubmitted)

    let output = obs.exportPrometheus()
    check "# TYPE ml_tasks_submitted_total counter" in output
    check "ml_tasks_submitted_total 2" in output

  test "export gauge to prometheus format":
    let obs = newObservability()
    obs.gauge(MetricWorkerLoad, 5.0)

    let output = obs.exportPrometheus()
    check "# TYPE ml_worker_load_tasks gauge" in output
    check "ml_worker_load_tasks 5" in output

  test "export metric with labels":
    let obs = newObservability()
    obs.counter(MetricTasksCompleted, labels = {"op": "matmul", "worker": "w1"}.toTable)

    let output = obs.exportPrometheus()
    check "op=\"matmul\"" in output
    check "worker=\"w1\"" in output

suite "JSON Export":
  test "export metrics to json":
    let obs = newObservability()
    obs.counter(MetricTasksSubmitted)
    obs.gauge(MetricWorkerLoad, 5.0)

    let output = obs.exportJson()
    check output.hasKey("metrics")
    check output["metrics"].len == 2
    check output["worker_id"].getStr() == "default"

  test "export spans to json":
    let obs = newObservability()
    let span = obs.startSpan("test_op")
    obs.tagSpan(span.spanId, "key", "value")
    obs.endSpan(span.spanId)

    let output = obs.exportSpansJson()
    check output.hasKey("spans")
    check output["spans"].len == 1
    check output["spans"][0]["operationName"].getStr() == "test_op"

  test "export audit to json":
    let obs = newObservability()
    obs.audit("worker-1", "action1", "resource1")

    let output = obs.exportAuditJson()
    check output.hasKey("audit_log")
    check output["audit_log"].len == 1
    check output["audit_log"][0]["actor"].getStr() == "worker-1"

suite "Buffer Management":
  test "should flush when buffer full":
    let obs = newObservability(maxBufferSize = 2)
    obs.counter(MetricTasksSubmitted)
    obs.counter(MetricTasksSubmitted)
    # Buffer at capacity should want to flush
    check obs.shouldFlush()

  test "clear buffers":
    let obs = newObservability()
    obs.counter(MetricTasksSubmitted)
    discard obs.startSpan("test")
    obs.audit("worker-1", "action", "resource")

    let (metrics1, spans1, audit1) = obs.getStats()
    check metrics1 > 0
    check spans1 > 0
    check audit1 > 0

    obs.clear()

    let (metrics2, spans2, audit2) = obs.getStats()
    check metrics2 == 0
    check spans2 == 0
    check audit2 == 0

  test "get recent metrics":
    let obs = newObservability()
    let beforeTime = getTime()

    obs.counter(MetricTasksSubmitted)

    let recent = obs.getRecentMetrics(beforeTime)
    check recent.len == 1

suite "Statistics":
  test "get stats":
    let obs = newObservability()
    obs.counter(MetricTasksSubmitted)
    obs.counter(MetricTasksCompleted)
    discard obs.startSpan("span1")
    obs.audit("worker-1", "action", "resource")

    let (metrics, spans, audit) = obs.getStats()
    check metrics == 2
    check spans == 1
    check audit == 1
