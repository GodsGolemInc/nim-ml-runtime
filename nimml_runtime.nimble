# Package

version       = "0.0.4"
author        = "jasagiri"
description   = "ML Runtime - tensor management, scheduling, and observability"
license       = "MIT"
srcDir        = "src"

# Dependencies

requires "nim >= 2.0.0"
requires "nimml_core >= 0.0.4"

# Tasks
task test, "Run tests":
  exec "nim c -r --path:../nim-ml-core/src tests/test_tensor_store.nim"
  exec "nim c -r --path:../nim-ml-core/src tests/test_scheduler.nim"
  exec "nim c -r tests/test_observability.nim"
  exec "nim c -r --path:../nim-ml-core/src tests/test_collectives.nim"
