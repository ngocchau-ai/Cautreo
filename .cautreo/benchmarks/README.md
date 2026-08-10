# CAUTREO Baseline Benchmark

This file tracks baseline task measurements before optimization.
Each line is a JSON object representing one completed task.

## Measurement Protocol

- **codex_usage**: estimated input+output tokens consumed by the primary agent
- **turns**: number of agent turns to complete the task
- **files_read**: total files read during the task
- **files_changed**: total files modified
- **tests_passed / tests_failed**: test counts after the change
- **task_success**: boolean — did the task complete correctly?
- **review_score**: 0-10 quality assessment
- **wall_clock_seconds**: elapsed time
- **rework_required**: boolean — did the task need redo?

## Baseline Tasks (to be populated)

<!-- Run tasks below and record results as JSONL in baseline.jsonl -->
