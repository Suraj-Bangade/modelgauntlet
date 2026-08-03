# Benchmark authoring

Local diagnostic tests declare a stable ID, category, difficulty from 1 to 5, point value,
prompt, and either deterministic assertions or a judge rubric. Prefer exact,
numeric, JSON, and tool-call assertions over model judging.

Supported deterministic assertions:

- `exact`, `contains`, `regex`, and `numeric`;
- `json_valid`, `json_equals`, and `json_path_equals`;
- `tool_called` and `tool_arguments_equals`.

Do not use string-presence checks as proof that generated code works. Sandboxed
code execution belongs in a maintained Inspect task; terminal/repository agents
belong in Harbor tasks with verifier rewards.

The `synthetic_context` fixture creates deterministic retrieval workloads with
a needle at the beginning, middle, or end of thousands of distractor records.
This avoids committing huge generated prompts while preserving prompt hashes.

Public benchmark packs must be listed in `benchmarks/LICENSES.yaml`. Changes to
prompts or parameters intentionally change the comparability key.

## External benchmark adapters

Register upstream evaluations in `benchmarks/catalog.yaml` with an adapter,
official task identifier, pinned harness version, source URL, license pointer,
score profile, exact release, primary verifier/scorer metric, metric range, and
any harness parameter that pins the release. Select that exact release from a
`purpose: benchmark` suite. ModelGauntlet invokes the upstream harness and
normalizes its item-level results; it does not vendor datasets, scorers, or
benchmark code.

Adapters return a versioned envelope containing adapter identity/version,
expected and observed records, artifacts, and normalized results. The registry
rejects incompatible protocol versions. Metric normalization never averages
unrelated named scores: the catalog-selected metric must be present, finite,
and inside its declared range.

Use `preset: full` with no limit for an official-settings result. `preset:
smoke` requires an actual harness limit. Unsupported generic Harbor limits and
splits are rejected. Partial external runs exit nonzero unless the operator
passes `--allow-partial`; they remain non-publishable either way.

## Private rotations

Keep private task definitions and data outside the repository. Point
`MODELGAUNTLET_PRIVATE_CATALOGS` at one or more catalog YAML files. Mark entries
`visibility: private` and `public_item_ids: false` to redact source/task metadata
from manifests and replace raw item IDs with stable hashes. Only metadata-only
benchmark cards and normalized scores are emitted.
