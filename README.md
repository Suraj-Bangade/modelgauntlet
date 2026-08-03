# ModelGauntlet

**Run every model through the same gauntlet.**

ModelGauntlet is an open-source, protocol-oriented benchmark runner for
commercial, self-hosted, and routed models. It keeps quality, reliability,
efficiency, serving performance, and agent effectiveness as separate signals.

## Quick start

```bash
uv sync
cp configs/models.example.yaml configs/models.yaml
uv run modelgauntlet models validate
uv run modelgauntlet models probe
uv run modelgauntlet run --models local-openai-compatible --suite core
uv run modelgauntlet report <run-id>
```

`mg` is a short alias for `modelgauntlet`.

`core`, `comprehensive`, and `stress` are explicitly diagnostic regression
suites. They are useful for endpoint checks, but their scores are not published
as broad model-quality claims.

Research suites use maintained upstream harnesses without copying their datasets
or implementations into this repository:

```bash
uv sync --extra inspect
uv run modelgauntlet run --models candidate --suite objective-smoke
uv run modelgauntlet run --models candidate --suite objective --allow-privileged
uv run modelgauntlet analyze <run-id> --profile capability
```

The objective catalog currently references IFEval, MMLU-Pro, LiveBench, BFCL,
LiveCodeBench-Pro, and InfiniteBench through pinned Inspect Evals releases.
`agent-system` invokes Terminal-Bench 2.0 through Harbor and its containerized
verifiers. LiveCodeBench-Pro uses a privileged judge container, so full runs
require explicit `--allow-privileged` consent after upstream code review.

## Supported protocols

`openai`, `anthropic`, `openai_compatible`, `ollama`, `openwebui`,
`custom_http`, and optional `litellm` adapters are represented in the model
configuration. Open WebUI and direct model endpoints should be configured as
separate model IDs so proxy and routing overhead stays visible.

API keys are referenced through environment variables only:

```yaml
api_key_env: OPENAI_API_KEY
```

Unknown telemetry is stored as `null`, never as zero. Raw responses are kept
under `results/<run-id>/raw-artifacts/`; normalized records are JSONL and can
also materialized automatically as Parquet and a queryable DuckDB database.

## CLI

```text
modelgauntlet init
modelgauntlet models list|validate|probe
modelgauntlet suites list|validate
modelgauntlet run --models a,b --suite core
modelgauntlet run --models local-a,local-b --suite stress --dcgm
modelgauntlet run --models candidate --suite objective-smoke [--allow-partial]
modelgauntlet resume <run-id> --suite core
modelgauntlet rerun <run-id> --suite core --failed-only
modelgauntlet rerun <external-run-id> --all
modelgauntlet judge <run-id> --judge local-judge
modelgauntlet judge <run-id> --judge agent:self
modelgauntlet judge-import <run-id> --responses judgments.jsonl --harness cursor
modelgauntlet compare <run-a> <run-b>
modelgauntlet analyze <run-id> --profile capability
modelgauntlet report <run-id> --formats html,markdown,json,csv
modelgauntlet doctor
```

Each report separates capability, agent-system, and deployment scorecards.
Missing profiles are `null`; ModelGauntlet withholds the combined headline when
coverage is incomplete. Comparisons are rejected when benchmark releases,
harness versions, prompt/parameter fingerprints, strict/native modes, or point
budgets differ. See
[docs/scoring.md](docs/scoring.md).

External harness runs are immutable audit units: they cannot resume in place,
and `rerun --all` creates a new run. Partial runs return a nonzero exit status
unless `--allow-partial` is explicit; their scorecards remain non-publishable.

Independent single-model runs retain absolute quality and reliability scores.
`compare` combines compatible historical records and recalculates peer-relative
efficiency and serving scores. Runtime fingerprints prevent accidental
performance comparisons across changed client environments; use
`--allow-environment-drift` to compare quality while suppressing serving scores.

The current Cursor, Codex, or Claude Code harness may judge explicitly through
`agent:self`. ModelGauntlet exports blinded tasks and imports schema-validated
judgments with self-reported harness metadata. This mode is never automatic.

## Optional engines

Promptfoo, Inspect AI, Harbor, GuideLLM, and NVIDIA DCGM are integration boundaries,
not hard dependencies. `modelgauntlet doctor` detects installed executables;
the core runner remains usable without external services.

```bash
uv sync --extra inspect
uv sync --extra harbor  # Python 3.12+ and Docker required
uv sync --extra guidellm
uv sync --extra litellm
```

Generated model code is never executed by the diagnostic core runner.
Execution-scored coding uses Inspect sandboxes; outcome-verified terminal agents
use Harbor containers. The run stores item-level normalized records and upstream
artifact paths.

Private rotating evaluations are loaded from external catalog files through
`MODELGAUNTLET_PRIVATE_CATALOGS`. Private task content is never packaged;
catalogs can pseudonymize item IDs, and reports emit a metadata-only benchmark
card.

LiveBench intentionally has dependencies that conflict with the shared Inspect
environment. Install the pinned Inspect Evals `packages/livebench` environment
as documented upstream and set `MODELGAUNTLET_LIVEBENCH_INSPECT` to its
`bin/inspect` executable. ModelGauntlet verifies the pinned `inspect-evals`
version inside that environment before running it.

## Development

```bash
uv sync --extra dev
uv run ruff check .
uv run pytest --cov=modelgauntlet --cov-fail-under=80
uv build
```

## License

MIT. See [LICENSE](LICENSE).
