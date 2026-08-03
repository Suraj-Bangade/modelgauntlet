# Contributing

Use Python 3.11 or newer and `uv`:

```bash
uv sync --extra dev
uv run ruff check .
uv run pytest --cov=modelgauntlet --cov-fail-under=80
uv build
```

New benchmark packs require deterministic IDs, licence metadata, validation
tests, and an explanation of what capability they distinguish. Do not commit
API keys, private prompts, model outputs, or generated result directories.

Changes to normalized result fields should remain backward compatible or
include a schema migration and compatibility test.
