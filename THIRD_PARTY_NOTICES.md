# Third-party notices

ModelGauntlet is released under the [MIT License](LICENSE). This document
records the third-party projects that ModelGauntlet integrates with, invokes,
or references. It is an attribution and distribution guide; it does not
replace the license files shipped by those projects.

ModelGauntlet does not vendor the upstream benchmark datasets, scorers,
harnesses, model weights, or proprietary GPU tooling listed below. Users
install or obtain those components separately and are responsible for
complying with their applicable licenses and terms.

## ModelGauntlet-owned assets

The local diagnostic benchmark packs under `benchmarks/prompts/` are original
ModelGauntlet content and are released under MIT. Their metadata is recorded in
[benchmarks/LICENSES.yaml](benchmarks/LICENSES.yaml).

The ModelGauntlet source code, examples, schemas, suite definitions, and
documentation in this repository are covered by the repository
[MIT License](LICENSE), except where a file or notice states otherwise.

## Runtime dependencies

The following direct Python dependencies are declared in `pyproject.toml`.
They are installed as separate packages and retain their own licenses:

| Package | Purpose | License/source |
| --- | --- | --- |
| DuckDB | Parquet and analytical result materialization | [DuckDB](https://github.com/duckdb/duckdb) |
| HTTPX | Async HTTP provider requests | [HTTPX](https://github.com/encode/httpx) |
| Pydantic | Configuration and result validation | [Pydantic](https://github.com/pydantic/pydantic) |
| PyYAML | YAML configuration and benchmark loading | [PyYAML](https://github.com/yaml/pyyaml) |
| Typer | CLI construction | [Typer](https://github.com/fastapi/typer) |
| LiteLLM (optional) | Provider routing | [LiteLLM](https://github.com/BerriAI/litellm) |
| Inspect AI (optional) | Evaluation execution | [Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai) |
| Inspect Evals (optional) | Maintained evaluation tasks | [Inspect Evals](https://github.com/UKGovernmentBEIS/inspect_evals) |
| Harbor (optional) | Containerized agent evaluation | [Harbor](https://github.com/harbor-framework/harbor) |
| GuideLLM (optional) | Serving and load evaluation | [GuideLLM](https://github.com/vllm-project/guidellm) |

Transitive dependencies are resolved by the package manager and are not
repackaged as ModelGauntlet source. Their license metadata is available from
the installed distribution.

## External benchmark references

The benchmark catalog contains identifiers, releases, source URLs, and
aggregation metadata. It does not package the corresponding datasets or
implementations.

| Benchmark | Referenced source | Distribution boundary |
| --- | --- | --- |
| IFEval | [Inspect Evals IFEval](https://github.com/UKGovernmentBEIS/inspect_evals/tree/main/src/inspect_evals/ifeval) and [original evaluation](https://github.com/josejg/instruction_following_eval) | Install the pinned upstream implementation separately when required. |
| MMLU-Pro | [TIGER-AI-Lab/MMLU-Pro](https://github.com/TIGER-AI-Lab/MMLU-Pro) | Dataset and task code remain upstream-owned. |
| LiveBench | [LiveBench](https://github.com/LiveBench/LiveBench) | Releases and public/private availability are controlled upstream. |
| BFCL | [Berkeley Function-Calling Leaderboard](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-calling-leaderboard) | Dataset, categories, and scoring remain upstream-owned. |
| LiveCodeBench-Pro | [Inspect Evals LiveCodeBench-Pro](https://github.com/UKGovernmentBEIS/inspect_evals/tree/main/src/inspect_evals/livecodebench_pro) | Execution environment and task terms remain upstream-owned. |
| InfiniteBench | [OpenBMB/InfiniteBench](https://github.com/OpenBMB/InfiniteBench) | Long-context dataset and task releases remain upstream-owned. |
| Terminal-Bench 2.0 | [Terminal-Bench](https://github.com/harbor-framework/terminal-bench-2) | Container tasks, verifiers, and task data remain upstream-owned. |

The exact license for a benchmark can vary by release or dataset component.
The catalog uses `see-source` where ModelGauntlet does not assert a
redistribution license. Review the upstream license before mirroring,
redistributing, or publishing benchmark content.

## External engines and GPU tooling

ModelGauntlet invokes these tools when they are installed by the user:

- [Ollama](https://github.com/ollama/ollama)
- [vLLM](https://github.com/vllm-project/vllm)
- [SGLang](https://github.com/sgl-project/sglang)
- [NVIDIA DCGM](https://developer.nvidia.com/dcgm)
- [`nvidia-smi`](https://developer.nvidia.com/system-management-interface)

ModelGauntlet does not redistribute NVIDIA binaries, CUDA components, GPU
drivers, model weights, or container images. NVIDIA software is subject to
NVIDIA's own license and deployment terms.

## Naming and endorsement

Third-party names and logos belong to their respective owners. References in
ModelGauntlet documentation mean compatibility or integration, not endorsement,
certification, sponsorship, or affiliation.

## Maintainer checklist

When adding a new upstream benchmark or engine:

1. Record its exact release and source URL in the catalog or documentation.
2. Review the upstream license and data terms.
3. Do not copy upstream data or code unless redistribution is permitted.
4. Preserve required attribution and notices.
5. Update this file and add a validation test where appropriate.
