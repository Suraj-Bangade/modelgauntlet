# Scoring and comparability

ModelGauntlet reports three scorecards, not an opaque universal leaderboard
score:

- capability: objective and judged response-task quality;
- agent-system: verifier rewards from outcome-checked environment tasks;
- deployment: reliability, serving latency, and measured token throughput.

Legacy dimensions remain visible for compatibility:

- quality: points earned divided by objectively or subjectively graded points;
- reliability: successful matrix cells divided by attempted cells;
- efficiency: peer-relative tokens consumed per earned quality point;
- serving performance: peer-relative median end-to-end latency;
- agent effectiveness: verifier rewards on explicitly `agentic` categories.

Suites allocate a 100-point budget across those dimensions. A dimension with
missing telemetry receives `null`, not zero, and its points remain unavailable.
`points_earned`, `points_available`, coverage, and normalized score are all
reported so missing data cannot silently improve or damage a model. A profile is
publishable only at complete grading coverage. The combined normalized score is
withheld unless every weighted dimension is available and coverage is complete.

Quality points are fixed in benchmark YAML and weighted by each test's
`points`. Difficulty is descriptive and does not secretly multiply a score.
Failed objective executions receive zero earned points. Subjective tasks are
excluded until a recorded judge pass succeeds.

External benchmarks are first aggregated using their catalog policy
(`item_mean` or `category_macro`), then combined using the suite's explicit
benchmark weights. A benchmark with thousands of items therefore cannot
silently dominate a smaller benchmark.

Every normalized record has an explicit or inferred profile. Only deployment
records may populate the deployment scorecard, and only verifier-backed agent
records may populate the agent-system scorecard. Agent systems use a stable
`subject_id` (agent plus model) so two harness agents using one model cannot be
merged. The legacy dimensions remain cross-profile for historical compatibility
and must not be mistaken for the isolated scorecards.

Efficiency and serving scores are relative to the best measured candidate in
the same comparison:

```text
dimension score = 100 × best lower-is-better value / candidate value
```

They remain `null` for a model tested alone. Comparing historical runs combines
their stored records and recalculates these dimensions against the selected
peers; an isolated run never receives an artificial score of 100.

The report includes a `comparability_key`, derived from test IDs, repetitions,
prompt hashes, parameters, strict/native mode, benchmark release, harness
identity/version, and official-settings status. Scores from different runs must
not be compared unless keys and score budgets match.

Run manifests also include a runtime fingerprint covering ModelGauntlet/Python
versions, operating system, architecture, processor, CPU count, byte order, and
configured concurrency. If fingerprints differ, serving scores are blocked by
default because latency is not apples-to-apples. Quality-only comparison can be
requested explicitly.

Each model also receives a deployment fingerprint covering protocol, resolved
model name, endpoint URL, declared engine/version and hardware, capabilities,
default parameters, and pricing. Secret values are excluded or redacted.
Historical records with the same model ID must retain this fingerprint for
serving-score comparison.

Strict mode omits model-specific default parameters. Native mode permits them
and labels the result accordingly. Never mix strict and native scorecards.

`modelgauntlet analyze --profile <capability|agent_system|deployment>` computes
point/benchmark-weighted item-cluster bootstrap intervals, planned-versus-observed
coverage, corrected item-total discrimination, saturation, public-data exposure,
repeatability when repetitions exist, and paired bootstrap/exact-sign comparisons.
Multiple comparisons use Holm correction. Public exposure is reported separately;
the tool does not claim to detect contamination.
