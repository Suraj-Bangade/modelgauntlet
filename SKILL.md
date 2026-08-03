# model-gauntlet agent skill

Use the `modelgauntlet` CLI as the source of truth for benchmark execution.

1. Inspect the user's comparison goal.
2. Validate and probe configured models.
3. Select capability, agent-system, or deployment as the comparison profile.
4. Select strict or native comparison mode and record that choice.
5. Use `objective`/`objective-smoke` for publishable capability evaluation,
   `agent-system` for outcome-verified agents, and local prompt suites only for
   diagnostics.
6. Run the applicable suite through the CLI.
7. Monitor machine-readable run output.
8. Resume or rerun failed cells only for core runs. Treat external harness runs
   as immutable and use `rerun --all` to create a replacement run.
9. Run `modelgauntlet analyze --profile <profile>` and report uncertainty,
   saturation, planned-versus-observed coverage, and public exposure.
10. Investigate anomalous results using stored artifacts.
11. Run optional judging as a separate, recorded step.
12. Explain objective and subjective coverage separately.

Never expose secrets, silently modify model parameters, change benchmark
answers, assume failed results, or judge outputs without recording the judge
model and process.

Use the accompanying `references/` documents for benchmark selection, judging,
failure investigation, and report interpretation.

When the user explicitly selects the current harness as judge:

1. Run `modelgauntlet judge <run-id> --judge agent:self [--pairwise]`.
2. Read only the emitted `agent-judge-tasks.jsonl`; do not inspect
   `.agent-judge-map.json`, candidate configuration, or benchmark answers.
3. Produce exactly one schema-conforming JSONL judgment per task.
4. Run `modelgauntlet judge-import <run-id> --responses <file> --harness
   <cursor|codex|claude-code>`, adding `--harness-model` and
   `--harness-version` only when known.
5. Confirm that the report labels the judge as self-reported `agent_harness`.

Never select `agent:self` silently. Do not bypass self-judge protection unless
the user explicitly requests and acknowledges the conflict.
