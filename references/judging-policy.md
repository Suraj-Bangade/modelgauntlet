# Judging policy

Prefer executable and deterministic assertions. Use rubric or pairwise judges
only for subjective work, hide candidate names, randomize order, record the
judge model and tokens separately, and never treat disabled subjective judging
as an automatic failure.

`agent:self` is an explicit convenience mode. Its tasks must remain blinded,
its identity is self-reported, and its scores must be labelled separately from
reproducible API judging. Unknown harness model/version values remain `null`.
