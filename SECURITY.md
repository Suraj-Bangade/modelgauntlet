# Security policy

Report vulnerabilities privately through the repository's security advisory
feature.

Model outputs and provider responses are untrusted. ModelGauntlet does not
execute generated code in the core prompt runner. Use Inspect AI with an
isolated Docker or Kubernetes sandbox for executable coding and agent tasks.

Configuration accepts environment-variable names for secrets. Never place raw
credentials in model YAML, custom request templates, benchmark prompts, or
committed result artifacts.
