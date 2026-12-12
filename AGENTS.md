# Engineering rules

Read the relevant code, tests and consumers before changing a contract. Verify SDK behavior against the installed source and official documentation.

## Keep the library small

- Require a concrete consumer, documented contract or reproduced failure for each abstraction, dependency, option and defensive check. Prefer the standard library and public SDK APIs. Explain unavoidable private dependencies at the call site and test the behavior they enable.
- Validate external inputs once. Trust internal types. Keep application schemas, provider routing and capture policy in consumers.
- Export only tested, reusable behavior through explicit `__all__` lists. Check downstream impact before breaking a contract. Remove obsolete code, tests and docs together. Add compatibility shims only on explicit request.
- Keep source and tests strict under mypy. Preserve `py.typed`. Use the simplest precise types that work at runtime. Narrow unknown SDK data at the boundary. Justify narrow exceptions to lint or typing rules.

## Protect applications and telemetry

- Keep one process owner. Release only owned hooks. Isolate concurrent traces, preserve parentage and end every started observation once, including on error, cancellation and interrupted tools. Avoid duplicate generation exporters.
- Keep observation failures from changing application results. Preserve cancellation and original exceptions. Log actionable operations, safe identifiers, durations and exception types without payloads, secrets or tracebacks. Leave root logging to the application. Check the actual exported data when changing redaction.

## Verify the change

- Reproduce defects with a failing test first. Prefer real SDKs, in-memory exporters and mocked network I/O. Assert outcomes and wire contracts. Avoid tests of source text, prose or incidental call sequences.
- Keep prose unwrapped, one paragraph per source line. Document public defaults, side effects and failure semantics. Explain only non-obvious decisions in comments.
- Review the entire diff before handoff. Justify each added layer, remove duplication and delete anything your change made unnecessary. Use existing checks for objective rules.
- Run `task install` for setup and `task format check test` after code or test changes. For packaging changes run `uv build` and `uv run twine check --strict dist/*`. Verify examples. Use dedicated disposable projects for live tests.
- Work on a feature branch. Never push directly to main. When publication is requested, squash related changes and open a PR.
