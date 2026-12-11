# ADR 0005 — Release packaging, deterministic benchmarks and SPA delivery

- Status: Accepted
- Date: 2026-12-11
- Context: Phase 5 release readiness.

## Decision

1. **Wheel contains the built SPA.** Hatch `force-include` copies `frontend/dist` to
   `doflow/web_dist` in the wheel and keeps it in the sdist. `doflow.server.app` prefers the
   packaged directory and falls back to the repository copy during development. Therefore
   `pip install doflow && doflow serve` serves the full workbench at `http://127.0.0.1:8001`
   without a separate frontend process.
2. **Benchmarks ship as a package.** `benchmarks/` is a first-class wheel package so the installed
   `doflow bench` command can import the same metrics and datasets used by the paper. The module
   never downloads data; all SEMs are generated from fixed seeds and carry analytic truth.
3. **No fabricated LLM results.** Offline runs write an explicit `Not executed (offline mode)` row
   to `paper/tables/llm.tex`. LLM rows are emitted only from completed real calls. JSONL records
   are append-only and keyed by `provider:model|dataset|seed`, so `--resume` skips completed work
   after rate limits or interruptions.
4. **Paper tables are generated artefacts.** `doflow bench --mode offline` writes `results.json`,
   `summary.md` and four booktabs tables. `paper/main.tex` references them with `\input` so the
   paper cannot silently diverge from the executed benchmark.
5. **Frontend bundle is split.** ECharts is imported through `echarts/core` with explicit chart,
   component and renderer registration; Vite `manualChunks` isolates ECharts and XYFlow. This
   reduced the static JS gzip size from 547.92 kB to 376.17 kB while keeping E2E green.

## Consequences

- A release must run `npm run build` before `uv build`; otherwise the wheel lacks a SPA.
- LaTeX tables are refreshed in the source checkout, but an installed wheel writes them under the
  benchmark output directory to avoid mutating `site-packages`.
- CI validates wheel construction and a quick offline benchmark on every push.
