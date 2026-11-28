# Steps 1–2 Findings and Limitations

## Memory accounting

For these full-attention models:

```text
KV bytes = 2 × layers × batch × cached_tokens × KV_heads × head_dim × element_bytes
```

All 30 primary sweep trials agree exactly with this formula for logical payload, unique backing storage and retained allocated-memory delta. This exact agreement is an observed result of the supplied run, not an assumption imposed on measurements.

At batch 1 and 8,192 tokens, SmolLM2 uses 1.500 GiB of FP16 cache and Qwen2.5 uses 0.21875 GiB. Peak prefill deltas are approximately 2.002 and 0.727 GiB respectively. Deleting non-cache forward outputs removes temporary or output allocations before taking the retained measurement; peak allocation captures additional memory during computation.

## Interpretation

- Cache grows linearly with sequence length and batch size within the tested settings.
- Query-head count is not substituted for KV-head count in the formula.
- The ratio of observed cache sizes is a property of the complete model configurations, including layers, KV heads and head dimension. It is not a controlled causal estimate of attention type alone.
- OOM boundaries are brackets between tested batch sizes. At Qwen2.5 T=2,048, the tested cap of 32 succeeded, so no OOM boundary was established there.
- The weight crossovers are outside both measured length ranges and configured model context limits. They should be described as extrapolated accounting, not runnable long-context results.
- FP8 halves theoretical raw payload when changing from two bytes to one byte per element. No FP8 cache implementation or quality measurement is included in Steps 1–2.

## Reproducibility

The executed notebook is preserved as `step1_2.ipynb`. Per-worker CSVs, metadata and logs are retained; aggregated outputs are in `cache_measurements.csv`, `cache_summary.csv`, `oom_boundaries.csv` and `report_table.csv`. The standalone plot script was extracted from the notebook and adapted to repository-relative paths. See `README.md` for commands.
