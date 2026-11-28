# Report Integration

The final paper is not included in this package. Steps 1–2 provide the following material for the team report:

1. Methods: formula, configuration-derived dimensions, FP16/SDPA backbone-prefill setup, warm-up and three-repeat length sweep.
2. Memory accounting: distinguish logical payload, retained allocations and peak prefill allocations.
3. Results: `results/report_table.csv` and `results/oom_boundaries.csv`.
4. Figures: vector PDFs in `figures/`; PNG previews are also included.
5. Limitations: cross-model confounding, mathematical crossovers outside context limits, backbone-only workload, coarse OOM brackets and theoretical-only FP8 payload.

Add Steps 3–4 results only after they have been implemented and measured. The notes in this handoff summarize supplied data; authors should verify their interpretation and write the final report in accordance with course requirements.
