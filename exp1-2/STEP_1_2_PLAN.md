# Steps 1–2: KV Cache Memory Measurement and Visualization

**Owner:** Jingwen Zhang  
**Status:** Planned; no experimental results reported yet  
**Scope:** Experiments 1–2 only

## Goal

Measure how KV cache memory grows with sequence length and batch size for one MHA model and one GQA model. Compare the measurements with the analytical formula, locate observed OOM boundaries, and produce two report-ready figures.

Completion means delivering **the formula, reproducible measurements, and an explanation of their differences**. This work does not include Needle-in-a-Haystack evaluation, FP8 cache implementation, or retrieval-quality experiments; those belong to Steps 3–4.

## 1. Proposed models and hardware

Confirm this pair with the team before running the full sweep.

| Setting | MHA model | GQA model |
| --- | --- | --- |
| Hugging Face ID | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `Qwen/Qwen2.5-1.5B-Instruct` |
| Approximate parameter count | 1.7B | 1.5B |
| Layers | 24 | 28 |
| Query heads | 32 | 12 |
| KV heads | 32 | 2 |
| Head dimension | 64 | 128 |
| Configured context limit | 8,192 | 32,768 |
| Weight and cache dtype | FP16 | FP16 |

- Target hardware: one NVIDIA T4, nominally 16 GB. Record actual total and available memory rather than assuming all 16 GB is usable.
- Load only one model at a time, entirely on the GPU, with no CPU offload or weight quantization.
- Use the same attention backend, preferably PyTorch SDPA, for both models. Record the backend and any fallback; do not silently change it between runs.
- Record exact model revision, GPU name, driver, Python, PyTorch, Transformers and CUDA versions, seed, and command line.
- Use a fresh dynamic cache for each run. Disable attention/hidden-state collection and autograd; use `eval()` and inference mode.
- Shared sequence-length comparison ends at 8,192 tokens. Longer Qwen-only runs are optional and must be labeled separately.

The two models differ in more than attention type. Compare each model with its own formula; do not attribute their entire memory difference to MHA versus GQA.

## 2. Formula and sanity checks

For a full-attention model with the same KV-head count and head dimension in every layer:

```text
KV bytes = 2 × L × B × T × H_kv × D_head × bytes_per_element
```

The factor 2 accounts for keys and values. `L` is the layer count, `B` the batch size, and `T` the cached token count. Read these values from the loaded model configuration and verify them against actual cache tensor shapes.

Use bytes internally and **GiB = bytes / 2^30** in figures. Label axes as GiB, not GB.

Expected FP16 payloads from the configurations above (theoretical, not measured):

| Model | Cache per token per sequence | Cache at B=1, T=8,192 |
| --- | ---: | ---: |
| SmolLM2-1.7B | 192 KiB | 1.500 GiB |
| Qwen2.5-1.5B | 28 KiB | 0.21875 GiB |

For the theoretical FP8 plot, replace 2 bytes per element with 1. This models raw cache payload only; it excludes scaling metadata, padding and temporary dequantization buffers. It does not establish actual runtime memory savings or speedup.

## 3. Step 1 — Implement `cache_size.py`

### A. Build a small smoke test first

- [ ] Load each model separately in FP16 on the target GPU.
- [ ] Run one short warm-up forward pass before taking measurements; release its outputs and cache afterward.
- [ ] Run B=1, T=512 with caching enabled.
- [ ] Confirm all layers return KV tensors with the expected dtype, sequence length, head count and device.
- [ ] Verify theoretical bytes against the sum of actual K/V tensor payloads.
- [ ] Save and review the first two result rows before launching the sweep.

Use synthetic valid token IDs for the memory-only experiment, generated deterministically. No meaningful answers or text-quality assessment is required. Count exact tokens rather than characters. Check that the installed model API supports the chosen forward-call arguments.

### B. Separate the three memory measurements

Record all three; do not call them interchangeable:

| Metric | Definition | Purpose |
| --- | --- | --- |
| Cache tensor payload | Sum `numel() × element_size()` across returned K and V tensors | Direct comparison with the formula |
| Retained allocated-memory delta | Allocated memory with only the returned cache retained minus the pre-forward baseline | Runtime allocation comparison |
| Peak allocated-memory delta | Maximum allocated memory during the forward pass minus baseline | Whole-prefill memory pressure |

Measurement sequence for each trial:

1. Start with the model and input tensors on GPU, with no cache from a previous trial.
2. Synchronize CUDA, collect garbage, release unused allocator blocks if needed, and record baseline allocated bytes. Reset peak-memory statistics after setup and cleanup.
3. Perform one prefill forward pass with `use_cache=True`, retaining the returned cache. Avoid producing full-sequence vocabulary logits where supported. Record whether the workload uses the backbone or last-position logits, and keep that choice fixed across both models.
4. Synchronize and record peak allocated bytes before any diagnostic GPU operations.
5. Inspect K/V tensor shapes and compute their payload without copying or converting them. Avoid double-counting aliased storage; report any difference between logical payload and backing storage.
6. Keep a reference to the cache, delete other outputs, collect garbage, synchronize, and record retained allocated bytes.
7. Save the row immediately. Release the cache and inputs before the next trial.

The baseline includes model weights and input tensors. Retained deltas may differ from logical payload because of backing storage or other retained allocations; peak deltas also include temporary computation buffers. Investigate discrepancies rather than forcing agreement. `memory_reserved()` is an optional diagnostic, not the cache-size measurement. `empty_cache()` does not free live tensors.

### C. Run the primary length sweep

| Variable | Values |
| --- | --- |
| Models | Both agreed models |
| Batch size | 1 |
| Sequence lengths | 512, 1,024, 2,048, 4,096, 8,192 |
| Repeats | 3 per successful setting |
| Precision | FP16 weights and FP16 cache |

- [ ] Run lengths in increasing order and save every trial.
- [ ] Use the median of successful repeats for plots; retain individual trial rows.
- [ ] If a setting OOMs, record it explicitly; do not replace it with zero or invent a measurement.
- [ ] Check that direct tensor payload follows the formula and increases linearly with `B × T`.
- [ ] Explain retained/peak allocation differences separately from formula correctness.

### D. Run a bounded OOM stress test

At T=2,048 and T=8,192, increase B through **1, 2, 4, 8, 16, 32**, stopping at the first OOM for each model/length pair. Reuse primary-sweep B=1 results where the protocol matches.

- Run stress-test settings in isolated subprocesses so an OOM does not contaminate later trials.
- Record the largest successful batch and first failing batch, not an exact universal capacity limit.
- If B=32 succeeds, report “no OOM observed within tested range”; do not expand indefinitely.
- Distinguish OOM from invalid context length, download failure, incompatible API/backend, and timeout.
- Include model, T, B, hardware, precision, backend, and failure stage in the OOM log.

An OOM is a boundary of the **complete configured prefill workload**, including weights, cache and temporary buffers. It is not proof that cache alone exhausted VRAM. These limits are specific to this hardware/software setup and forward path.

### E. Save structured outputs

Planned repository paths:

| File | Contents |
| --- | --- |
| `cache_size.py` | Measurement script with a single-trial mode and sweep/stress options |
| `results/environment.json` | Hardware, versions, model revisions and experiment settings |
| `results/cache_measurements.csv` | One row per trial, including failures |
| `results/cache_summary.csv` | Per-setting medians and formula comparison |
| `results/oom_boundaries.csv` | Largest successful / first failing tested batch |

Minimum measurement fields:

```text
model_id, revision, attention_type, layers, query_heads, kv_heads, head_dim,
dtype, attention_backend, batch_size, seq_len, repeat, status,
formula_bytes, cache_tensor_bytes, baseline_allocated_bytes,
retained_allocated_bytes, retained_delta_bytes, peak_allocated_bytes,
peak_delta_bytes, model_weight_bytes, error_type, error_message
```

Compute weight payload from unique model parameter storage, accounting for tied weights. Use the same convention in the crossover plot and state it in the caption. Keep tracebacks in logs if they are too long for CSV.

## 4. Step 2 — Implement `plot_curves.py`

### Figure 1: KV cache memory versus sequence length

- [ ] Plot B=1 theoretical FP16 cache lines for both models.
- [ ] Overlay measured cache tensor payloads and retained allocated-memory deltas with distinct markers; do not label peak memory as cache.
- [ ] Show tested/valid context ranges. Missing and OOM points must not appear as successful measurements.
- [ ] Add each model's weight-payload reference and mark its theoretical cache/weights crossover, if within the displayed range.
- [ ] If needed, use a second panel extending the formula curves to show crossovers outside the measured range. Label this region “theoretical extrapolation; not measured,” and distinguish any model context-limit boundary.
- [ ] Annotate relevant B=1 OOM points only if observed; summarize batch stress results in a separate table.

For FP16 cache, calculate the crossover using:

```text
T_cross = weight_payload_bytes / (2 × L × B × H_kv × D_head × 2)
```

Optional only after the required figures work: add a hypothetical Qwen curve using its query-head count as its KV-head count. Label it “hypothetical MHA cache, same other dimensions”; it is not a measured or converted model.

### Figure 2: Theoretical FP16 versus FP8 cache payload

- [ ] Plot both models at B=1 with 2-byte FP16 and 1-byte FP8 formulas.
- [ ] Label the entire figure as theoretical and use the same sequence-length units as Figure 1.
- [ ] Explain that FP8 raw payload is half of FP16 under this accounting.
- [ ] State that FP8 runtime behavior and retrieval quality are outside Steps 1–2.

Save both figures as PNG and vector PDF in `figures/`. Read all measured values from saved CSV files; do not hard-code experimental results in the plotting script. Figures must regenerate without loading a model or accessing a GPU.

## 5. Work sequence and review checkpoints

| Session | Tasks | Reviewable output |
| --- | --- | --- |
| 1 | Confirm models/GPU; implement formula and smoke measurement; validate cache shapes and cleanup | Environment record and B=1, T=512 rows for both models |
| 2 | Run primary sweep; inspect formula agreement; run bounded stress tests | Measurement/summary tables and OOM boundaries |
| 3 | Generate figures; write measurement-method and limitation notes; add reproduction commands | Two figures and completed handoff |

This is a task sequence, not a guaranteed runtime estimate. Review the smoke-test table before spending GPU time on the full matrix.

## 6. Acceptance checklist

- [ ] Model pair, revisions and GPU are recorded and agreed with the team.
- [ ] Formula inputs are verified from config and actual cache shapes.
- [ ] Both models have successful smoke-test results and all planned sweep settings have a recorded status.
- [ ] Direct cache payload, retained allocation delta and peak allocation delta are clearly distinguished.
- [ ] Formula-versus-payload discrepancies are resolved or explicitly documented; unexplained large errors are not accepted.
- [ ] Stress tests report observed boundaries or the tested upper bound without OOM.
- [ ] Figure 1 combines theory and measurements with clear units, ranges and weight references.
- [ ] Figure 2 is explicitly theoretical; no untested FP8 result is presented as measured.
- [ ] Cross-model and context-limit caveats appear in the figure captions or methods notes.
- [ ] Exact working install/run/plot commands are added to the repository after the first successful run.
- [ ] A short handoff explains the measurement method, observed trends, discrepancies and limitations using actual results.
- [ ] Results are reproducible from saved settings, scripts and CSVs; large model weights are excluded from Git.

## References

- [SmolLM2-1.7B-Instruct configuration](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/blob/main/config.json)
- [Qwen2.5-1.5B-Instruct configuration](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json)
- [PyTorch CUDA memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-memory-management)
- [Hugging Face cache strategies](https://huggingface.co/docs/transformers/en/kv_cache)

**First checkpoint:** share the two-model smoke-test table for review before running the full sweep.
