# KV Cache Attention

Experiments on KV cache memory scaling for MHA and GQA models, with a planned long-context retrieval and FP8-cache extension.

**Current handoff:** Steps 1–2 are implemented and include measured T4 results. Steps 3–4 are placeholders awaiting the assigned teammate's implementation. No FP8 runtime measurements or retrieval-quality results are included.

## Models and environment

| Setting | MHA | GQA |
| --- | --- | --- |
| Model | HuggingFaceTB/SmolLM2-1.7B-Instruct | Qwen/Qwen2.5-1.5B-Instruct |
| Layers | 24 | 28 |
| Query / KV heads | 32 / 32 | 12 / 2 |
| Head dimension | 64 | 128 |
| Configured context limit | 8,192 | 32,768 |

Measured environment: Tesla T4, Python 3.13.16, PyTorch 2.14.1+cu130, Transformers 4.57.1, FP16 weights/cache, SDPA. Exact model revisions and per-run metadata are in `results/*.metadata.json`; GPU details are in `results/environment.json`.

## Results

The primary sweep covers batch size 1 and lengths 512, 1,024, 2,048, 4,096 and 8,192, with three repeats each. All 30 trials succeeded. Formula, logical KV payload, unique backing storage and retained allocated-memory delta agree exactly in these runs.

| Model | FP16 cache at 8,192 tokens | Peak prefill allocated-memory delta |
| --- | ---: | ---: |
| SmolLM2 | 1.500 GiB | 2.002 GiB |
| Qwen2.5 | 0.21875 GiB | 0.727 GiB |

The peak delta includes temporary computation buffers; it is not cache size. These are backbone-prefill measurements without vocabulary logits.

| Model | Tokens | Largest successful tested batch | First tested OOM batch |
| --- | ---: | ---: | ---: |
| SmolLM2 | 2,048 | 16 | 32 |
| SmolLM2 | 8,192 | 4 | 8 |
| Qwen2.5 | 2,048 | 32 | Not observed through 32 |
| Qwen2.5 | 8,192 | 8 | 16 |

OOM brackets describe the whole tested workload, not cache-only capacity or exact maximum batch size. The models differ in multiple architectural dimensions, so the entire cross-model difference cannot be attributed to MHA versus GQA alone.

## Figures

![Measured cache scaling and theoretical weight crossover](figures/fig1_cache_vs_length.png)

The weight crossovers are mathematical extrapolations: approximately 17,409 tokens for SmolLM2 and 107,681 for Qwen2.5, both beyond their configured context limits. They are not experimentally demonstrated operating points. Weight references use unique parameter storage of the loaded backbone.

![Theoretical FP16 and FP8 cache payload](figures/fig2_fp16_vs_fp8.png)

FP8 lines represent raw one-byte payload only, excluding metadata and temporary buffers. They do not establish measured memory savings, speedup or retained answer quality.

## Reproduce the figures without a GPU

From the repository root:

```bash
python -m pip install numpy pandas matplotlib
python src/plot_curves.py
```

This regenerates the two PNG/PDF figures and `results/report_table.csv` from the saved data. It does not load a model or rerun GPU measurements. Optional arguments: `--results-dir PATH --figures-dir PATH`.

## Run GPU measurements

Use a CUDA-enabled PyTorch environment. Install the experiment dependencies without replacing your working CUDA PyTorch build:

```bash
python -m pip install "transformers==4.57.1" "accelerate>=1.0,<2" numpy pandas matplotlib
python src/cache_size.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --mode smoke --output results/new_smollm2_smoke.csv
python src/cache_size.py --model Qwen/Qwen2.5-1.5B-Instruct --mode smoke --output results/new_qwen2_5_smoke.csv
```

For a full length sweep, use `--mode sweep`. For bounded batch stress, use `--mode stress --length 2048` or `--length 8192`. Use new output filenames: the measurement script appends rows. Each command runs one model in one process; a stress process exits at its first OOM.

## Colab notebook

`step1_2.ipynb` is the uploaded executed notebook, preserved unchanged except for its filename. It contains the run orchestration, aggregation, plotting code and original cell outputs. Upload it to Colab and select a GPU runtime to repeat the experiments. Its original working directory is `/content/kv_cache_project`; it creates its own script there rather than using `src/`. `RUN_FULL=True` in this executed snapshot; change it to `False` to run only the initial smoke tests.

For repository figure regeneration, use `src/plot_curves.py`. For collecting and aggregating a new full experiment, follow the notebook. Existing outputs are evidence of the supplied run, not a new run performed while packaging.

## Handoff files

- `TEAM_PLAN.md`: four-step division of work and current status.
- `STEP_1_2_PLAN.md`: original Steps 1–2 plan; its paths describe the pre-packaging layout. Measurement and plotting scripts now live in `src/`, and worker logs in `results/logs/`.
- `results/`: raw trials, medians, OOM brackets, metadata and logs.
- `notes/`: measurement conventions and result interpretation.
- `report/`: report-writing guidance; no final paper is included.
- `src/needle.py`, `src/fp8_cache.py`: explicitly nonfunctional placeholders for Steps 3–4.
