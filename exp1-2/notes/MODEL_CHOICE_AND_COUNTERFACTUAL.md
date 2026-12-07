# Model choice and the attention-variant counterfactual

Added on 12/05 as a companion to `RESULTS_SUMMARY.md` (unchanged). Figure: `figures/fig3_attention_variant_counterfactual.png`, script: `src/plot_counterfactual.py`, table: `results/attention_variant_counterfactual.csv`.

## Why these two models

- Same size class (1.7B and 1.5B parameters), both instruction-tuned, both fit in FP16 on a 16 GB T4 with room for long prompts.
- SmolLM2-1.7B is one of the few recent small open models that still uses full multi-head attention (32 query heads, 32 KV heads); most current small models (Qwen2.5, Llama 3.2, Gemma) use GQA. It is the natural MHA representative at this scale.
- Qwen2.5-1.5B is a standard GQA model (12 query heads, 2 KV heads) and is from the same family as the needle-test models (Qwen2.5-0.5B), so steps 1-2 and 3-5 share one model family.

(To confirm with Jingwen: the reason as she chose them.)

## Why a counterfactual

The measured ratio between the two models, 192 / 28 KiB per token = 6.9x, mixes three differences:

| | SmolLM2-1.7B | Qwen2.5-1.5B |
|---|---|---|
| Layers | 24 | 28 |
| KV heads | 32 | 2 |
| Head dim | 64 | 128 |

So the 6.9x cannot be attributed to MHA vs GQA alone. Since the cache formula matches all 30 measurements exactly, we hold Qwen2.5-1.5B's layers and head dim fixed and change only the number of KV heads:

| Variant (Qwen2.5-1.5B shape) | KV heads | KiB / token | GiB at 8K | GiB at 32K | Reduction vs MHA |
|---|---|---|---|---|---|
| as MHA (formula) | 12 | 168 | 1.31 | 5.25 | 1x |
| GQA (measured) | 2 | 28 | 0.22 | 0.88 | 6x |
| as MQA (formula) | 1 | 14 | 0.11 | 0.44 | 12x |

The reduction from the attention variant alone is the query-to-KV head ratio: 6x for GQA (12 / 2) and 12x for MQA (12 / 1).

## Caveats

- The MHA and MQA rows are formula values, not trained models: they show the memory cost, not the quality cost. GQA's quality relative to MHA and MQA comes from the literature (Ainslie et al., 2023).
- Sizes are KV payload only, batch 1, FP16; FP8 halves every row (GQA + FP8 = 14 KiB / token, the same as MQA in FP16).
