# `palmfuture labs` Evaluation Benchmark Standard v1.0

`eval/palmfuture_eval.py` is the canonical, reproducible, paired quantization evaluation harness for S4X model releases. Every published checkpoint is compared **apples-to-apples** against its exact unquantized `BF16` reference on the **same GPU, same PyTorch/Transformers build, same KV cache precision (`bfloat16`), and identical tokenized inputs** with locked SHA-256 dataset fingerprints.

## Standard Benchmark Matrix (Full Official Splits — Zero Mini-Probes)

| Suite | Dataset & Split | License | Sample Size | Metrics & Statistical Reporting |
|---|---|---|---:|---|
| **1. Standard Perplexity** | `Salesforce/wikitext` (`wikitext-2-raw-v1`, `test`, `2048`-tok chunks) | CC-BY-SA-3.0 | Full test split (`~280K+` tok) | PPL, KL vs BF16, `exp(-KL)%`, Prob Overlap %, JSD, Top-1 (all / `p>=0.5` / `p>=0.8`), Top-5 + **95% bootstrap CI** |
| **2. Multi-Domain Logit Fidelity** | EN (`wikitext-2` test) + Code (`flytech/python-codes-25k`, ungated) + Thai (`wikimedia/wikipedia` `20231101.th`, held-out `idx >= 5000`) | CC-BY-SA-3.0 / MIT | **`65,536` tokens** (`32K/16K/16K`) | Per-domain & overall PPL, Paired `ΔNLL`, KL, JSD, Top-1 (all / `p>=0.5` + share / `p>=0.8`), BF16 Top-1 in Top-5 + **95% bootstrap CI** (`a16`, `a8_b128`, `a8_tok`) |
| **3. Science Reasoning** | `allenai/ai2_arc` (`ARC-Challenge`, `test`, 0-shot) | CC-BY-SA-4.0 | **Full `1,172` items** | Length-normalized `acc_norm` ± SE, Wilson 95% CI, **paired McNemar exact p-value** vs BF16 |
| **4. Commonsense** | `allenai/winogrande` (`winogrande_xl`, `validation`, 0-shot) | CC-BY (dataset; Apache-2.0 codebase) | **Full `1,267` items** | Exact continuation `acc` ± SE, Wilson 95% CI, **paired McNemar exact p-value** vs BF16 |
| **5. Thai Reading Comp.** | `facebook/belebele` (`tha_Thai`, `test`, 0-shot) | CC-BY-SA-4.0 | **Full `900` items** | `acc` ± SE, Wilson 95% CI, **paired McNemar exact p-value** vs BF16 |
| **6. Broad Knowledge** | `cais/mmlu` (`all`, `test`, 57 subjects, 0-shot) | MIT | **Full `14,042` items** | Overall + STEM / Humanities / Social / Other `acc` ± SE, Wilson 95% CI, **paired McNemar exact p-value** |
| **7. Code Generation** | `openai/openai_humaneval` (`test`, greedy) | MIT | **Full `164` problems** | Isolated-subprocess Python unit-test **`pass@1`**, Wilson 95% CI, **paired McNemar exact p-value** |
| **8. Math Reasoning** | `openai/gsm8k` (`main`, `test`, greedy 0-shot CoT) | MIT | **Full `1,319` problems** | Exact numeric match (`####`), Wilson 95% CI, **paired McNemar exact p-value** |

## Integrity & Anti-Contamination Rules

1. **Zero Calibration Overlap:** Calibration corpora are kept strictly disjoint from all evaluation splits (`wikitext-2` test, held-out `wikipedia.th` indices `>= 5000`, and held-out code/QA splits); exact SHA-256 hashes of tokenized inputs are recorded in every output JSON.
2. **Paired Significance Testing:** Item-level binary outcomes are saved from the exact `BF16` run so quantized runs report exact regression count (`b`), improvement count (`c`), and two-sided exact McNemar `p_value` alongside retention percentage.
3. **No Cross-Engine or Cross-KV Comparisons:** All quantized vs BF16 deltas are computed strictly within the same harness and `BF16` KV cache.

## Quickstart

```bash
# 0. Run deterministic unit tests (zero third-party dependencies; runs PyTorch KV checks when torch is installed)
make test-eval

# 1. Run BF16 reference (caches top-1024 exact FP32 logits + item outcomes)
python3 eval/palmfuture_eval.py \
  --model meta-models/Muse-Glimmer-1.5-30B \
  --variant-label bf16_ref \
  --is-reference \
  --ref-cache ./ref_cache \
  --output ./results_bf16.json
```
