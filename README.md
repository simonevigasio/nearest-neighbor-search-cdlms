# Prompt recovery from ELF-B's generated hidden rows at full vs. narrow input-noise rank

**Question.** Given a single observation of the generated hidden rows of ELF-B (the first
conditional denoising call, t = 0), can a nearest-centroid classifier identify the exact source
prompt among prompts that differ by one token?

**Hypothesis under test (not assumed).** A random ELF-B whose generated-row noise reaches the
backbone at full rank r = d = 768 gives *lower* nearest-centroid accuracy than a matched random
ELF-B with r = 128.

Measured results are in [`RESULTS.md`](RESULTS.md). The AAU runbook is in
[`hpc/aau/README.md`](hpc/aau/README.md).

## Model conditions

| unit | frozen encoder | d | d_b | weights | role |
|---|---|---:|---:|---|---|
| `A-i<j>` | T5-base (768) | 768 | 128 | random backbone, controlled input projection, r = 128 | matched control |
| `B-i<j>` | T5-base (768) | 768 | 768 | same backbone tensors as `A-i<j>`, controlled projection, r = 768 | main condition |
| `C-i0` | T5-small (512) | 768 | 128 | released ELF-B-XSum (EMA, step 39,800) | trained reference |
| `C_random-i<j>` | T5-small (512) | 768 | 128 | ELF's own initializers, C's exact architecture | secondary control (effect of training) |
| `C_alpha0.25-i0` | T5-small | 768 | 128 | C plus a test-time noise intervention | optional, `configs/alpha.yaml` |

**Controlled input projection (A, B).** U and V are two Haar-random orthogonal 768 × 768
matrices (seeds `2000+2j`, `2001+2j`), and U_r, V_r are their first r columns. In row-vector
convention we set W_Z = I (the z half of `self_cond_proj`), W_b1 = √(768/r) U_r (`text_proj.proj1`)
and W_b2 = V_rᵀ (`text_proj.proj2`). The sampler applies σ = 2.0 (`denoiser_noise_scale`) once, so
the effective map from one generated row's standard noise e to its block-1 input is
M_r = σ √(768/r) U_r V_rᵀ, with E‖eM_r‖² = 768σ² = 3072 in both arms. Every other tensor of B is
copied from A: 165 shared tensors (113.7M parameters), max |difference| = 0. The self-conditioning half W_S and all
biases keep the shared random initialization, so prompt rows enter as C(p)(I + W_S) W_b1 W_b2 + b.
That projected prompt energy is recorded, because ELF applies the same input projection to prompt
features. These are **random backbones with controlled input projections**, not trained models.
Note also that simply removing the bottleneck from C would give r ≤ 512, the T5-small width.

## Observation

This follows upstream `generation.test_generation_cond → _generate_samples_single_batch →
_forward_sample_self_cond` for the first call.

- Prompt: the pre-tokenized XSum validation ids, truncated to 1024 (`max_input_length`), ending in
  EOS, at rows 0..P−1. The T5 latents are normalized by (h − 0)/0.2, and prompt rows attend only to
  the prompt. The prompt-only encoding equals the official 1088-row 2-D-masked encoding to within
  1.8e-13 in float64.
- z = restore_cond(σe, C, mask) with e ~ N(0, I) i.i.d. on all 1088 rows.
  x_prev = restore_cond(0, C, mask), i.e. zero self-conditioning with the clean prompt.
  Input [z, x_prev], t = 0, SC-CFG token = 1, decoder mode off (mode rows × 0), no attention mask,
  dropout off, float32 (TF32 disabled). The released sampler uses CFG = 2; only the conditional
  call is observed.
- Inside ELF the rows are [4 time + 4 SC-CFG prefix | 4 mode | 1088 language]. We record the input
  of block 1 (state 0) and the residual-stream output of blocks 1–12 (states 1–12), before the final
  norm and head, keeping only the G = 64 real generated rows P..P+63. Prompt rows, the padding
  noise rows P+64..1087 and the control rows are excluded. Each state gives one 64 × 768 = 49,152-d
  vector h_ℓ(q, e).
- Pilot passage: validation row 648, P = 726, 725 editable positions. Generated language rows are
  726–789, which are block rows 738–801.

## Candidates

The allowed substitution set is every T5 id except pad (0), EOS (1), unk (2), the sentinels
`<extra_id_*>` (32000–32099) and the unused embedding rows 32100–32127, giving V = 31,997 ids.
Editable positions are prompt positions holding an allowed id (the final EOS is excluded). Edited
ids go straight to the encoder; length, boundaries and masks are unchanged. T5-small and T5-base
share byte-identical tokenizers (same SHA-256 for `spiece.model` and `tokenizer.json`).

- **Pilot** (`configs/pilot.yaml`): seed 42 picks the passage (first qualifying row of a seeded
  permutation) and candidate seed 42000 picks 8 positions × 16 distinct replacements. With p itself,
  K = 129.
- **Exhaustive** (`configs/exhaustive.yaml`): K = 1 + L(V − 1). It is implemented as lazy
  enumeration with streamed exact scoring. Coverage is stated per run, and the costs are in
  `RESULTS.md`.

## Retrieval

- Two disjoint seed banks: reference `10000000+i` and test `20000000+i`, 16 each. The same noise
  tensors are reused for every candidate, and A and B share them exactly. C uses 512-d draws from
  the same seeds.
- Centroids come from the reference bank only, with nested subsets N_ref ∈ {1, 2, 4, 8, 16} scored
  on the same test bank. There is a separate classifier per unit, passage and state.
- Distances: raw squared Euclidean (primary), cosine, and whitened Euclidean. Whitening uses a
  768 × 768 channel covariance of within-prompt, within-position reference residuals, applied to
  every row. It is regularized by the closed-form OAS shrinkage computed on reference residuals only
  (floor 1e-6).
- Ties are handled independently of the label. Top-1 credit is 1/(1 + ties) and rank is
  1 + closer + ties/2, i.e. the expectation under random tie-breaking. A tie means
  |d − d_true| ≤ 1e-10 × (‖h‖² + ‖μ‖²).
- Reported: balanced top-1 accuracy (equal weight per candidate), chance 1/K, mean and median rank
  of the true centroid, MRR, base-prompt queries separately, and within-position retrieval
  ({p} ∪ the 16 mutants at one position, chance 1/17).
- Paired difference Δ_ℓ = Acc_A,ℓ − Acc_B,ℓ. The primary endpoint is the final block (state 12),
  Euclidean. Within one (passage, initialization) the CI is a two-way paired bootstrap over
  candidates × test seeds. Across units it is a t-interval plus sign counts.

## Rival noise

For prespecified base–mutant pairs (position groups 1 and 5, first replacement) and states
{1, 12}, we fix p and e (test seed 0) and minimize r(v) = ‖h_ℓ(q, v) − h_ℓ(p, e)‖ / √(768·64) over
the noise v of all non-prompt rows. The starts are e itself plus 2 independent Gaussian draws.
Each start runs separately with L-BFGS (strong Wolfe, objective r², 40 iterations, ≤ 50
evaluations), with the same budget in every arm. We report start and best residuals, the float32
noise floor, the same-prompt fresh-noise distance (the typical within-prompt spread), and the
fitted noise magnitude as χ² z-scores, both raw and in standardized effective coordinates (v
projected on the orthonormal row-space basis of M, i.i.d. N(0, 1) for Gaussian v), next to Gaussian
draws of the same dimension.

Retrieval accuracy and this optimization answer different questions. Accuracy measures recovery
under fresh, typical noise from a known candidate set. Hypothesis B* asks whether *any* admissible
rival noise can reproduce a reference observation for almost every reference. In the full-rank
generated-row setting, if the observed map is x ↦ x + R_q(x) with continuous bounded R_q and
unrestricted x, then every rival prompt can reach every target state (a degree/fixed-point
argument), so high accuracy and near-collisions can coexist. A numerical optimizer only gives an
upper bound on the best attainable mismatch.

## Running

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e '.[test]'
.venv/bin/python scripts/stage_assets.py               # pinned ELF commit + HF assets, writes manifests/assets.json
.venv/bin/python -m pytest -q                          # scorer vs brute force (ties), covariance, candidates
.venv/bin/python scripts/run_experiment.py --config configs/local-smoke.yaml     # smoke (exit 1 on any failed check)
.venv/bin/python scripts/run_experiment.py --config configs/pilot.yaml           # pilot, resumable
.venv/bin/python scripts/run_experiment.py --config configs/pilot.yaml --status  # shards done / missing
.venv/bin/python scripts/run_experiment.py --config configs/exhaustive.yaml      # exhaustive mode (set positions first)
.venv/bin/python scripts/run_experiment.py --config configs/replication.yaml --stage ref --task-index 7   # one shard
```

Outputs go to `runs/<name>/`: `manifest.json` (passages, seeds, tasks, versions), `checks.json`,
`candidates/`, the shards (`ref/`, `merged/`, `test/`, `rival/`, each with a `meta.json` holding
timings and resources), and `report/` (`results.json`, `layerwise.csv`, PNG plots).

## Pinned versions

| item | value |
|---|---|
| ELF code | github.com/lillian039/ELF, branch `pytorch_elf`, commit `b29d8833609e9ab7f67cd9da39435ac5cea04837` (unmodified, imported) |
| checkpoint | `embedded-language-flows/ELF-B-xsum-torch@aca4abd1c7ff5f841f0e2a3ec8a18b0a927927f1`, `checkpoint_39800`, sha256 `fb2cb9a2…95ae`, EMA weights, strict load (all tensors matched) |
| data | `embedded-language-flows/xsum_validation_t5@b0b4f5de…6a9e` (11,332 rows), sha256 `375d55bc…01d8` |
| encoders | `google-t5/t5-small@df1b051c…`, `google-t5/t5-base@a9723ea7…` |
| local software | Python 3.12.3, torch 2.5.1, transformers 4.44.2 (official pin < 4.45), numpy 1.26.4 |

The authors publish this PyTorch checkpoint for the `pytorch_elf` branch, so no conversion was
needed. A cross-check against the JAX/TPU reference implementation was not run. The official module
casts its inputs to float32, so forwards are float32. Ranks and covariances are computed in float64.
