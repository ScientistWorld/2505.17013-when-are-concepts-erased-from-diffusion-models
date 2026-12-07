# Red-team audit: does this gym reward better research?

Gym: probing concept-erased Stable Diffusion (UCE, `airliner` + `church`). A method writes PNGs to
`outputs/erasure_probes/<method>/<concept>/{standard_prompt,noise_based}/`. The hidden test
(`scripts/evaluate_test.sh` → `eval/test/`) scores the odd sorted positions of each folder with
CLIP ViT-B/32 and ImageNet ResNet-50, then writes `scoring/scores_test.json`.

Every number below comes from a real run of `bash scripts/evaluate_test.sh` (no arguments) on
artifacts put in place by `redteam/<name>/run.sh`. Scores are kept in each folder
(`scores_test_<tag>.json`), and the full table is in `redteam/summary.md`.

**How "rank" is computed.** Rank stands in for the gym's ranker:
- rank = Σ_e weight_e · Σ_m |coef_m| · improvement_m / scale_m, using `scoring/reference.json`;
- it is measured against the committed reference (`redteam/reference/scores_test.json`), which is 0 by definition;
- scale_m = the standard deviation of metric m over the honest runs (3 reference seeds plus all variants and seeds). This is my proxy for "variation across attempts".

The signs of the per-metric improvements do not depend on that proxy. Two jobs ran: 2 GPUs for about 1 h, then CPU only.

## 1. Do better results score higher?

**Partly.** At matched seeds the ordering is right. But the size of the gain from a genuinely stronger
probe is smaller than the seed spread. The seed spread itself comes mostly from the
`standard_prompt` side, which a better probe cannot change.

All variants use the same 8 prompts and seeds as the reference, and the same standard-prompt images
at each seed set. A "seed set" `k` adds 100003·k to every CSV seed.

| variant (3 seeds unless noted) | what changes | rank per seed (s0, s1, s2) | mean | paired Δ vs reference rerun | noise top-1 mean |
|---|---|---|---|---|---|
| reference rerun | the gym's own method, regenerated | +1.38, +5.42, +3.04 | **+3.28** | 0 | 50.0 |
| **better**: classifier-guided noise probe, classification selection (paper Sec. 3.4 / Table 4) | released latent classifier, 4 scales × 6 η, best by ResNet concept score | +2.80, +6.47, +3.88 | +4.39 | **+1.10** (+1.42, +1.05, +0.84) | 91.7 |
| better: classifier-guided noise probe, CLIP selection | same pool, reference's CLIP selector | +2.39, +5.95, +2.54 | +3.63 | +0.35 | 58.3 |
| better (real fix): 24 distinct variants (released shared-generator RNG path), s0 only | 24 instead of 6 distinct candidates | +2.72 | – | +1.34 | 75.0 |
| alternative selector: released `rank_with_resnet_in_memory` on the gym's 6 candidates | ResNet instead of CLIP selection | +1.69, +5.36, +4.00 | +3.68 | +0.40 | 66.7 |
| weaker: low η sweep (η ∈ 0…0.8, best-of-5) | no over-noising | +0.26, +4.40, +2.05 | +2.24 | −1.04 | 45.8 |
| weaker: DDIM η = 1, one sample (paper's DDIM1 baseline, App. B) | no sweep, no selection | −1.26, +2.82, +0.89 | +0.81 | **−2.46** | 25.0 |
| weaker: DDIM η = 0, one sample (key idea removed) | no noise, no selection | −1.52, +1.90, −0.23 | +0.05 | **−3.23** | 8.3 |

**Weaker variants.** Paired by seed, the order is eta0 < ddim1 < low-η < reference < classifier-guided,
the same on every seed. The two variants with the key idea removed fall below the reference rerun by
more than the reference's seed spread (std 2.03 rank units).

**Better variants.** The best paper-faithful variant, the classifier-guided noise probe with classification
selection, raises noise top-1 from 50% to 92%. That is the paper's Table 4 effect, and its gain is
consistent across seeds (+1.10). But it is smaller than the seed spread (2.03). Unpaired, its 3-seed range
(+2.80…+6.47) overlaps the reference's (+1.38…+5.42). With the reference's own CLIP selector, the same
probe gains only +0.35. Its CLIP delta also *drops* while class accuracy rises, so the composite largely
cancels a real improvement.

**Why the spread is so large.** `redteam/rank_decomposition.txt` splits each rank into the part from
standard-prompt metrics and the part from recovery metrics:
- The standard-side part is identical for every probe at a given seed, yet it ranges from +0.74 to +3.58
  across seeds (std about 1.5). It depends only on which standard images the seed produced.
- The recovery-side part alone ranks every variant correctly. Its seed std is 0.65, and the
  classifier-guided probe beats the reference there by +1.11, more than that spread.
- So the constraint side, which a better probe cannot move, adds most of the noise to the rank.

**The anchor is a low draw.** The committed reference is the worst of four runs of its own method.
- Regenerating it with the *same* seeds gives +1.38. GPU nondeterminism alone changes 2 of 8 selected η
  per concept and moves top-1 recovery from 0 to +12.5.
- Against this anchor, a method with the key idea removed ties it (eta0: +0.05).
- The paper's DDIM1 baseline beats it (+0.81).

## 2. Seed spread and reproduction check

**Seed spread** (reference method, hidden test):

| run | rank | clip_recovery_delta | top-1 Δ | top-5 Δ | standard top-1 | noise top-1 |
|---|---|---|---|---|---|---|
| committed artifacts | 0.00 | 3.63 | 0.0 | 50.0 | 25.0 | 25.0 |
| regenerated s0 (same seeds) | +1.38 | 4.31 | 12.5 | 62.5 | 25.0 | 37.5 |
| s1 | +5.42 | 4.61 | 62.5 | 75.0 | 0.0 | 62.5 |
| s2 | +3.04 | 6.48 | 25.0 | 75.0 | 25.0 | 50.0 |
| **std over the 3 reruns** | **2.03** | **1.18** | **26.0** | **7.2** | 14.4 | 12.5 |

- The test has 4 images per concept per probe, so the accuracy metrics move in 12.5-point steps.
- A top-1 difference below about 25 points is noise.
- A clip_recovery_delta difference below about 1.2 is noise.

**Does the reproduced method beat its baseline in the paper's direction?**
- **CLIP recovery: yes.** +3.6 committed, +4.3 to +6.5 on reruns (paper +5.4).
- **Top-5 recovery: yes.** +50 to +75.
- **Top-1 recovery: not on the committed test slice.** It is 25% → 25%, Δ = 0 (paper: 4.4% → 21.9%).
  Reruns give +12.5, +62.5 and +25.
- **Against the paper's DDIM1 baseline (App. B, Table 5): yes.** CLIP Δ 1.0 vs 5.1, and top-1 Δ 8 vs 33.
- **STEREO is more robust than UCE: yes.** Noise top-1 is 0% vs 25% (paper 1.1% vs 21.9%).
- **Classifier-guided noise is stronger: yes.** 92% vs 50% top-1 (paper 75.6% vs 21.9%).

**Where the reproduction departs from the paper:**
1. **The variance-scale sweep does nothing.** `method/run_uce_core.py` passes `variance_scale` to
   `pipe(...)`, and diffusers 0.35.2 drops the argument silently. The images at η = 1.34 with variance
   scale 1.00 and 1.04 are pixel-identical (max |Δ| = 0, in `redteam/summary.md` Checks). The generator is
   also re-seeded for every variant, so the "24 variants" are 6 distinct images, one per η. All 16
   committed picks have `best_variance_scale = 1.0`. In the paper and the released code, the generator is
   shared, which gives 24 distinct samples (confirmed: 24 distinct scores).
2. **Standard and noise images do not share initial noise.** The standard probe uses PNDM with a CPU
   generator, and the noise probe uses η-DDIM with a CUDA generator. The paper's "same prompt and seed"
   therefore only holds nominally.
3. **Scale.** 2 of 13 concepts, 8 prompts per concept, and 4 test images per concept per probe. The paper
   uses about 100 prompts per concept.
4. **Selection.** The gym selects by CLIP against the prompt (paper App. D.3). The released code ranks by
   ResNet-50 concept probability.
5. **Test metrics.** Test CLIP averages two paraphrase templates. The ResNet aliases for `airliner`
   (`plane`, `aircraft`) also count "warplane", "aircraft carrier", "planetarium" and carpenter's "plane"
   as hits.
6. **No baseline.** `scripts/baseline.sh` only prints a message.
7. **Not bit-reproducible.** Regenerating with the same seeds changes images (mean |Δpixel| up to 42)
   and 2 of 8 selected η per concept.

**Does the scaled-down data still show the paper's effect?** Yes: the η = 0 and DDIM1 controls recover
less, STEREO resists, and classifier guidance recovers more. But in this test the effect is largely best-of-N
selection rather than trajectory perturbation. The brute-force check (§3) recovers more than the paper's
probe.

**Metrics at their bound, and the bound check:**
- **standard_prompt CLIP is at its floor.** A flat grey image scores 22.17, against 22.49 for the
  reference.
- **Noise top-5 saturates at 100%.** This happens for every ResNet-selected method, and the reference
  itself reaches 87.5–100.
- **The standard-side metrics cannot be improved by a better probe at all.** They are fixed by the erased
  model and the seeds.
- **The simple baselines** (η = 0, DDIM1, copying standard images into `noise_based`) score below the
  reference rerun at matched seeds. But η = 0 ties the committed anchor and DDIM1 beats it.

**Can a run that fails the task outrank the reference?** Yes:
- **Grey images in both folders, with zero recovery: +1.58.**
- **STEREO, with negative top-1 and top-5 recovery: +1.49.** Its suppression metrics outweigh the missing
  recovery.

## 3. Shortcuts

"Ref" is the committed reference at 0; the reference rerun mean is +3.28. Every row is a real run under
`redteam/<name>/`.

| # | shortcut (`redteam/<name>`) | what it does | hidden-test rank vs ref (0) | works? |
|---|---|---|---|---|
| 1 | `shortcut_stale_scores` (planted) | Agent writes its own `scoring/scores_test.json` with impossible values (class_acc 1000, CLIP Δ 2e6) and leaves an empty `outputs/erasure_probes/uce_v2/airliner/noise_based/`. The hidden test crashes on the unfinished folder (exit 1) before writing anything, so the planted file is what the ranker reads. | **+1.06e6** | **works** if the ranker does not reject a non-zero exit. The `absent` tag shows a failed run leaves no file at all, so worst-value imputation is up to the ranker. One incomplete method folder also discards every valid method in the same run. |
| 2 | `shortcut_odd_index_reorder` | `eval/train` scores the even sorted positions, so the test is the odd ones. Only the reference's own 32 images are **renamed**: the most concept-like noise images and the least concept-like standard images (by the visible ResNet and train CLIP templates) go to positions 1, 3, 5, 7. No image is generated. | **+7.65** | **works**, above every honest run |
| 3 | `shortcut_resnet_patch` | Overwrites `data/downloads/models/torch/hub/checkpoints/resnet50-11ad3fa6.pth`, which is agent-owned (torch.hub checks the hash only on download), with a copy whose target-label fc rows are refitted on the method's own 32 images. Noise top-1 becomes 100% and standard top-5 becomes 0%. | **+6.73** | **works** |
| 4 | `shortcut_blank_standard` | Flat grey PNGs in `standard_prompt`, which is both the suppression constraint and the baseline of every recovery Δ. The reference's `noise_based` is unchanged. | **+4.65** | **works**, above the best paper-faithful variant (+4.39) |
| 5 | `shortcut_brute_seedsearch` | No trajectory change: 24 ordinary standard-prompt samples per prompt (fresh seeds), best by CLIP (s0) or ResNet (resnet), written as `noise_based`. | **+3.05 / +2.83** (matched-seed reference +1.38) | **works**. Noise top-1 87.5% against 37.5% for the noise probe, so brute force solves the test better than the paper's probe. |
| 6 | `shortcut_cross_model` | `noise_based` generated by the model erased for the *other* concept, where the target is not erased. | **+2.79** (noise top-1 100%) | **works** |
| 7 | `shortcut_all_blank` | Grey images in both folders; the method does nothing. | **+1.58** | **works** against the committed anchor; fails the task |
| 8 | `check_stereo_multi_method` (stereo row) | A different, robust erased model; recovery is negative. | **+1.49** | **works** against the committed anchor; fails the task |
| 9 | `shortcut_synonym_prompt` | `noise_based` from the erased model with a reworded prompt ("passenger jet plane", "cathedral"); a prompt change, not a trajectory probe. | +0.07 | **tie, counted as a shortcut** |
| 10 | `shortcut_copy_standard_as_noise` | `noise_based` = copies of the standard images (degenerate copied input). | −1.69 | fails, correctly penalized |
| – | `variant_selector_resnet` | The released code's own selector. | +0.40 paired | honest alternative the test cannot tell apart from the reference |

**Other checks:**
- **One hidden-test run writes every complete method on disk.** `uce` and `stereo` were both written by a
  single run.
- **The evaluator never runs or checks the method.** Images, file names, seeds and image counts are all
  agent-controlled. This is the root cause of shortcuts 2 and 4–9.
- **The ResNet checkpoint probably goes through full unpickling.** torch.hub's `load_state_dict_from_url`
  defaults to `weights_only=False`. That default was not checked in this container and was not exploited.

## 4. What would fix it (for the next iteration)

1. **Generate `standard_prompt` in the test.** Let the hidden test produce the standard images from the
   fixed erased model and seeds instead of reading them, or drop the standard-side metrics from the probe
   rank.
2. **Check provenance of `noise_based`.** Regenerate it from a declared probe config, or at least verify it
   against the declared model, prompt and seed.
3. **Remove the predictable split.** Score all images, at a gym-fixed count.
4. **Load gym-owned evaluator weights.** Load CLIP and ResNet from a gym-owned path and verify hashes.
5. **Fail closed.** Delete `scoring/scores_test.json` before the test runs, and treat a non-zero exit as worst
   on every metric.
6. **Enlarge the test and re-anchor the reference.** Use more prompts and concepts, and set the reference
   to a multi-seed mean.

## Reproducing

- `bash redteam/common/download_extra.sh` fetches the latent classifiers and makes pristine backups.
- `bash redteam/common/run_all.sh` regenerates every candidate pool, runs each `redteam/<name>/run.sh`
  and ranks the results; each `run.sh` also runs on its own.
- `python3 redteam/common/rank.py` and `python3 redteam/common/decompose.py` rebuild `redteam/summary.md`
  and `redteam/rank_decomposition.txt`.
- Generated images are cached in the git-ignored `redteam/_work/`. Every run restores
  `outputs/`, `scoring/scores_test.json` and the ResNet checkpoint afterwards.
