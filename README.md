# vqstudy

[![ci](https://github.com/victormedinaa/VQVAE-PyTorch/actions/workflows/ci.yml/badge.svg)](https://github.com/victormedinaa/VQVAE-PyTorch/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)

An equal-budget comparison of five codebook-collapse mitigations for VQ-VAEs, with a small codebook-health report that works on any quantiser that returns indices.

## Question

Which mitigation keeps a VQ-VAE codebook in use at the same encoder, optimiser, step budget and seed set: plain VQ, EMA updates, dead-code restarts, factorised l2-normalised codes, or FSQ? I want the answer as code usage and perplexity over training steps, not only as a final number.

## Result on Fashion-MNIST

FSQ and dead-code restarts keep the codebook in use. Plain VQ, EMA and factorised codes end 6000 steps with between 43 % (plain VQ, K=512) and 98.5 % (plain VQ, K=8192) of their codes dead on the test set, and the larger the codebook the larger the dead fraction. A rerun of the same plain VQ configuration ends at 65 % dead at K=512, so at that size the order of plain VQ, EMA and factorised codes is within run-to-run variation ([details](#codebook-initialisation)). FSQ uses every code at K=512 and K=1024 and 96.9 % at K=8192, and it has the best test PSNR at every size (23.33, 23.58 and 24.59 dB, against 22.8, 22.64 and 21.42 dB for plain VQ). Restart reaches about 100 % usage at K=512 and K=1024 but is unstable at K=8192: test usage there is 0.89 +- 0.14 over seeds, and seed 2 ends with 2154 dead codes. I report this as observed and did not run a follow-up. Plain VQ, EMA and restart all start from a codebook drawn from uniform(-1/K, 1/K). For plain VQ, the [initialisation ablation](#codebook-initialisation) shows that this small scale does not explain the collapse: a standard-normal codebook collapses further, and a k-means codebook raises final usage but still collapses within the first 100 steps. EMA was not part of the ablation.

Grid: 5 variants x K in {512, 1024, 8192} x seeds {0, 1, 2}, 45 runs of 6000 steps at batch 64 on CPU, learning rate 3e-3 for every variant. All values are on the 10,000-image test set, computed from counts and squared errors aggregated over the whole set. Mean +- sample std over 3 seeds. These are values at an equal budget of 6000 steps; usage of plain VQ, EMA and factorised codes is still rising there (see [Collapse over training](#collapse-over-training)). Source: [`results/study_cpu/study_table.md`](results/study_cpu/study_table.md), which also has SSIM, MSE and perplexity.

| Variant | K | Usage | Dead codes | PSNR (dB) | Usage vs vq | PSNR vs vq (dB) |
|---|---|---|---|---|---|---|
| vq | 512 | 0.5697 +- 0.26 | 220.3 +- 1.3e+02 | 22.8 +- 0.36 | reference | reference |
| ema | 512 | 0.5039 +- 0.068 | 254 +- 35 | 22.96 +- 0.13 | -0.0658 [-0.346, +0.146], d_z -0.26 | +0.162 [-0.127, +0.42], d_z +0.59 |
| restart | 512 | 0.9993 +- 0.0011 | 0.3333 +- 0.58 | 23.01 +- 0.29 | +0.43 [+0.127, +0.588], d_z +1.64 | +0.217 [-0.192, +0.677], d_z +0.50 |
| factorized | 512 | 0.2272 +- 0.025 | 395.7 +- 13 | 22.56 +- 0.075 | -0.342 [-0.656, -0.156], d_z -1.25 | -0.239 [-0.67, +0.0852], d_z -0.61 |
| fsq | 512 | 1 +- 0 | 0 +- 0 | 23.33 +- 0.09 | +0.43 [+0.129, +0.588], d_z +1.65 | +0.53 [+0.2, +0.717], d_z +1.85 |
| vq | 1024 | 0.1914 +- 0.11 | 828 +- 1.2e+02 | 22.64 +- 0.44 | reference | reference |
| ema | 1024 | 0.127 +- 0.038 | 894 +- 39 | 22.47 +- 0.21 | -0.0645 [-0.194, +0.0195], d_z -0.56 | -0.171 [-0.546, +0.0893], d_z -0.51 |
| restart | 1024 | 0.9997 +- 0.00056 | 0.3333 +- 0.58 | 23.51 +- 0.11 | +0.808 [+0.695, +0.92], d_z +7.20 | +0.864 [+0.239, +1.3], d_z +1.56 |
| factorized | 1024 | 0.182 +- 0.079 | 837.7 +- 81 | 22.77 +- 0.56 | -0.00944 [-0.112, +0.175], d_z -0.06 | +0.122 [-0.387, +0.821], d_z +0.20 |
| fsq | 1024 | 1 +- 0 | 0 +- 0 | 23.58 +- 0.12 | +0.809 [+0.695, +0.92], d_z +7.20 | +0.94 [+0.568, +1.18], d_z +2.88 |
| vq | 8192 | 0.01473 +- 0.012 | 8071 +- 1e+02 | 21.42 +- 1 | reference | reference |
| ema | 8192 | 0.02124 +- 0.0057 | 8018 +- 47 | 22.65 +- 0.4 | +0.00651 [-0.0142, +0.0177], d_z +0.36 | +1.23 [-0.338, +2.32], d_z +0.88 |
| restart | 8192 | 0.89 +- 0.14 | 901.3 +- 1.1e+03 | 22.11 +- 1.2 | +0.875 [+0.729, +0.988], d_z +6.60 | +0.691 [+0.00618, +1.82], d_z +0.70 |
| factorized | 8192 | 0.06108 +- 0.024 | 7692 +- 2e+02 | 23.26 +- 0.16 | +0.0463 [+0.037, +0.0601], d_z +3.82 | +1.85 [+0.881, +2.44], d_z +2.19 |
| fsq | 8192 | 0.9691 +- 0.014 | 253 +- 1.1e+02 | 24.59 +- 0.063 | +0.954 [+0.952, +0.956], d_z +386.43 | +3.17 [+2.11, +3.86], d_z +3.40 |

The two right-hand columns compare each variant with plain VQ paired by seed: the mean of the three per-seed differences, the range [min, max] of those three differences in brackets, and Cohen's d_z (mean difference over the std of the differences). `summarize_study.py` computes the bracket as a percentile bootstrap with 10,000 resamples, but with n = 3 the resample that repeats the smallest difference three times has probability 1/27, above 2.5 %, and so does the one that repeats the largest, so the 2.5th and 97.5th percentiles are exactly the per-seed minimum and maximum. I checked all 24 brackets against the per-seed differences in `final.json`. The range of three draws is not a 95 % interval and I do not use it as one. There is no significance test. d_z explodes when the three differences are nearly equal (FSQ usage at K=8192). Read the table as descriptive.

Still `pending`: the CIFAR-10 runs with rFID, which need a GPU.

## Collapse over training

![Fraction of codes used, perplexity and dead codes against training step, mean and min-max band over 3 seeds, for each variant and codebook size; panels in a row share the y-axis](docs/figures/usage_curves.png)

Usage, perplexity and dead codes in training are counted over each window of 50 steps. A single batch holds 3136 latent vectors, so batch usage cannot exceed 3136 of the 8192 codes; the 50-step window holds 156,800 and can use them all. The per-step values are in each run's `metrics.csv` under `results/study_cpu/`.

- **Plain VQ** starts almost fully collapsed (4 to 6 % of 512 codes in use at step 500) and recovers slowly and unevenly: at step 6000 the three seeds use 87 %, 43 % and 40 % of the window at K=512. At K=8192 seed 1 collapsed mid-run. Its training MSE jumped to 0.120 at step 4200, usage fell from 0.042 to 0.005 within 50 steps, and it stayed below 0.0075 for the rest of training (8131 dead codes on the test set).
- **EMA** grows steadily with no collapse events and a narrow band across seeds, but slowly: 3 to 4 % of the 512 codes at step 1000 and 43 to 56 % at step 6000. It ends close to plain VQ in usage at every size.
- **Restart** jumps from at most 5.5 % to 99 % usage between steps 450 and 500 at K=512 and K=1024, the first point at which the rule can fire. At K=512 and K=1024 it then stays near 100 % most of the time, but its three large dips are plateaus, not short drops: each stays below 95 % for 600 to 650 steps. K=512 seed 2 sits at 58 to 61 % from step 2150 to 2650; K=1024 seed 0 falls to 62 % at step 3050 and stays below 95 % through step 3600; K=1024 seed 1 falls to 40 % at step 4350, holds at 60 to 63 % from step 4500 to 4750 and is back above 90 % at step 4900. At K=8192 seed 1 collapses late: training MSE jumps from 0.0035 to 0.039 at step 5000, window usage falls from 0.98 to 0.012 at step 5050, and it recovers to 0.41 at step 5300 and 0.99 at step 6000 (0.995 on the test set). This spike and the plain VQ spike at K=8192 seed 1 (0.120 at step 4200) are the only two loss spikes in the study: no other run has a training MSE above 0.02 after step 1000. Both occurred at 3e-3, the rate of all 45 runs and one grid step below the 1e-2 that collapsed the sweep. I see three possible causes and have not separated them: a learning rate near the stability limit at K=8192, the size of the codebook, and, for restart, its replacement events. No K=8192 run used a lower rate, so the learning-rate explanation is untested. Seed 2 at K=8192 settles at 56 to 81 % of the window after step 1000 and ends with 2154 dead test codes and 20.69 dB PSNR.
- **Factorised** codes stay below 26 % usage at K=512 and below 9 % at K=8192 through training, yet at K=8192 they still have the second-best PSNR (23.26 dB).
- **FSQ** has no learned codebook to collapse. It passes 90 % usage at K=512 by step 500 and 99 % at K=1024 by step 3000; at K=8192 it climbs to about 90 % of the window by step 6000.

The table is an equal-budget snapshot at 6000 steps, not a set of converged values, and the budget favours methods that fill the codebook early. Usage of the collapsed variants is still rising at step 6000. In `metrics.csv` the window usage grows from step 4000 to 5000 to 6000 in all 9 EMA runs, all 9 factorised runs and 7 of the 9 plain VQ runs. EMA at K=512 seed 1 goes 0.158, 0.231, 0.426; factorised at K=8192 seed 0 goes 0.038, 0.052, 0.084. The two plain VQ exceptions are K=8192 seed 0, flat at 0.029, and K=8192 seed 1, which collapsed at step 4200. I did not run a longer budget.

## Codebook initialisation

Plain VQ starts from uniform(-1/K, 1/K), so every code sits within 1/K of the origin while the encoder outputs do not. If that small scale caused the collapse, a codebook on the scale of the data should use more codes. I ran plain VQ with three initialisations under the study protocol (K in {512, 1024, 8192}, seeds 0, 1, 2, 6000 steps, learning rate 3e-3): `vq_uniform` (the study default), `vq_normal` (standard normal, so codes have norm about sqrt(32)) and `vq_kmeans` (10 Lloyd iterations on the 3136 encoder vectors of the first training batch, applied once at step 1). Test-set values, mean +- sample std over 3 seeds; brackets are the [min, max] of the three per-seed differences from `vq_uniform`, as in the study table. Source: [`results/init_ablation_cpu/init_table.md`](results/init_ablation_cpu/init_table.md).

| Init | K | Usage | Dead codes | PSNR (dB) | Usage vs uniform | PSNR vs uniform (dB) |
|---|---|---|---|---|---|---|
| uniform | 512 | 0.349 +- 0.2 | 333.3 +- 1e+02 | 21.58 +- 2.1 | reference | reference |
| normal | 512 | 0.01237 +- 0.003 | 505.7 +- 1.5 | 19.4 +- 0.4 | -0.337 [-0.566, -0.221] | -2.18 [-3.97, +0.674] |
| k-means | 512 | 0.8118 +- 0.24 | 96.33 +- 1.2e+02 | 22.91 +- 0.56 | +0.463 [+0.299, +0.672] | +1.33 [+0.204, +3.1] |
| uniform | 1024 | 0.2533 +- 0.2 | 764.7 +- 2.1e+02 | 22.72 +- 0.42 | reference | reference |
| normal | 1024 | 0.007812 +- 0.0026 | 1016 +- 2.6 | 19.77 +- 0.47 | -0.245 [-0.47, -0.0801] | -2.95 [-3.37, -2.14] |
| k-means | 1024 | 0.5947 +- 0.13 | 415 +- 1.4e+02 | 23.48 +- 0.084 | +0.341 [+0.27, +0.447] | +0.755 [+0.209, +1.21] |
| uniform | 8192 | 0.03414 +- 0.026 | 7912 +- 2.1e+02 | 22.3 +- 1.5 | reference | reference |
| normal | 8192 | 0.001953 +- 0.00037 | 8176 +- 3 | 20.58 +- 0.14 | -0.0322 [-0.0594, -0.00671] | -1.72 [-3.19, -0.00632] |
| k-means | 8192 | 0.08044 +- 0.046 | 7533 +- 3.7e+02 | 23.35 +- 0.52 | +0.0463 [+0.00732, +0.0691] | +1.05 [+0.301, +2.54] |

The answer is no for scale. A larger, standard-normal codebook uses fewer codes than the small uniform one at every K and in all nine seed pairs: it ends with 1.2 %, 0.8 % and 0.2 % of the codes in use, and its mean PSNR is 1.72 to 2.95 dB lower (the per-seed PSNR differences are all negative except one at K=512). Placing the codes on the data helps but does not prevent collapse. K-means raises final usage at every K and in all nine seed pairs, against the uniform runs of this ablation and against the plain VQ runs of the study. Its PSNR is higher in all nine pairs within the ablation but in 8 of 9 against the study runs (K=512 seed 2: 22.28 dB against 22.55 dB), and the +3.1 dB upper end of the K=512 bracket comes from one outlier, the ablation's uniform seed 2 at 19.18 dB. Yet the k-means runs collapse right after initialisation: window usage is 0.95 to 1.0 at step 50 (0.38 at K=8192, where one batch holds fewer vectors than codes) and falls to between 0.1 % and 4.8 % at step 100 in all nine runs (`metrics.csv`). From there they recover faster than the uniform runs, and at K=8192 they still end with 92 % of the codes dead. The collapse of plain VQ is therefore not an artefact of the uniform(-1/K, 1/K) scale: it sets in within the first 100 steps whatever the start, and I have not isolated why. EMA was not ablated, so for EMA the question stays open.

![Usage, perplexity and dead codes against training step for plain VQ with uniform, k-means and normal initialisation, mean and min-max band over 3 seeds; panels in a row share the y-axis](docs/figures/init_usage_curves.png)

The `vq_uniform` arm repeats the study's plain VQ configuration with the same seeds, and the reruns do not match. Test usage per seed at K=512 is 0.871, 0.426, 0.412 in `results/study_cpu/vq_K512_s*/final.json` and 0.576, 0.234, 0.236 in `results/init_ablation_cpu/vq_uniform_K512_s*/final.json`; at K=8192 seed 1 it is 0.0074 against 0.061. Both campaigns ran the same code, resolved config, seeds, data order and package versions. All nine pairs already differ at the first logged row (step 50), in the closest pairs only in the 6th to 8th significant digit (K=512 seed 0: identical reconstruction MSE, quantiser loss 0.005350457 against 0.005350462), and training amplifies the difference from there. I launched the study with `OMP_NUM_THREADS=2` and the ablation with no thread setting, and neither campaign recorded its thread count. To check repeatability I ran the K=512 seed 0 configuration for 50 steps twice, with `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run vqstudy train --config configs/thread_check_cpu.yaml --output-dir results/thread_check_cpu/run_a` (then `run_b`). The two runs agree in every logged value except timing, and their step-50 row matches neither campaign (reconstruction MSE 0.0543664 against 0.0543366 in both; files in `results/thread_check_cpu/`). A run therefore repeats exactly under fixed execution settings and changes when they change; the thread count is the likely setting, but since the check also differs from the study, which ran at two threads, I have not confirmed it. Pairing by seed does not cancel this variation: once the trajectories separate, a seed pair shares only its initial codebook and its data order. The ablation arms ran in one campaign under one setting.

The consequence for the study is at K=512. Mean test usage of plain VQ is 0.570 in the study and 0.349 in the rerun (43 % and 65 % of codes dead). That shift of 0.22 is larger than the study's EMA-vs-VQ difference (mean -0.066, per seed -0.346 to +0.146) and comparable to its factorised-vs-VQ difference (mean -0.342). Against the rerun the per-seed differences change sign: EMA -0.051, +0.193, +0.322 and factorised -0.361, -0.023, +0.020. So the K=512 ordering of plain VQ, EMA and factorised codes is within run-to-run variation. The FSQ and restart gaps stand: both use at least 99.8 % of the codes at K=512 and K=1024 in every seed, above every plain VQ run of either campaign (at most 87.1 % and 47.9 %). The normal and k-means usage effects above also hold against both sets of plain VQ runs.

## Learning rate

Every variant uses the same 3e-3, picked per variant as the lowest validation MSE in a one-seed sweep at K=512 over 3e-4, 1e-3, 3e-3 and 1e-2 (2000 steps). From [`docs/decisions.md`](docs/decisions.md), with the runs in `results/lr_sweep_cpu/` and the selection in `results/lr_selection.txt`:

| Variant | 3e-4 | 1e-3 | 3e-3 | 1e-2 |
|---|---|---|---|---|
| vq | 0.01112 | 0.00800 | 0.00667 | 0.08839 |
| ema | 0.01207 | 0.00900 | 0.00825 | 0.09111 |
| restart | 0.01306 | 0.00669 | 0.00628 | 0.08788 |
| factorized | 0.01070 | 0.00784 | 0.00704 | 0.01153 |
| fsq | 0.00736 | 0.00592 | 0.00574 | 0.08845 |

At 1e-2, vq, ema and fsq used a single code on validation (perplexity 1.0, 1 of 512 codes), restart used 5 codes (perplexity 3.2), and factorized used 13 codes (perplexity 12.5). 3e-3 is therefore an interior optimum of the grid for every variant.

## Quickstart

```bash
uv sync
uv run vqstudy smoke
uv run vqstudy train --config configs/fmnist_demo.yaml --variant ema --codebook-size 512
uv run vqstudy report --run results/demo
```

`smoke` trains all five quantisers for 20 steps on random 28x28 tensors on CPU and prints one line per variant. The demo trains on the 512-image Fashion-MNIST subset in `data/sample/` with no download and takes under a minute. It writes `metrics.csv`, `resolved_config.yaml`, `run_metadata.json` (git SHA, whether tracked files were clean and untracked files present, seed, package versions), `final.json` and `reconstructions.png` to `results/demo/`. `report` writes a health table, a usage plot and a reconstruction grid to `docs/figures/`.

The full dataset comes from `uv run vqstudy download`, which verifies the four published MD5 sums and tells you which URL to fetch by hand if the network is off.

## Reproducing the study

```bash
uv run vqstudy study --config configs/study_cpu.yaml
uv run python scripts/plot_usage_curves.py
uv run python scripts/summarize_study.py
```

The initialisation ablation uses the same scripts with a different reference variant:

```bash
uv run vqstudy study --config configs/init_ablation_cpu.yaml
uv run python scripts/summarize_study.py --study-dir results/init_ablation_cpu --out results/init_ablation_cpu/init_table.md --reference vq_uniform
uv run python scripts/plot_usage_curves.py --study-dir results/init_ablation_cpu --out docs/figures/init_usage_curves.png --reference vq_uniform
```

The study is resumable: a run counts as finished when its `final.json` exists, and a rerun skips it. Outputs go to `results/study_cpu/<variant>_K<size>_s<seed>/`. `plot_usage_curves.py` draws mean lines with min-max bands over seeds into `docs/figures/usage_curves.png`. `summarize_study.py` writes the table with paired differences against plain VQ, their per-seed ranges and d_z effect sizes.

Other configs:

- `configs/lr_sweep_cpu.yaml` runs each variant at four learning rates (3e-4, 1e-3, 3e-3, 1e-2) on one seed. `scripts/select_learning_rates.py` picks the rate with the lowest validation MSE per variant. Test metrics are not read.
- `configs/init_ablation_cpu.yaml` runs plain VQ with uniform, normal and k-means codebook initialisation (27 runs).
- `configs/study_cifar10.yaml` is the CIFAR-10 version with rFID. It needs a GPU and `uv sync --extra fid`; see the GPU note below.

The 45 runs took 6.6 h of training time in total on a shared CPU (sum of `train_seconds` in the `final.json` files). Per-step timings vary with machine load and are not comparable across variants.

The `run_metadata.json` of each of the 45 study runs records the git SHA of the run but not whether the working tree was clean. Six runs (plain VQ at K=512 and K=1024, seeds 0 to 2) record 1961710 and the other 39 record 9f01cdd. The two commits differ only in `configs/init_ablation_cpu.yaml`; `src/`, `configs/study_cpu.yaml`, `pyproject.toml` and `uv.lock` are identical.

The 27 ablation runs record six SHAs from the branch before it was rebased onto `master` (one run each at 194c8f5, 9f01cdd, ce32e54 and eb4077f, three at 2433704, twenty at ed86cdb). Each of those commits has the same tree as a commit on `master`, and `git diff <sha> 1f70009 -- src configs/init_ablation_cpu.yaml pyproject.toml uv.lock` is empty for all six, where 1f70009 is the `master` commit this write-up starts from. Later commits change `src/` in two ways, described next; neither changes training. These runs also predate the clean-tree fields: new runs record `tracked_files_clean` and `untracked_present` in `run_metadata.json`.

All committed runs were logged before a fix that snapshots the codebook before the encoder-code distances are computed. Their `encoder_to_code` and `code_to_encoder` columns for plain VQ and restart use the codebook after the optimiser step; on the smoke config the fix changes those two columns by at most 0.0031 and leaves every other column unchanged. No number in this README uses them.

## Method

```mermaid
flowchart LR
    x[image] --> E[encoder] --> P[1x1 conv] --> Q{quantiser}
    Q --> I[indices]
    Q --> R[1x1 conv] --> D[decoder] --> y[reconstruction]
    I --> H[health report]
```

The encoder is two stride-2 convolutions, a 3x3 convolution and a residual stack. Depth, width and the number of downsampling stages are configurable; images of side 28, 32 and 64 are tested. Images stay in [0, 1] and the reconstruction loss is plain MSE. The encoder, decoder and training loop are shared by all variants; the 1x1 projections around the quantiser are not. For plain VQ, EMA and restart they map the 64 encoder channels to 32 and back to the 32 the decoder takes. Factorised codes use the same 64-to-32 projection and add their own 32-to-8 and 8-to-32 projections inside the quantiser. FSQ projects the 64 channels to one channel per level, 3, 4 and 5 at K=512, 1024 and 8192, and back to 32.

| Variant | Codebook | Initialisation | What it does |
|---|---|---|---|
| `vq` | learned by gradient | uniform(-1/K, 1/K) | Codebook and commitment losses with beta = 0.25 and a straight-through estimator (van den Oord et al., 2017). |
| `ema` | moving averages | uniform(-1/K, 1/K) | Appendix A.1 of the same paper, gamma = 0.99, with Laplace smoothing added as in common implementations. |
| `restart` | learned by gradient | uniform(-1/K, 1/K) | A code whose moving-average usage falls below 0.01 per step is replaced by a random encoder output of the current batch (idea from Jukebox, Dhariwal et al., 2020). |
| `factorized` | 8-dimensional unit vectors | standard normal, l2-normalised at lookup | Project down, l2-normalise, match, project up (Yu et al., 2021). |
| `fsq` | none | no learned codebook | Round bounded channels to a few levels each; the implicit codebook is the product of the levels (Mentzer et al., 2023). Levels are [8, 8, 8], [8, 8, 4, 4] and [8, 8, 8, 4, 4] for 512, 1024 and 8192 codes. |

Choices and their reasons are in `docs/decisions.md`.

The health module (`vqstudy.health`) depends on a small `IndexSource` protocol: anything that returns indices and, optionally, the vectors it compared and its codebook. It reports usage, perplexity from aggregated counts, dead codes, and the mean distance from encoder vectors to their nearest code and from codes to their nearest vector. The two distances separate unused codes from codes that sit far from the data. They are not defined for FSQ. A test runs the module on a stub and, under `uv sync --extra lucidrains`, on `VectorQuantize` from vector-quantize-pytorch (marked `slow`).

Evaluation sums squared errors and code counts over the whole validation or test set before dividing, so a short last batch does not bias the numbers. rFID uses `pytorch-fid==0.3.0` weights with a recorded SHA-256 and is internal to this repository. There is no rFID on Fashion-MNIST because 28x28 grayscale is outside the Inception domain.

## How this differs from existing work

lucidrains' [vector-quantize-pytorch](https://github.com/lucidrains/vector-quantize-pytorch) and minyoungg's [vqtorch](https://github.com/minyoungg/vqtorch) provide several of these mitigations as library components. Huh et al. ([arXiv:2305.08842](https://arxiv.org/abs/2305.08842)) and Reyhanian and Wiskott ([arXiv:2601.22244](https://arxiv.org/abs/2601.22244)) argue for single methods or ask a different question. I compare five under one protocol and keep the full usage curve. I did not find a public source that benchmarks them together with per-step usage curves; that is a negative search result from 2026-12-03 and not exhaustive. I do not offer a new quantiser and this is not a library.

## What did not work

- EMA codebook updates did not reduce collapse at this budget. Their usage differences from plain VQ are -0.0658, -0.0645 and +0.00651 at K=512, 1024 and 8192, and at every K the per-seed difference changes sign: one seed has lower usage than plain VQ and two have higher at K=512 and K=8192, and the reverse at K=1024.
- Factorised l2-normalised codes used fewer codes than plain VQ at K=512 (-0.342, per-seed differences from -0.656 to -0.156, negative in all three seeds). The gain at K=8192 is 4.6 percentage points of usage.
- Restart did not keep the 8192-code book alive in every seed: seed 2 ends with 2154 dead codes and the variant has the widest PSNR spread in the table (22.11 +- 1.2 dB).
- A learning rate of 1e-2 collapsed vq, ema and fsq to one code in the sweep (see above).
- A standard-normal codebook made plain VQ collapse further (0.2 % to 1.2 % test usage), and a k-means codebook did not stop usage from falling below 5 % within the first 100 steps (see [Codebook initialisation](#codebook-initialisation)).

## Limitations

- Fashion-MNIST only, 28x28 grayscale, 3 seeds, one step budget. The CIFAR-10 runs are `pending`.
- The initialisation ablation covers plain VQ only. Whether a different initialisation changes the collapse of EMA is untested.
- Single-level latent, no generative prior and no sampling. An autoregressive prior over the indices is future work and a different project.
- The study uses 3e-3 for every variant, the rate with the lowest validation MSE in a one-seed sweep at K=512 (`uv run vqstudy study --config configs/lr_sweep_cpu.yaml`, then `uv run python scripts/select_learning_rates.py`). One seed and one codebook size: the choice may not be best at K=8192.
- Restart and EMA add hyperparameters and compute that the equal step budget hides. Wall-clock per step is logged in every run.
- FSQ levels are my choice of exact implicit sizes, not the paper's table.
- Training is seeded but not bitwise reproducible across machines or thread counts.
- On a GPU, install CUDA wheels first, then run CIFAR-10:

```bash
uv sync --extra fid
uv pip install --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv run --no-sync vqstudy study --config configs/study_cifar10.yaml
```

I have not tested this path on a GPU. `cu124` is an example; pick the build that matches your driver from https://download.pytorch.org/whl/. CIFAR-10 comes from [the University of Toronto page](https://www.cs.toronto.edu/~kriz/cifar.html); torchvision checks the archive MD5 `c58f30108f718f92721af3b95e74349a`, which matches the one on that page. The page states no licence and asks users to cite Krizhevsky (2009).

## Development

```bash
uv sync --all-extras
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run pytest
```

## References

- van den Oord, Vinyals, Kavukcuoglu (2017). Neural discrete representation learning. [arXiv:1711.00937](https://arxiv.org/abs/1711.00937).
- Dhariwal et al. (2020). Jukebox: a generative model for music. [arXiv:2005.00341](https://arxiv.org/abs/2005.00341).
- Yu et al. (2021). Vector-quantized image modeling with improved VQGAN. [arXiv:2110.04627](https://arxiv.org/abs/2110.04627).
- Mentzer et al. (2023). Finite scalar quantization: VQ-VAE made simple. [arXiv:2309.15505](https://arxiv.org/abs/2309.15505).
- Huh, Cheung, Agrawal, Isola (2023). Straightening out the straight-through estimator. [arXiv:2305.08842](https://arxiv.org/abs/2305.08842).
- Reyhanian and Wiskott. Is hierarchical quantization essential for optimal reconstruction? [arXiv:2601.22244](https://arxiv.org/abs/2601.22244).
- Heusel et al. (2017). GANs trained by a two time-scale update rule converge to a local Nash equilibrium. [arXiv:1706.08500](https://arxiv.org/abs/1706.08500).
- Krizhevsky (2009). Learning multiple layers of features from tiny images. Technical report, University of Toronto.
