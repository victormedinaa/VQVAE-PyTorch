# vqstudy

[![ci](https://github.com/victormedinaa/VQVAE-PyTorch/actions/workflows/ci.yml/badge.svg)](https://github.com/victormedinaa/VQVAE-PyTorch/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)

An equal-budget comparison of five codebook-collapse mitigations for VQ-VAEs, with a small codebook-health report that works on any quantiser that returns indices.

## Question

Which mitigation keeps a VQ-VAE codebook in use at the same encoder, optimiser, step budget and seed set: plain VQ, EMA updates, dead-code restarts, factorised l2-normalised codes, or FSQ? I want the answer as code usage and perplexity over training steps, not only as a final number.

The study grid is 5 variants x codebook sizes {512, 1024, 8192} x 3 seeds on Fashion-MNIST, run on CPU. The implementation, tests and configs are done. The full grid has not been run yet, so every result below is `pending`.

| Result | Value |
|---|---|
| Fraction of codes used over training, 5 variants x 3 sizes, Fashion-MNIST | pending |
| Test PSNR, SSIM, MSE, perplexity, usage, dead codes, mean and std over 3 seeds | pending |
| Paired effect against plain VQ with bootstrap 95 % interval | pending |
| Plain VQ initialisation ablation (uniform, normal, k-means) | pending |
| CIFAR-10 rFID, PSNR, usage (needs a GPU) | pending |

With n = 3 seeds the comparison will be descriptive. I will report ranges and effect sizes and no p-values.

## Quickstart

```bash
uv sync
uv run vqstudy smoke
uv run vqstudy train --config configs/fmnist_demo.yaml --variant ema --codebook-size 512
uv run vqstudy report --run results/demo
```

`smoke` trains all five quantisers for 20 steps on random 28x28 tensors on CPU and prints one line per variant. The demo trains on the 512-image Fashion-MNIST subset in `data/sample/` with no download and takes under a minute. It writes `metrics.csv`, `resolved_config.yaml`, `run_metadata.json` (git SHA, seed, package versions), `final.json` and `reconstructions.png` to `results/demo/`. `report` writes a health table, a usage plot and a reconstruction grid to `docs/figures/`.

The full dataset comes from `uv run vqstudy download`, which verifies the four published MD5 sums and tells you which URL to fetch by hand if the network is off.

## Reproducing the study

```bash
uv run vqstudy study --config configs/study_cpu.yaml
uv run python scripts/plot_usage_curves.py
uv run python scripts/summarize_study.py
```

The study is resumable: a run counts as finished when its `final.json` exists, and a rerun skips it. Outputs go to `results/study_cpu/<variant>_K<size>_s<seed>/`. `plot_usage_curves.py` draws mean lines with min-max bands over seeds into `docs/figures/usage_curves.png`. `summarize_study.py` writes the table with paired differences against plain VQ, bootstrap intervals and d_z effect sizes.

Other configs:

- `configs/lr_sweep_cpu.yaml` runs each variant at four learning rates (3e-4, 1e-3, 3e-3, 1e-2) on one seed. `scripts/select_learning_rates.py` picks the rate with the lowest validation MSE per variant. Test metrics are not read.
- `configs/init_ablation_cpu.yaml` runs plain VQ with uniform, normal and k-means codebook initialisation.
- `configs/study_cifar10.yaml` is the CIFAR-10 version with rFID. It needs a GPU and `uv sync --extra fid`; see the GPU note below.

CPU timing was measured on 300-step runs and is recorded with the other pending runs in my notes, not here, because the full study has not run.

## Method

```mermaid
flowchart LR
    x[image] --> E[encoder] --> P[1x1 conv] --> Q{quantiser}
    Q --> I[indices]
    Q --> R[1x1 conv] --> D[decoder] --> y[reconstruction]
    I --> H[health report]
```

The encoder is two stride-2 convolutions, a 3x3 convolution and a residual stack. Depth, width and the number of downsampling stages are configurable; images of side 28, 32 and 64 are tested. Images stay in [0, 1] and the reconstruction loss is plain MSE. Only the quantiser changes between variants.

| Variant | Codebook | What it does |
|---|---|---|
| `vq` | learned by gradient | Codebook and commitment losses with beta = 0.25 and a straight-through estimator (van den Oord et al., 2017). |
| `ema` | moving averages | Appendix A.1 of the same paper, gamma = 0.99, with Laplace smoothing added as in common implementations. |
| `restart` | learned by gradient | A code whose moving-average usage falls below 0.01 per step is replaced by a random encoder output of the current batch (idea from Jukebox, Dhariwal et al., 2020). |
| `factorized` | 8-dimensional unit vectors | Project down, l2-normalise, match, project up (Yu et al., 2021). |
| `fsq` | none | Round bounded channels to a few levels each; the implicit codebook is the product of the levels (Mentzer et al., 2023). Levels are [8, 8, 8], [8, 8, 4, 4] and [8, 8, 8, 4, 4] for 512, 1024 and 8192 codes. |

Choices and their reasons are in `docs/decisions.md`.

The health module (`vqstudy.health`) depends on a small `IndexSource` protocol: anything that returns indices and, optionally, the vectors it compared and its codebook. It reports usage, perplexity from aggregated counts, dead codes, and the mean distance from encoder vectors to their nearest code and from codes to their nearest vector. The two distances separate unused codes from codes that sit far from the data. They are not defined for FSQ. A test runs the module on a stub and, under `uv sync --extra lucidrains`, on `VectorQuantize` from vector-quantize-pytorch (marked `slow`).

Evaluation sums squared errors and code counts over the whole validation or test set before dividing, so a short last batch does not bias the numbers. rFID uses `pytorch-fid==0.3.0` weights with a recorded SHA-256 and is internal to this repository. There is no rFID on Fashion-MNIST because 28x28 grayscale is outside the Inception domain.

## How this differs from existing work

lucidrains' [vector-quantize-pytorch](https://github.com/lucidrains/vector-quantize-pytorch) and minyoungg's [vqtorch](https://github.com/minyoungg/vqtorch) provide several of these mitigations as library components. Huh et al. ([arXiv:2305.08842](https://arxiv.org/abs/2305.08842)) and Reyhanian and Wiskott ([arXiv:2601.22244](https://arxiv.org/abs/2601.22244)) argue for single methods or ask a different question. I compare five under one protocol and keep the full usage curve. I did not find a public source that benchmarks them together with per-step usage curves; that is a negative search result from 2026-12-03 and not exhaustive. I do not offer a new quantiser and this is not a library.

## Limitations

- No results yet. The README tables stay `pending` until the committed scripts have run on real outputs.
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
