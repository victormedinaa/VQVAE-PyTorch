# vqstudy

[![ci](https://github.com/victormedinaa/VQVAE-PyTorch/actions/workflows/ci.yml/badge.svg)](https://github.com/victormedinaa/VQVAE-PyTorch/actions/workflows/ci.yml)

A single-level VQ-VAE in PyTorch, being built into an equal-budget comparison of codebook-collapse mitigations.

## Question

Which mitigation keeps a VQ-VAE codebook in use at the same step budget, encoder and optimiser: plain VQ, EMA updates, dead-code restarts, factorised l2-normalised codes, or FSQ? I want the answer as code usage and perplexity curves over training, not only a final number.

Status: only plain VQ with a straight-through estimator and commitment cost 0.25 is implemented. The four other variants, the health diagnostics, the evaluation metrics and the study itself are not written yet. No results exist.

| Result | Value |
|---|---|
| Fraction of codes used over training, 5 variants x 3 codebook sizes, Fashion-MNIST | pending |
| Test PSNR, SSIM, perplexity, dead codes per variant | pending |
| CIFAR-10 rFID | pending |

## Quickstart

```bash
uv sync
uv run vqstudy smoke
```

`smoke` trains 20 steps on random 28x28 tensors on CPU, prints loss, VQ loss and perplexity, and writes `resolved_config.yaml` and `reconstructions.png` to `results/smoke/`. Configs are YAML files validated by pydantic; see `configs/`. CIFAR-10 training needs a download:

```bash
uv run vqstudy train --config configs/cifar10.yaml
```

The lock file pins CPU wheels of PyTorch on Linux, and CI runs on CPU.

### Optional GPU install

For CIFAR-10 training on a CUDA machine, replace the CPU wheels with CUDA wheels from the PyTorch index. Pick the CUDA version (`cu124` below) that matches your driver; the available builds are listed at https://download.pytorch.org/whl/.

```bash
uv sync
uv pip install --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv run --no-sync vqstudy train --config configs/cifar10.yaml
```

`--no-sync` stops `uv run` from restoring the locked CPU wheels. I have not tested this path on a GPU.

## Method

The encoder downsamples by 4 with two stride-2 convolutions and a residual stack. A 1x1 convolution projects to the code dimension, each position is replaced by its nearest codebook row, and the decoder upsamples back. The loss is

L = MSE(x, x_hat) + ||sg[z] - e||^2 + 0.25 ||z - sg[e]||^2

where sg is stop-gradient. Gradients pass through the quantiser by the straight-through estimator (van den Oord et al., 2017). Images stay in [0, 1] and the reconstruction term is plain MSE; I removed an earlier division by the per-batch variance, see `docs/decisions.md`.

Random smoke inputs with the default tiny codebook initialisation, uniform in (-1/K, 1/K), gave a perplexity of 1.00 at steps 10 to 20 of the smoke run. That is the collapse the study is meant to measure, seen here on noise only.

## Related work

lucidrains' [vector-quantize-pytorch](https://github.com/lucidrains/vector-quantize-pytorch) and [vqtorch](https://github.com/minyoungg/vqtorch) provide several of these mitigations as library components. Huh et al. ([arXiv:2305.08842](https://arxiv.org/abs/2305.08842)) and Reyhanian and Wiskott ([arXiv:2601.22244](https://arxiv.org/abs/2601.22244)) argue for single methods or ask a different question. This repository will compare five under one protocol. I did not find a public source that benchmarks them together with per-step usage curves; that is a negative search result from 2026-12-03 and not exhaustive.

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run pytest
```

## Limitations

Single-level latent only. No generative prior and no sampling code. Images must have a side divisible by 4.

## References

- van den Oord, Vinyals, Kavukcuoglu (2017). Neural discrete representation learning. [arXiv:1711.00937](https://arxiv.org/abs/1711.00937).
- Huh, Cheung, Agrawal, Isola (2023). Straightening out the straight-through estimator. [arXiv:2305.08842](https://arxiv.org/abs/2305.08842).
- Mentzer et al. (2023). Finite scalar quantization: VQ-VAE made simple. [arXiv:2309.15505](https://arxiv.org/abs/2309.15505).
