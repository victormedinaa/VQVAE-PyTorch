# Design decisions

## Reconstruction loss is plain MSE on [0, 1] images

Context: the original trainer divided the squared error by `torch.var(data)` of the current batch. The objective scale then changed from batch to batch, the validation number was not comparable across runs, and it would have confounded any comparison between quantisers.

Options: keep the normalisation; divide by a fixed dataset variance as in the original paper's setup; use plain MSE.

Choice: plain MSE on images scaled to [0, 1], with no `Normalize` transform. The decoder output is unbounded and is compared with the image directly.

Consequence: losses are not comparable with the earlier runs of this repository, which had none stored. MSE, and later PSNR and SSIM, are reported on [0, 1] images. Validation MSE is the sum of squared errors over the set divided by the element count, so a short last batch is not over-weighted.

## Single-level model, no "Hierarchical" claim

Context: the old title said Hierarchical, but the model has one latent level.

Choice: the project is a single-level VQ-VAE. VQ-VAE-2 is not implemented and is not claimed.

## CPU PyTorch wheels on Linux

Context: unpinned `torch` resolved to an arbitrary CUDA build.

Choice: `uv` pulls torch and torchvision from the PyTorch CPU index on Linux and records them in `uv.lock`. A GPU run needs the default index; I will document the override with the CIFAR-10 commands.

## One quantiser interface, five implementations

Context: the study compares five mitigations and must hold the encoder, decoder, optimiser and budget fixed.

Options: one class with flags; a base class with overrides; a `Quantizer` Protocol with a single `forward(z) -> QuantizerOutput` and a registry keyed by the config name.

Choice: the Protocol and registry in `quantizers/`. `QuantizerOutput` is a frozen dataclass with the quantised tensor, indices, named losses, batch perplexity and usage, plus the vectors and codebook it compared when they exist. The restart variant wraps the plain quantiser instead of subclassing it.

Consequence: a sixth variant is one new module and one registry line. A contract test runs every registered variant through the same shape, range, gradient and eval-mode checks.

## Shared 1x1 convolutions around the quantiser

Context: FSQ needs a handful of channels, the others need `embedding_dim`.

Choice: every variant gets a 1x1 `pre_quant` convolution to the channels its quantiser expects and a 1x1 `post_quant` convolution back to `embedding_dim`, so the encoder and decoder are identical across variants. The factorised variant adds its own projections inside the quantiser, as ViT-VQGAN does.

Consequence: plain VQ carries one redundant 1x1 convolution. That is the price of an identical decoder.

## EMA update: appendix numbering and Laplace smoothing

I read the appendix of arXiv:1711.00937. Appendix A.1 gives the moving-average update in Eqs. 6 to 8 with gamma = 0.99 and does not mention Laplace smoothing. The smoothing `(N_i + eps) / (n + K eps) * n` comes from the widely used reference implementation, not from the paper. The docstring says so. Counts start at one and sums at the initial codebook so early updates blend the initial codes with the data.

## Dead-code restart rule

Context: the brief asks for a stated rule.

Choice: each code keeps a moving average (decay 0.99) of its per-step assignment count. A code is dead when the average is below 0.01, that is, used less than once per 100 steps on average. Dead codes are overwritten by vectors drawn with replacement from the current batch of encoder outputs, and their average is reset to 1. The averages start at 1, so the first restart cannot happen before about 460 steps. The codebook is trained by gradient and the Adam moments of restarted rows are not reset.

Consequence: restart is the only variant that changes the codebook outside the optimiser. Its cost per step is one bincount and one comparison.

## Factorised codes

Codes have 8 dimensions, are l2-normalised together with the projected encoder vector, and are matched by Euclidean distance on the unit sphere, which equals cosine matching. Output rows are the normalised codes passed through a 1x1 convolution. I took the idea from ViT-VQGAN (arXiv:2110.04627); I did not reproduce its other changes.

## FSQ levels per codebook size

The FSQ paper (arXiv:2309.15505) recommends in its Table 1 level sets that approximate powers of two, for example [8, 5, 5, 5] for about 1000 codes, and its ablation lists [8, 8, 8] for 512. It does not list a set for 8192. I use [8, 8, 8] (512), [8, 8, 4, 4] (1024) and [8, 8, 8, 4, 4] (8192). These are my choice of exact implicit sizes and are not taken from the paper's table, apart from [8, 8, 8]. Levels must be at least 3 because the paper's even-level shift is undefined for 2 with its epsilon.

## Usage and dead codes are windowed, evaluation uses the whole set

Context: a batch of 64 images of 28x28 gives 3136 vectors, fewer than K = 8192, so batch usage is low for any quantiser.

Choice: during training, usage, perplexity and dead codes come from the code histogram accumulated over the steps since the previous log row (`log_every`). Distances come from the last batch of that window. At test time all three come from one histogram over the whole test set, never from averaged batch values. Dead code means a code with no assignment in that window or set.

## Plain-VQ initialisation ablation

Initial scales are uniform(-1/K, 1/K), a standard normal, and k-means centroids of the first training batch (10 Lloyd iterations from random batch vectors). The setting exists only for plain VQ, and the config rejects it for the other variants.

## Learning rate per variant

Context: restart and EMA add hyperparameters and compute, so one shared learning rate may favour plain VQ.

Choice: step count, batch size and optimiser are fixed. `configs/lr_sweep_cpu.yaml` runs each variant at four learning rates (3e-4, 1e-3, 3e-3, 1e-2) on the held-out validation split with one seed; the study config takes the learning rate with the lowest validation MSE per variant. Wall-clock per step is logged for every run (`seconds` column).

Consequence: the sweep run on 2026-12-12 selected 3e-3 for all five variants. Validation MSE at K=512, seed 0, 2000 steps:

| Variant | 3e-4 | 1e-3 | 3e-3 | 1e-2 |
|---|---|---|---|---|
| vq | 0.01112 | 0.00800 | 0.00667 | 0.08839 |
| ema | 0.01207 | 0.00900 | 0.00825 | 0.09111 |
| restart | 0.01306 | 0.00669 | 0.00628 | 0.08788 |
| factorized | 0.01070 | 0.00784 | 0.00704 | 0.01153 |
| fsq | 0.00736 | 0.00592 | 0.00574 | 0.08845 |

At 1e-2, vq, ema and fsq used a single code on validation (perplexity 1.0, 1 of 512 codes), restart used 5 codes (perplexity 3.2), and factorized used 13 codes (perplexity 12.5). 3e-3 is therefore an interior optimum of the grid for every variant. `configs/study_cpu.yaml` sets it per variant.

## rFID weights

`pytorch-fid==0.3.0` downloads `pt_inception-2015-12-05-6726825d.pth` from the pytorch-fid release page. I computed its SHA-256 locally on 2026-12-03: `6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2`. `vqstudy.fid` checks the cached file against it before use. The scores are internal to this repository and not comparable to published rFID. No rFID is computed on Fashion-MNIST.

## Fashion-MNIST source

The downloader uses the S3 mirror listed in the zalandoresearch/fashion-mnist README and verifies the four published MD5 sums. The last 5000 training images form the validation split; the official test set is used only for the final evaluation.

## CIFAR-10 source

Torchvision downloads `cifar-10-python.tar.gz` from the University of Toronto page and checks its MD5 `c58f30108f718f92721af3b95e74349a`, which is the sum listed on that page (checked 2026-12-03). The page states no licence and asks users to cite Krizhevsky (2009). CIFAR-10 results stay `pending` until a GPU run.

## Own Frechet distance

`pytorch-fid==0.3.0` calls `scipy.linalg.sqrtm(..., disp=False)`, which the current SciPy rejects. I use its Inception network and weights and compute the Frechet distance in `vqstudy.fid.frechet_distance`, tested against a closed form for diagonal covariances.
