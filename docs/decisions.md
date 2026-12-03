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
