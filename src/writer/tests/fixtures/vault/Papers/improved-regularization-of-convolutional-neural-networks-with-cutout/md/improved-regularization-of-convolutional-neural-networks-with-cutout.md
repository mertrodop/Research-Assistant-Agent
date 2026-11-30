---
title: Improved Regularization of Convolutional Neural Networks with Cutout
source_pdf: Papers/improved-regularization-of-convolutional-neural-networks-with-cutout/raw/improved-regularization-of-convolutional-neural-networks-with-cutout.pdf
sha256: fixture
pages: 8
verified_pages: 8
status: verified
metadata: verified
engines:
  docling: 8
  granite: 0
  vlm: 0
  text_layer: 0
created_at: '2026-11-27T00:00:00+00:00'
tags:
- ocr
- verified
figures: 0
figure_files: []
figure_readings: 0
code:
- https://github.com/uoguelph-mlrg/Cutout
authors:
- Terrance DeVries
- Graham W. Taylor
year: '2017'
venue: arXiv cs.CV
doi: ''
arxiv_id: '1708.04552'
---
# Improved Regularization of Convolutional Neural Networks with Cutout

<!-- fixture: hand-made in the format of origin/ocr_pipeline notes. The body holds only the
quotes that origin/reprodction_pipeline:reproducer/evals/cutout/spec.json took from the paper. -->

## 4.1. Experimental Setup

we train for 200 epochs with batches of 128 images using SGD, Nesterov momentum of 0.9, weight decay of 5e-4.

The learning rate is initially set to 0.1 and scheduled to decrease by a factor of 5x after each of the 60th, 120th, and 160th epochs.

a cutout size of 16 × 16 pixels to use on CIFAR-10 and a cutout size of 8 × 8 pixels for CIFAR-100.

## Table 1

Results averaged over five runs.

ResNet18 + cutout 9.31 ± 0.18 3.99 ± 0.13 34.98 ± 0.29 21.96 ± 0.24 -
