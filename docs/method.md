# Method — PTPAI in detail

This document expands on the PTPAI framework: the architecture, the four
objective terms, and the three custom mechanisms (MK-MMSD, the weighting block,
and RF-Mixup). It mirrors the structure of the paper's Section 4.

![PTPAI framework](../assets/ptpai_framework.png)

---

## 1. Setting

We have a labeled **source domain** of synthetic faults
`Ds = {(x_s,i, y_s,i)}` and an unlabeled **target domain** of real signals
`Dt = {x_t,j}`. The two are drawn from different distributions (`ps ≠ pt`,
domain shift), the target label space is a **subset** of the source (partial
set), and the target is **dominated by the healthy class** (imbalance). The goal
is to train a classifier that works on the real target without any target
labels.

---

## 2. Architecture blocks

The network is a shared CNN feature extractor `f` feeding several heads
(layer sizes are reproduced from the paper's Table 1):

| Part | Layers | Notes |
|---|---|---|
| **Feature extractor** | 4× (Conv → BN → ReLU → pool), kernels 16→32→64→128 | GAP after the last conv |
| **MK-MMSD branch** | FC1 (256) → FC2 (128) | discrepancy computed on both layers |
| **Label classifier** | FC3 → Softmax | outputs class `y` |
| **Auxiliary** | FC4 (256) → FC5 (128) → FC6 Leaky-Softmax | estimates source-instance weights |
| **CDAN discriminator** | FC7 (256) → FC8 (128) → FC9 → Softmax(2) | adversarial domain head |

The input to every branch is the **full-wave rectified envelope spectrum** of
the vibration signal, in both domains.

---

## 3. MK-MMSD — matching mean *and* variance

Classic **MMD** aligns two distributions by matching their **means** in a
Reproducing Kernel Hilbert Space (RKHS); **CORAL** aligns covariances but
assumes linearity. Each captures only part of the story.

**MK-MMSD** (Multi-Kernel Maximum Mean *Square* Discrepancy) instead uses the
tensor product of the kernel feature map with itself, so the statistic responds
to **both the mean and the variance** of the distributions. Using a tensor
product in place of the raw inner product preserves the operating behavior of
MMD while keeping the computation tractable.

To capture both low- and high-order moments, the kernel is a **linear
combination of multiple Gaussian kernels** of different bandwidths
(`{0.001, 0.01, 1, 10, 100}` in the experiments). The discrepancy is evaluated
on **two** fully connected layers (FC1 and FC2) and summed.

> **Ablation takeaway:** swapping MK-MMD for MK-MMSD raises the mean F1-score by
> 0.50 (CWRU) and 0.43 (JNU) — variance information matters for vibration data.

---

## 4. Weighting block — surviving the partial-set problem

When the source contains classes the target never has ("outlier classes"),
naive alignment causes **negative transfer**. Because the target is unlabeled,
you can't simply delete those classes — you have to *discover* them. PTPAI uses
three coordinated weights:

- **Class-level weight `ω_c`** — average the source-trained classifier's
  predictions over all target samples; outlier classes get tiny average mass and
  hence a low weight, after normalization by the max.
- **Source-instance weight `ω_si`** — an auxiliary discriminator (helped by an
  auxiliary *leaky-softmax* classifier that injects label knowledge) scores how
  "target-like" each source sample is. Outlier-class samples get weights near 0.
- **Target-instance weight `ω_tj`** — each target sample is weighted by its max
  predicted class probability, down-weighting abnormal/uncertain target samples.

These weights enter the classification, CDAN, and MK-MMSD losses, so outlier
classes stop dragging the alignment.

![Class weight assignment](../assets/class_weights.png)

*PTPAI (a, d) drives outlier-class weights (cyan) close to 0 while keeping
shared classes (yellow) near 1, even when two outlier classes are present —
where the baselines leak substantial weight to outliers.*

---

## 5. RF-Mixup — surviving class imbalance

Standard **Mixup** interpolates a feature pair and their labels with the **same**
factor `λ`. On imbalanced data this keeps generated samples biased toward the
majority class, diluting minority features.

**RF-Mixup** decouples the two factors:

- features are mixed with `λ_e` drawn from a β distribution (as usual);
- the **label** factor `λ_y` is set adaptively from the **class-count ratio**
  `n_i / n_j` against a decision boundary `m`, so that when one class is the
  minority, the soft label is pushed toward it.

Concretely, with 1200 majority vs. 24 minority samples and `λ_e = 0.8`, ordinary
Mixup would label the blend 80% majority / 20% minority; RF-Mixup flips this to
20% / 80%, shifting the decision boundary to protect the minority fault type.
The mixed features feed the CDAN module.

> **Ablation takeaways:**
> - RF-Mixup beats Mixup, Manifold Mixup, and CutMix on F1 across the tested
>   tasks/balance rates.
> - Performance is stable for β shape parameters from `β(0.5, 0.5)` to `β(2, 2)`
>   and for decision boundary `m` in `[0.3, 0.9]`; it degrades only for very
>   large shape parameters (mixing collapses toward 0.5) or very small `m`.

---

## 6. Training objective

The total loss combines four terms:

```
L_total = L_C  −  μ · L_CDAN  +  γ · L_MK-MMSD  +  L_Aux
```

- **`L_C`** — class-weighted cross-entropy on the source.
- **`L_CDAN`** — conditional adversarial domain loss (maximized w.r.t. the
  feature extractor via the sign), with RF-Mixup features added.
- **`L_MK-MMSD`** — the weighted multi-kernel discrepancy of Section 3.
- **`L_Aux`** — auxiliary classifier + discriminator losses driving `ω_si`.

Trade-off coefficients `μ` and `γ` are tuned by grid search; the paper reports
the optimum at **μ = 1, γ = 0.05** (b-accuracy peaks at 86.18% on the balanced
CWRU task). Optimization uses Adam with a decaying learning rate
`η = lr0 / (1 + 10·i)^0.75`, `lr0 = 0.002`, Xavier init, 200 epochs, batch 128.

---

## 7. Evaluation metrics

Because the target is imbalanced, plain accuracy is misleading. The paper uses:

- **Balanced accuracy** = ½ (sensitivity + specificity), giving equal weight to
  each class.
- **F1-score** = 2·TP / (2·TP + FP + FN).

All reported numbers are averages over **10 repeated runs**; data is split
80% / 10% / 10% (train / val / test).
