# PTPAI — Partial-Imbalance Robust Domain Adaptation for Bearing Fault Diagnosis

> A physics-informed deep learning framework for diagnosing rolling-element
> bearing faults when **labeled fault data is unavailable**, **fault classes are
> missing**, and **class distributions are severely imbalanced** — the three
> conditions that break most conventional domain-adaptation methods in the field.

📄 **Paper:** *A partial-imbalance robust domain adaptation framework for bearing
fault diagnosis using physics-informed deep learning*
*Measurement* **257** (2026) 118890 · [doi:10.1016/j.measurement.2025.118890](https://doi.org/10.1016/j.measurement.2025.118890)

👥 Mohammadreza Kavianpour, Parisa Kavianpour, Amin Ramezani, Mohammad T. H. Beheshti

---

## TL;DR

Real industrial bearings rarely give you clean, labeled, balanced fault data.
You usually have plenty of **healthy** vibration signals and very little — or
nothing — for the actual faults you care about. **PTPAI** tackles this by:

1. **Generating synthetic faults** from healthy signals using bearing physics,
   so no real labeled fault data is required in the source domain.
2. **Aligning** that synthetic source with real, unlabeled target data through a
   hybrid domain-adaptation scheme built around a new **MK-MMSD** discrepancy
   metric (matches *both* mean and variance, not just the mean).
3. **Surviving missing classes** (partial-set) with a self-adaptive
   class- and instance-level **weighting block** that suppresses outlier classes.
4. **Surviving class imbalance** with **RF-Mixup**, a re-balanced feature mixup
   that pushes decision boundaries toward minority fault classes.

Validated on the **CWRU** and **JNU** benchmark datasets, PTPAI consistently
outperforms state-of-the-art baselines across imbalance levels down to **1%**
and across partial-set tasks with up to 3 missing classes.

> ⚠️ **Status — documentation & resources only.** This repository currently hosts
> the method overview, problem framing, figures, and dataset pointers. The
> training code is not yet public. See [Roadmap](#roadmap).

---

## The framework

![PTPAI framework](assets/ptpai_framework.png)

*Overall architecture. A shared CNN feature extractor `f` feeds five
coordinated blocks: the MK-MMSD alignment branch (FC1–FC2, source/target), the
label classifier (FC3), the auxiliary classifier/discriminator (FC4–FC6) that
estimates source-instance weights, and the CDAN discriminator (FC7–FC9) fed by
RF-Mixup features. Class-, source-instance-, and target-instance weights
(ω_c, ω_si, ω_tj) modulate every loss term.*

A more detailed walkthrough of each block lives in
[`docs/method.md`](docs/method.md).

---

## Why this is hard — the three real-world challenges

| Challenge | What goes wrong | How PTPAI responds |
|---|---|---|
| **No labeled fault data** | Manual labeling is slow, costly, expert-dependent; models trained on synthetic data alone degrade on real signals. | Physics-informed synthetic generation from healthy signals + unsupervised alignment to real unlabeled data. |
| **Imbalanced classes** | Target data is dominated by the healthy class; rare faults are under-represented, biasing the decision boundary. | **RF-Mixup** re-weights mixed labels toward the minority class. |
| **Partial-set (missing classes)** | Source has classes the target never contains → "negative transfer" pulls features the wrong way. | **Weighting block** drives outlier-class weights toward 0. |

Full discussion in [`docs/challenges.md`](docs/challenges.md).

---

## Two key ideas, visually

### RF-Mixup — re-balanced feature mixup

![RF-Mixup concept](assets/rf_mixup_concept.png)

Standard Mixup interpolates features and labels with the *same* factor, so
generated samples stay biased toward the majority class. RF-Mixup **decouples**
the feature- and label-mixing factors and reassigns the soft label toward the
minority class when the class-count ratio crosses a decision boundary `m`. The
net effect: the decision boundary shifts to give rare fault types room, which
the ablations show is decisive at extreme (1%) imbalance.

### The weighting block in action

![Class weight assignment](assets/class_weights.png)

Per-class weights learned by PTPAI (a, d) versus two baselines (b, c, e, f) on
partial-set tasks. **Yellow = shared classes, cyan = outlier classes.** PTPAI
pushes outlier-class weights close to 0 (e.g. ORF in panel a), so the model
focuses adaptation on the genuinely shared classes instead of being dragged by
classes the target never sees.

---

## Headline results

Reported as the paper's own summary of gains over baselines:

- **MK-MMSD vs. MK-MMD:** mean F1-score improves by **0.50** (CWRU) and **0.43**
  (JNU) by matching variance as well as mean in the RKHS.
- **RF-Mixup:** improves the framework's F1-score by **at least 1.3%** across
  every evaluated scenario, and beats Mixup / Manifold Mixup / CutMix in the
  ablation.
- **Robustness to imbalance:** when the balance rate drops from full to 1% on
  the closed-set CWRU task, the SDSAN baseline's F1 falls by **10.21%**, while
  PTPAI falls by only **1.65%**.
- **Statistical significance:** across 9 methods and 28 transfer tasks, a
  Friedman + post-hoc Nemenyi test (critical distance 2.27, α = 0.05) ranks
  PTPAI **first** on both b-accuracy and F1 for CWRU and JNU.

See [`docs/method.md`](docs/method.md) for the metrics (balanced-accuracy, F1)
and evaluation protocol.

---

## Datasets

PTPAI is evaluated on two public benchmarks. **No data is redistributed here** —
see [`docs/datasets.md`](docs/datasets.md) for sources, the four health states
(NC / IRF / BF / ORF), and the partial-set / imbalance task definitions.

| Dataset | Bearing | Sampling | Health states |
|---|---|---|---|
| **CWRU** | Drive-end test rig | 12 kHz | NC, IRF, BF, ORF |
| **JNU** | Single-row spherical roller | 50 kHz | NC, IRF, ORF, BF |

---

## Repository contents

```
.
├── README.md               # you are here
├── assets/                 # figures extracted from the paper
├── docs/
│   ├── method.md           # architecture, losses, MK-MMSD, RF-Mixup, weighting
│   ├── challenges.md       # the three real-world challenges, in depth
│   └── datasets.md         # CWRU & JNU + transfer-task design
├── CITATION.cff            # machine-readable citation
└── LICENSE                 # docs/figures license
```

---

## Roadmap

- [x] Method overview, problem framing, and figures
- [x] Dataset documentation and transfer-task design
- [ ] Reference implementation (PyTorch) of the PTPAI framework
- [ ] Synthetic data generation utility
- [ ] Reproduction scripts for CWRU / JNU experiments
- [ ] Pre-trained checkpoints

---

## Citation

If you find this work useful, please cite the paper (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{kavianpour2026ptpai,
  title   = {A partial-imbalance robust domain adaptation framework for bearing
             fault diagnosis using physics-informed deep learning},
  author  = {Kavianpour, Mohammadreza and Kavianpour, Parisa and
             Ramezani, Amin and Beheshti, Mohammad T. H.},
  journal = {Measurement},
  volume  = {257},
  pages   = {118890},
  year    = {2026},
  doi     = {10.1016/j.measurement.2025.118890}
}
```
  
---

## License & figures

Text and documentation in this repository are released under the terms in
[`LICENSE`](LICENSE). The figures in `assets/` are reproduced from the published
article (© 2025 Elsevier Ltd.) and are included here solely to document and
explain the authors' own work; all rights remain with the copyright holder.
