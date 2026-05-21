# The three real-world challenges

Most academic fault-diagnosis benchmarks quietly assume you have clean, labeled,
balanced data with matching class sets across domains. Industry almost never
does. This document lays out the three gaps PTPAI is built to close, and why
standard methods fail on them.

---

## 1. Lack of real labeled fault data

In practice, labeled fault data is scarce: labeling takes time, money, and
domain expertise, and you often simply cannot run a real bearing to failure to
collect it. Training only on whatever little real fault data exists leads to
domain shift, poor generalization, and unreliable decision boundaries.

**The synthetic-data workaround — and its own limits.** Physics-informed models
can simulate vibration signals for various operating conditions, but synthetic
data has well-known weaknesses: it needs accurate operational knowledge to be
realistic, its distribution differs from real data, it fails to capture the
richness of real signals, and building an accurate model for *every* bearing is
impractical.

**PTPAI's stance.** Generate synthetic faults from *real healthy* signals (which
*are* easy to collect early in a machine's life), so the synthetic data inherits
machine-specific characteristics and noise — then close the residual gap to real
unlabeled data with unsupervised domain adaptation rather than chasing a perfect
physical model.

---

## 2. Imbalanced class distribution

In the target domain, faulty data is heavily outnumbered by healthy data — rare
faults may be barely present. Standard domain-adaptation methods assume
class-wise balance across domains, which is almost never true here.

**What goes wrong:**

- the classifier's **decision boundary is biased** toward the dominant healthy
  class;
- the model **overfits to healthy signals**;
- standard accuracy becomes an **unreliable performance metric**;
- not knowing the target's class distribution or imbalance level further hurts
  generalization.

Regularizers like Mixup, Manifold Mixup, and CutMix help in mild cases but lose
effectiveness under **extreme** imbalance, because uniform mixing keeps
interpolating majority-class pairs and dilutes minority features.

**PTPAI's response:** [RF-Mixup](method.md#5-rf-mixup--surviving-class-imbalance)
re-weights the mixed label toward the minority class, shifting the boundary to
give rare faults room.

---

## 3. Partial-set problem (missing classes)

Conventional domain adaptation is designed for **closed-set** diagnosis, where
source and target share the *same* label set. Reality is usually
**partial-set**: the target contains only a subset of the source's classes. The
source therefore has "outlier" classes the target never produces.

**What goes wrong:** because the target is unlabeled, you can't tell which source
classes are the outliers. Aligning blindly causes **negative transfer** (the
model warps features to match classes that don't exist in the target), **feature
dilution**, and **label-space uncertainty**.

**PTPAI's response:** the
[weighting block](method.md#4-weighting-block--surviving-the-partial-set-problem)
estimates class- and instance-level weights and drives outlier-class influence
toward zero, so adaptation concentrates on the genuinely shared classes.

---

## Why an *integrated* method is needed

These challenges are usually studied in isolation:

- domain-adaptation work assumes balanced, complete class sets;
- imbalance work ignores domain shift;
- partial-set work ignores imbalance and real-vs-synthetic gaps;
- physics-informed work often neglects both imbalance and partial-set issues.

PTPAI is, to the authors' knowledge, the **first** to address physics-informed
synthetic data generation, the partial-set problem, **and** class imbalance
**simultaneously** in one framework.
