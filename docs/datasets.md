# Datasets

PTPAI is evaluated on two widely used public bearing-vibration benchmarks. This
repository does **not** redistribute either dataset — use the official sources
below.

---

## CWRU (Case Western Reserve University)

Vibration signals from the **drive-end accelerometer** of a test rig.

| Property | Value |
|---|---|
| Sampling rate | 12 kHz |
| Health states | NC (normal), IRF (inner-race fault), BF (ball fault), ORF (outer-race fault) |
| Per-state samples | 1200 segments of 4096 points (sub-severities grouped) → 4800 total |

In the PTPAI setup, only the **real healthy** data is used to synthesize faults;
half of the healthy samples are reserved as synthetic source data to prevent
leakage, and the healthy class is up-sampled to 1200 in both domains.

🔗 Official source: the CWRU Bearing Data Center.

---

## JNU (Jiangnan University)

Vibration data for a **single-row spherical roller bearing** with faults
intentionally induced by wire-cutting.

| Property | Value |
|---|---|
| Sampling rate | 50 kHz |
| Acquisition | 30-second interval |
| Health states | NC, IRF, ORF, BF |

The healthy class uses the same sample size as in the CWRU setup.

---

## Transfer-task design (partial-set + imbalance)

Tasks named **C1–C7** (CWRU) and **J1–J7** (JNU) hold the source at *all*
synthetic classes while shrinking and unbalancing the target. Each task is run at
four balance rates: **fully balanced, 10%, 5%, and 1%**.

| Task | Target classes present |
|---|---|
| C1 / J1 | all real classes (closed-set) |
| C2 / J2 | NC, IRF, BF |
| C3 / J3 | NC, BF, ORF |
| C4 / J4 | NC, IRF |
| C5 / J5 | NC, ORF |
| C6 / J6 | IRF only (+ healthy) |
| C7 / J7 | BF only (+ healthy) |

**Reading the balance rate.** At a 1% balance rate on a CWRU task, the target
holds 1200 healthy (NC) samples (100%) but only ~12 samples (1%) of each present
fault class. NC is assumed 100%-available in every setting — a realistic
assumption industrially. The fewer the faulty samples relative to healthy, the
harder the task. Classes *absent* from the target become outlier (source-only)
classes that the [weighting block](method.md#4-weighting-block--surviving-the-partial-set-problem)
must suppress.

---

## Preprocessing

Both domains are converted to the **full-wave rectified envelope spectrum**
before entering the network, and signals are normalized. Synthetic source faults
are generated from real healthy signals using the bearing-kinematics model
described in [`method.md`](method.md).
