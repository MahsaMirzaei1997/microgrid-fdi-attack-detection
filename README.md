# Stealthy FDI Attacks and Machine-Learning Detection on a CCI-Controlled Microgrid

[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](requirements.txt)
[![Dataset DOI](https://img.shields.io/badge/Dataset-10.5281%2Fzenodo.21611373-lightgrey.svg)](https://doi.org/10.5281/zenodo.21611373)

Attack-generation and detection code for a study of **stealthy False Data
Injection (FDI)** against a microgrid plant controller (CCI) communicating over
IEC 61850. It is the companion to the
[**testbed and dataset repository**](https://github.com/EhsanEtesami/microgrid-fdi-testbed),
which provides the digital twin, the IEC 61850 publisher/subscriber, and the
clean ground-truth dataset that everything here builds on.

The work asks a practical question: on a plant controller that classical
defences already protect, how much can a post-compromise insider corrupt the
operator's view and its curtailment decision without being noticed, and what
kind of monitoring catches it? Two attack surfaces are studied, and a
machine-learning monitor is evaluated against each.

> **Scope.** This is academic research code for *defensive* evaluation,
> produced during a supervised master's internship and documented in full in the
> thesis. It assumes an attacker who already has a foothold inside the trust
> boundary (a standard, documented insider/post-decryption threat model); it
> does not provide, and is not a tool for, intrusion into any real system. It
> runs against a simulated feeder and a local loopback link only.

---

## What is here

Two attack surfaces on the CCI link, each with a matching detector:

- **Measurement path** (what the controller reports *up* to the operator):
  physics-consistent FDI that passes the classical chi-squared bad-data check,
  plus a causal replay that stays on the normal operating manifold.
- **Command path** (the curtailment setpoint the operator sends *down*):
  forged, blocked, and stealthy margin attacks on the active-power limit.

The detectors are a chi-squared baseline, logistic regression, random forest and
an LSTM, evaluated chronologically and tied to the curtailment energy (kWh) they
preserve. A real-time demonstration runs the detector live on the IEC 61850
shared-memory bridge.

Full method, numbers and figures are in the thesis (see *Citing*).

## Repository layout

```
.
├── attack/                             # measurement- and command-path attack generation
│   ├── cci_model.py                    #   shared zero-export curtailment law (imported below)
│   ├── generate_poisoned_realistic.py  #   physics-consistent measurement FDI
│   ├── null_attack_gen.py              #   null-attack control (reconstruction + noise only)
│   ├── add_cci_labels.py               #   operational (needless/blocked curtailment) labels + energy
│   ├── generate_manifold_aware_attack.py #  causal / time-of-day replay
│   ├── generate_export_replay.py       #   export-seeking replay variant
│   ├── cci_level2_attack.py            #   command path: overt forged / blocked curtailment
│   └── cci_level2_stealthy.py          #   command path: stealthy margin attack
├── detection/                          # machine-learning detection
│   ├── train_phase5.py                 #   chi2 / LogReg / RF / LSTM + rule + CUSUM, ablation, CV
│   ├── phase5_damage.py                #   measurement detector tied to curtailment energy prevented
│   └── phase5_applied.py               #   command-integrity monitor (independent-meter version)
├── live_demo/                          # real-time demo on the IEC 61850 bridge (Linux)
│   ├── shm_reader.py                   #   POSIX shared-memory bridge reader/writer
│   ├── train_and_save_model.py         #   trains the live random forest
│   ├── live_detector.py                #   live detector (self-calibrating, ~5 decisions/s)
│   ├── live_attacker.py                #   bounded, non-compounding live forgery
│   └── attack_profile.json             #   live-demo parameters (per-bus voltage ratios)
├── figures/
│   ├── plot_phase4_figures.py          #   attack-chapter figures
│   └── plot_live_detection.py          #   live-demo timeline figure + metrics
├── tools/
│   └── verify_numbers.py               #   independently recomputes the headline numbers from the CSVs
├── data/README.md                      # dataset provenance + how derived sets are regenerated
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Quick start

```bash
# 1. environment (Python 3.10+)
python3 -m venv labenv1 && source labenv1/bin/activate
pip install -r requirements.txt

# 2. get the clean ground-truth dataset (once) from Zenodo
#    https://doi.org/10.5281/zenodo.21611373
#    -> Master_Microgrid_Spatial_Graph.csv  (keep the path; call it CLEAN below)
```

No attacked dataset is shipped: each one is regenerated deterministically (fixed
seed) from the clean dataset, as below.

## Reproducing the datasets and results

Let `CLEAN=/path/to/Master_Microgrid_Spatial_Graph.csv`.

**Measurement path**

```bash
# physics-consistent FDI + operational labels, then detection and damage-prevented
python3 attack/generate_poisoned_realistic.py   "$CLEAN" --seed 42
python3 attack/add_cci_labels.py                "$CLEAN" Master_Microgrid_Spatial_Graph_poisoned_realistic.csv
python3 detection/train_phase5.py               Master_Microgrid_Spatial_Graph_poisoned_realistic_cci.csv --tag off_manifold
python3 detection/phase5_damage.py              Master_Microgrid_Spatial_Graph_poisoned_realistic_cci.csv --tag off_manifold

# causal replay (on-manifold, chi2-consistent)
python3 attack/generate_manifold_aware_attack.py "$CLEAN" --seed 42
python3 detection/train_phase5.py                Master_Microgrid_Spatial_Graph_replay_labeled.csv --tag replay

# null-attack control
python3 attack/null_attack_gen.py                "$CLEAN" --null --seed 42
```

**Command path**

```bash
# overt forged/blocked curtailment, then stealthy margin attack
python3 attack/cci_level2_attack.py    "$CLEAN"
python3 attack/cci_level2_stealthy.py  "$CLEAN"

# command-integrity monitor (independent PCC meter; the version reported in the thesis)
python3 detection/phase5_applied.py Master_Microgrid_Spatial_Graph_level2_command.csv  --meter-from "$CLEAN" --independent --tag naive
python3 detection/phase5_applied.py Master_Microgrid_Spatial_Graph_level2_stealthy.csv --meter-from "$CLEAN" --independent --tag stealthy
```

**Check the headline numbers independently**

```bash
python3 tools/verify_numbers.py   # recomputes from the generated CSVs in chunks
```

Each script documents its own options in its header docstring and `--help`.

## Real-time demonstration (Linux)

The live demo needs the IEC 61850 publisher and subscriber from the
[testbed repository](https://github.com/EhsanEtesami/microgrid-fdi-testbed),
which create the POSIX shared-memory bridge. Start the **subscriber first**
(it creates and listens on the bridge), then the publisher, then:

```bash
python3 live_demo/train_and_save_model.py "$CLEAN" Master_Microgrid_Spatial_Graph_poisoned_realistic_cci.csv
sudo $(which python3) live_demo/live_detector.py --log live_detection_log.csv   # start first, takes a clean baseline
sudo $(which python3) live_demo/live_attacker.py                                # then start the bounded forgery
python3 live_demo/plot_live_detection.py live_detection_log.csv                 # figure + metrics
```

The live forgery is deliberately bounded and non-compounding: each write holds
the reported voltage at a fixed target off the clean baseline, so it does not
drag the signal toward a non-physical collapse. The demo proves real-time
deployability; subtle-attack sensitivity is established by the offline studies
above, not by this demo.

## Threat model and ethics

The attacker is assumed to already be inside the trust boundary (a compromised
endpoint or insider operating on decrypted content), which is the standard and
documented model for this class of study: channel encryption protects data in
transit, not a compromised endpoint. The experiments run entirely against a
simulated low-voltage feeder and a local loopback link. Nothing here targets,
or is usable against, a real installation; the value of releasing it is
reproducibility of the *detection* results. The internship supervisors are aware
of this release.

## Citing

If you use this code, please cite the thesis and the ground-truth dataset:

- E. Etesami and M. Mirzaei, *Cyber-Physical Security of IEC 61850 Microgrids: A
  Real-Time Testbed for False Data Injection Attacks and Machine-Learning
  Detection.* MSc thesis, University of Genoa, 2026.
- Dataset: [10.5281/zenodo.21611373](https://doi.org/10.5281/zenodo.21611373)

See `CITATION.cff` (GitHub renders a "Cite this repository" button).

## License

Code: **MIT** (`LICENSE`). The clean dataset on Zenodo is **CC-BY-4.0**.

## Authors

Ehsan Etesami and Mahsa Mirzaei, University of Genoa. Supervised by
Prof. Mansueto Rossi (University of Genoa) and Prof. Giovanni Gaggero
(AIrField Security).
