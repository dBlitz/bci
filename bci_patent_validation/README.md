# BCI Patent Validation

Experimental validation of Brain-Computer Interface (BCI) patent claims using real EEG/MEG data.

## Validation Results

| Experiment | Patent Claim | Status | Key Results |
|------------|--------------|--------|-------------|
| **Exp 1: Sample Complexity** | Physics constraints reduce training data needs | **VALIDATED** | Physics: 77.2% vs Baseline: 57.8% (+19.4%) |
| **Exp 4: POMDP** | POMDP outperforms classifiers on ambiguous trials | **VALIDATED** | POMDP: 70.6% vs Classifier: 35.3% (+35.3%) |
| **Exp 2: Few-shot MEG** | Transfer learning with frozen layers | Not validated | Requires GPU (MEG data too large) |
| **Exp 3: Information Bottleneck** | VIB improves generalization | Not validated | IB ~ Baseline (~56%) |

## Validated Patent Claims

### 1. Physics-Informed BCI Reduces Sample Complexity
- **Dataset**: BCI Competition IV-2a (9 subjects, 22 EEG channels, 4 motor imagery classes)
- **Finding**: Physics-informed model achieves **77.2% accuracy with only 100 training samples**, compared to 57.8% for baseline EEGNet
- **Improvement**: +19.4% absolute accuracy improvement

### 2. POMDP Framework for Ambiguous Trial Handling
- **Task**: Simulated BCI with mixed clear/ambiguous trials (SNR varies)
- **Finding**: POMDP achieves **70.6% accuracy on ambiguous trials** vs 35.3% for threshold classifier
- **Key Insight**: POMDP accumulates evidence over time, doubling accuracy on noisy trials

## Project Structure

```
bci_patent_validation/
├── experiments/
│   ├── exp1_sample_complexity/   # Physics constraints experiment
│   ├── exp2_fewshot_calibration/ # MEG transfer learning
│   ├── exp3_information_bottleneck/ # VIB analysis
│   └── exp4_pomdp/               # POMDP vs classification
├── models/
│   ├── eegnet.py                 # Baseline EEGNet
│   ├── physics_encoder.py        # Physics-informed encoder
│   ├── ib_encoder.py             # Information bottleneck
│   └── pomdp_decoder.py          # POMDP decoder
├── results/                      # JSON results and figures
├── cache/                        # Cached preprocessed data
└── run_all.py                    # Main experiment runner
```

## Quick Start

```bash
# Run all experiments (quick mode)
python run_all.py --quick

# Run specific experiment
python run_all.py --exp 1 4

# Full run (slower, more epochs)
python run_all.py
```

## Requirements

- Python 3.8+
- PyTorch
- MOABB (for EEG data)
- MNE-BIDS (for MEG data)
- NumPy, SciPy

## Data Sources

- **BCI Competition IV-2a**: Motor imagery EEG (via MOABB)
- **MEG-BCI 2020**: MEG motor imagery (requires separate download)

## Citation

If you use this validation code, please cite the relevant BCI patents and datasets.
