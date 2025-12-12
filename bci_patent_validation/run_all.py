#!/usr/bin/env python3
"""
Run all BCI patent validation experiments.

Priority order:
1. Experiment 1: Sample complexity (simulation)
2. Experiment 4: POMDP vs Classification (simulation)
3. Experiment 3: Information Bottleneck (MOABB)
4. Experiment 2: Few-shot calibration (MEG-BCI)

Usage:
    python run_all.py              # Run all experiments
    python run_all.py --quick      # Quick test with reduced iterations
    python run_all.py --exp 1 4    # Run specific experiments
"""
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from utils.visualization import (
    plot_learning_curve, plot_information_plane,
    plot_confusion_matrix, plot_calibration_curves, plot_pomdp_comparison
)


def run_experiment_1(quick: bool = False):
    """Run sample complexity experiment."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Physics Constraints Reduce Sample Complexity")
    print("=" * 60)

    from experiments.exp1_sample_complexity.train_models import run_sample_complexity_experiment

    if quick:
        train_sizes = [10, 50, 100]
        n_folds = 2
        n_epochs = 20
    else:
        train_sizes = [10, 25, 50, 100, 250, 500]
        n_folds = 5
        n_epochs = 100

    results = run_sample_complexity_experiment(
        train_sizes=train_sizes,
        n_folds=n_folds,
        n_epochs=n_epochs
    )

    # Generate figure
    results_dir = Path(__file__).parent / 'results' / 'figures'
    results_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np
    plot_learning_curve(
        train_sizes=results['train_sizes'],
        train_scores={
            'Baseline (EEGNet)': results['baseline']['train_acc'],
            'Physics-Informed': results['physics']['train_acc']
        },
        test_scores={
            'Baseline (EEGNet)': results['baseline']['test_acc'],
            'Physics-Informed': results['physics']['test_acc']
        },
        title='Experiment 1: Sample Complexity Comparison',
        save_path=results_dir / 'exp1_sample_complexity.pdf'
    )

    return results


def run_experiment_4(quick: bool = False):
    """Run POMDP vs Classification experiment."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 4: POMDP vs Classification on Ambiguous Trials")
    print("=" * 60)

    from experiments.exp4_pomdp.simulate_bci_task import run_pomdp_experiment

    n_trials = 100 if quick else 500

    results = run_pomdp_experiment(
        n_trials=n_trials,
        base_snr=2.0,
        ambiguous_snr=0.5,
        ambiguous_prob=0.3,
        seed=42
    )

    # Print results
    print("\n=== POMDP vs Classification Results ===")
    print(f"{'Metric':<25} {'Classifier':<15} {'POMDP':<15}")
    print("-" * 55)
    for metric in ['accuracy', 'ambiguous_accuracy', 'avg_time', 'throughput']:
        c_val = results['classifier'][metric]
        p_val = results['pomdp'][metric]
        print(f"{metric:<25} {c_val:<15.3f} {p_val:<15.3f}")

    # Generate figure
    results_dir = Path(__file__).parent / 'results' / 'figures'
    results_dir.mkdir(parents=True, exist_ok=True)

    plot_pomdp_comparison(
        results={
            'Classifier': results['classifier'],
            'POMDP': results['pomdp']
        },
        metrics=['accuracy', 'ambiguous_accuracy', 'throughput'],
        save_path=results_dir / 'exp4_pomdp_comparison.pdf'
    )

    # Save results
    with open(Path(__file__).parent / 'results' / 'exp4_pomdp.json', 'w') as f:
        json.dump(results, f, indent=2)

    return results


def run_experiment_3(quick: bool = False):
    """Run Information Bottleneck experiment."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: Information Bottleneck Analysis")
    print("=" * 60)

    from experiments.exp3_information_bottleneck.train import run_ib_experiment

    n_epochs = 30 if quick else 100

    results = run_ib_experiment(n_epochs=n_epochs)

    # Generate information plane figure if IB results available
    results_dir = Path(__file__).parent / 'results' / 'figures'
    results_dir.mkdir(parents=True, exist_ok=True)

    for key in results:
        if key.startswith('ib_') and 'i_xz' in results[key]:
            plot_information_plane(
                i_xz_history=results[key]['i_xz'],
                i_zy_history=results[key]['i_zy'],
                title=f'Information Plane - {key}',
                save_path=results_dir / f'exp3_info_plane_{key}.pdf'
            )

    return results


def run_experiment_2(quick: bool = False):
    """Run few-shot calibration experiment."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Few-Shot Calibration on MEG-BCI")
    print("=" * 60)

    from experiments.exp2_fewshot_calibration.train import run_fewshot_experiment

    if quick:
        n_samples_list = [10, 50]
        n_folds = 2
    else:
        n_samples_list = [5, 10, 20, 50, 100, 200]
        n_folds = 5

    results = run_fewshot_experiment(
        n_samples_list=n_samples_list,
        n_folds=n_folds
    )

    # Generate figure
    results_dir = Path(__file__).parent / 'results' / 'figures'
    results_dir.mkdir(parents=True, exist_ok=True)

    plot_calibration_curves(
        n_samples_list=results['n_samples'],
        results={
            'Baseline (full fine-tune)': results['baseline'],
            'Frozen (last layer only)': results['frozen']
        },
        title='Experiment 2: Few-Shot Calibration',
        save_path=results_dir / 'exp2_fewshot_calibration.pdf'
    )

    return results


def print_summary(all_results: dict):
    """Print summary of all experiments."""
    print("\n" + "=" * 60)
    print("SUMMARY: BCI Patent Validation Results")
    print("=" * 60)

    import numpy as np

    # Experiment 1
    if 'exp1' in all_results:
        r = all_results['exp1']
        print("\nExperiment 1 (Sample Complexity):")
        for i, size in enumerate(r['train_sizes']):
            baseline = np.mean(r['baseline']['test_acc'][i])
            physics = np.mean(r['physics']['test_acc'][i])
            print(f"  N={size}: Baseline={baseline:.3f}, Physics={physics:.3f}")

    # Experiment 4
    if 'exp4' in all_results:
        r = all_results['exp4']
        print("\nExperiment 4 (POMDP vs Classification):")
        print(f"  Classifier accuracy: {r['classifier']['accuracy']:.3f}")
        print(f"  POMDP accuracy: {r['pomdp']['accuracy']:.3f}")
        print(f"  Classifier ambiguous acc: {r['classifier']['ambiguous_accuracy']:.3f}")
        print(f"  POMDP ambiguous acc: {r['pomdp']['ambiguous_accuracy']:.3f}")

    # Experiment 3
    if 'exp3' in all_results:
        r = all_results['exp3']
        print("\nExperiment 3 (Information Bottleneck):")
        for name, data in r.items():
            if isinstance(data, dict) and 'final_test_acc' in data:
                print(f"  {name}: test_acc={data['final_test_acc']:.3f}")

    # Experiment 2
    if 'exp2' in all_results:
        r = all_results['exp2']
        print("\nExperiment 2 (Few-Shot Calibration):")
        for i, n in enumerate(r['n_samples']):
            baseline = r['baseline']['mean'][i]
            frozen = r['frozen']['mean'][i]
            print(f"  N={n}: Baseline={baseline:.3f}, Frozen={frozen:.3f}")

    # Success criteria
    print("\n" + "-" * 60)
    print("SUCCESS CRITERIA:")
    print("-" * 60)

    targets = {
        'Exp 1': ('Samples for 80% acc', '<100', '~1000'),
        'Exp 2': ('Samples for 70% acc', '<50', '~200'),
        'Exp 3': ('Cross-subject accuracy', '>65%', '~55%'),
        'Exp 4': ('Ambiguous trial accuracy', '>80%', '~60%')
    }

    print(f"{'Experiment':<12} {'Metric':<25} {'Target':<10} {'Baseline':<10}")
    print("-" * 60)
    for exp, (metric, target, baseline) in targets.items():
        print(f"{exp:<12} {metric:<25} {target:<10} {baseline:<10}")


def main():
    parser = argparse.ArgumentParser(description='Run BCI patent validation experiments')
    parser.add_argument('--quick', action='store_true', help='Quick test with reduced iterations')
    parser.add_argument('--exp', nargs='+', type=int, help='Specific experiments to run (1-4)')
    args = parser.parse_args()

    experiments = args.exp if args.exp else [1, 4, 3, 2]  # Priority order

    print("=" * 60)
    print("BCI Patent Validation - Experiment Runner")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Mode: {'Quick test' if args.quick else 'Full run'}")
    print(f"Experiments: {experiments}")
    print("=" * 60)

    all_results = {}

    try:
        if 1 in experiments:
            all_results['exp1'] = run_experiment_1(args.quick)

        if 4 in experiments:
            all_results['exp4'] = run_experiment_4(args.quick)

        if 3 in experiments:
            all_results['exp3'] = run_experiment_3(args.quick)

        if 2 in experiments:
            all_results['exp2'] = run_experiment_2(args.quick)

    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Printing partial results...")

    print_summary(all_results)

    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("Results saved to: bci_patent_validation/results/")


if __name__ == '__main__':
    main()
