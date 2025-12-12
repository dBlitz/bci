"""Visualization utilities for BCI experiments."""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
from pathlib import Path


def setup_plotting_style():
    """Set up publication-quality plotting style."""
    plt.rcParams.update({
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 16,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 12,
        'figure.figsize': (8, 6),
        'figure.dpi': 100,
        'savefig.dpi': 300,
        'savefig.format': 'pdf',
        'axes.grid': True,
        'grid.alpha': 0.3
    })


def plot_learning_curve(
    train_sizes: List[int],
    train_scores: Dict[str, List[float]],
    test_scores: Dict[str, List[float]],
    title: str = 'Sample Complexity',
    save_path: Optional[Path] = None
) -> plt.Figure:
    """
    Plot learning curves showing accuracy vs training set size.

    Args:
        train_sizes: List of training set sizes
        train_scores: Dict mapping model name to list of train accuracies
        test_scores: Dict mapping model name to list of test accuracies
        title: Plot title
        save_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    setup_plotting_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, len(train_scores)))

    for (name, train), (_, test), color in zip(
        train_scores.items(), test_scores.items(), colors
    ):
        train_mean = np.mean(train, axis=1) if np.array(train).ndim > 1 else train
        train_std = np.std(train, axis=1) if np.array(train).ndim > 1 else np.zeros_like(train)
        test_mean = np.mean(test, axis=1) if np.array(test).ndim > 1 else test
        test_std = np.std(test, axis=1) if np.array(test).ndim > 1 else np.zeros_like(test)

        ax.plot(train_sizes, test_mean, 'o-', color=color, label=f'{name} (test)', linewidth=2)
        ax.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.2, color=color)

        ax.plot(train_sizes, train_mean, '--', color=color, alpha=0.5, label=f'{name} (train)')

    ax.axhline(y=0.8, color='gray', linestyle=':', label='80% target')
    ax.axhline(y=0.25, color='red', linestyle=':', alpha=0.5, label='Chance (4-class)')

    ax.set_xlabel('Number of Training Samples')
    ax.set_ylabel('Accuracy')
    ax.set_title(title)
    ax.legend(loc='lower right')
    ax.set_xscale('log')
    ax.set_ylim([0, 1])

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches='tight')

    return fig


def plot_information_plane(
    i_xz_history: List[float],
    i_zy_history: List[float],
    epochs: Optional[List[int]] = None,
    title: str = 'Information Plane',
    save_path: Optional[Path] = None
) -> plt.Figure:
    """
    Plot information plane trajectory during training.

    Args:
        i_xz_history: I(X;Z) values over training
        i_zy_history: I(Z;Y) values over training
        epochs: Epoch numbers (for coloring)
        title: Plot title
        save_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    setup_plotting_style()
    fig, ax = plt.subplots(figsize=(8, 8))

    if epochs is None:
        epochs = list(range(len(i_xz_history)))

    # Color by epoch
    scatter = ax.scatter(
        i_xz_history, i_zy_history,
        c=epochs, cmap='viridis', s=50, alpha=0.8
    )

    # Connect points with line
    ax.plot(i_xz_history, i_zy_history, 'k-', alpha=0.3, linewidth=1)

    # Mark start and end
    ax.scatter([i_xz_history[0]], [i_zy_history[0]], c='green', s=200, marker='o', label='Start', zorder=5)
    ax.scatter([i_xz_history[-1]], [i_zy_history[-1]], c='red', s=200, marker='*', label='End', zorder=5)

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Epoch')

    ax.set_xlabel('I(X; Z) - Compression')
    ax.set_ylabel('I(Z; Y) - Prediction')
    ax.set_title(title)
    ax.legend()

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches='tight')

    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str = 'Confusion Matrix',
    save_path: Optional[Path] = None
) -> plt.Figure:
    """
    Plot confusion matrix heatmap.

    Args:
        cm: Confusion matrix (n_classes, n_classes)
        class_names: List of class names
        title: Plot title
        save_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    setup_plotting_style()
    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        cm, annot=True, fmt='.2f', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names,
        ax=ax
    )

    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(title)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches='tight')

    return fig


def plot_calibration_curves(
    n_samples_list: List[int],
    results: Dict[str, Dict[str, List[float]]],
    title: str = 'Few-Shot Calibration',
    save_path: Optional[Path] = None
) -> plt.Figure:
    """
    Plot calibration curves for few-shot learning.

    Args:
        n_samples_list: List of calibration sample counts
        results: Dict mapping method name to dict with 'mean' and 'std' accuracy lists
        title: Plot title
        save_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    setup_plotting_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))

    for (name, data), color in zip(results.items(), colors):
        mean = np.array(data['mean'])
        std = np.array(data['std'])

        ax.plot(n_samples_list, mean, 'o-', color=color, label=name, linewidth=2, markersize=8)
        ax.fill_between(n_samples_list, mean - std, mean + std, alpha=0.2, color=color)

    ax.axhline(y=0.7, color='gray', linestyle=':', label='70% target')
    ax.axhline(y=0.25, color='red', linestyle=':', alpha=0.5, label='Chance')

    ax.set_xlabel('Number of Calibration Samples')
    ax.set_ylabel('Accuracy')
    ax.set_title(title)
    ax.legend()
    ax.set_ylim([0, 1])

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches='tight')

    return fig


def plot_pomdp_comparison(
    results: Dict[str, Dict[str, float]],
    metrics: List[str] = ['accuracy', 'time', 'throughput'],
    save_path: Optional[Path] = None
) -> plt.Figure:
    """
    Plot comparison between POMDP and classifier agents.

    Args:
        results: Dict mapping agent name to dict of metrics
        metrics: List of metrics to plot
        save_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    setup_plotting_style()
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 5))

    if len(metrics) == 1:
        axes = [axes]

    agents = list(results.keys())
    x = np.arange(len(agents))
    width = 0.6

    for ax, metric in zip(axes, metrics):
        values = [results[agent].get(metric, 0) for agent in agents]
        bars = ax.bar(x, values, width, color=['steelblue', 'coral'][:len(agents)])

        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.set_xticks(x)
        ax.set_xticklabels(agents)

        # Add value labels on bars
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.annotate(f'{val:.2f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom')

    plt.suptitle('POMDP vs Classification Comparison')
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches='tight')

    return fig
