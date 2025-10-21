#!/usr/bin/env python3
"""
Visualize the three failure mechanisms used in testing.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def visualize_failure_mechanisms():
    """Create visual diagrams of all failure mechanisms."""
    fig = plt.figure(figsize=(16, 10))

    # Main title
    fig.suptitle('Optuna Failure Injection Mechanisms',
                 fontsize=16, fontweight='bold', y=0.98)

    # Create 3x2 grid
    gs = fig.add_gridspec(3, 2, hspace=0.4, wspace=0.3)

    # ========================================================================
    # 1. Trial Number Based Failures
    # ========================================================================
    ax1 = fig.add_subplot(gs[0, :])

    n_trials = 30
    fail_numbers = [2, 5, 8, 12, 15, 20, 25]

    colors = ['red' if i in fail_numbers else 'green' for i in range(n_trials)]
    ax1.bar(range(n_trials), [1]*n_trials, color=colors, alpha=0.7, edgecolor='black')

    # Add labels for failed trials
    for i in fail_numbers:
        ax1.text(i, 1.1, 'FAIL', ha='center', fontsize=8, fontweight='bold')

    ax1.set_xlabel('Trial Number', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Status', fontsize=12, fontweight='bold')
    ax1.set_title('Mechanism 1: Trial Number Based Failures\n'
                  'Fail specific trials by position (e.g., trials 2, 5, 8, ...)',
                  fontsize=13, fontweight='bold', pad=10)
    ax1.set_ylim(0, 1.3)
    ax1.set_yticks([])
    ax1.grid(True, alpha=0.3, axis='x')

    # Legend
    success_patch = mpatches.Patch(color='green', alpha=0.7, label='SUCCESS')
    fail_patch = mpatches.Patch(color='red', alpha=0.7, label='FAIL')
    ax1.legend(handles=[success_patch, fail_patch], loc='upper right')

    # ========================================================================
    # 2. Parameter Range Based Failures
    # ========================================================================
    ax2 = fig.add_subplot(gs[1, 0])

    # Create parameter space
    x_vals = np.linspace(-10, 10, 200)
    fail_region = (-3, 7)

    # Color regions
    success_mask = (x_vals < fail_region[0]) | (x_vals > fail_region[1])
    fail_mask = (x_vals >= fail_region[0]) & (x_vals <= fail_region[1])

    ax2.fill_between(x_vals[success_mask], 0, 1, color='green', alpha=0.3, label='SUCCESS Region')
    ax2.fill_between(x_vals[fail_mask], 0, 1, color='red', alpha=0.3, label='FAIL Region')

    # Mark optimal point
    optimal_x = 2.0
    ax2.axvline(x=optimal_x, color='blue', linestyle='--', linewidth=2, label='Optimal (x=2)')
    ax2.plot([optimal_x], [0.5], 'b*', markersize=20, label='Target')

    # Mark boundaries
    ax2.axvline(x=fail_region[0], color='darkred', linestyle=':', linewidth=1.5)
    ax2.axvline(x=fail_region[1], color='darkred', linestyle=':', linewidth=1.5)
    ax2.text(fail_region[0], 1.05, f'x={fail_region[0]}', ha='center', fontsize=9)
    ax2.text(fail_region[1], 1.05, f'x={fail_region[1]}', ha='center', fontsize=9)

    ax2.set_xlabel('Parameter x', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Status', fontsize=11, fontweight='bold')
    ax2.set_title('Mechanism 2: Parameter Range Failures\n'
                  'Fail when x ∈ [-3, 7] (covers optimal!)',
                  fontsize=12, fontweight='bold', pad=10)
    ax2.set_xlim(-10, 10)
    ax2.set_ylim(0, 1.2)
    ax2.set_yticks([])
    ax2.legend(loc='upper left', fontsize=9)
    ax2.grid(True, alpha=0.3, axis='x')

    # Add annotation
    ax2.annotate('Optimal in FAIL zone!\nThis causes GPSampler bug',
                xy=(optimal_x, 0.5), xytext=(optimal_x + 3, 0.8),
                arrowprops=dict(arrowstyle='->', color='red', lw=2),
                fontsize=10, color='red', fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

    # ========================================================================
    # 3. Random Probability Based Failures
    # ========================================================================
    ax3 = fig.add_subplot(gs[1, 1])

    np.random.seed(42)
    n_trials = 40
    fail_prob = 0.4

    # Generate random successes/failures
    trial_results = np.random.random(n_trials) < fail_prob
    colors = ['red' if fail else 'green' for fail in trial_results]

    ax3.bar(range(n_trials), [1]*n_trials, color=colors, alpha=0.7, edgecolor='black', width=0.8)

    ax3.set_xlabel('Trial Number', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Status', fontsize=11, fontweight='bold')
    ax3.set_title(f'Mechanism 3: Random Failures\n'
                  f'{fail_prob*100:.0f}% probability each trial fails',
                  fontsize=12, fontweight='bold', pad=10)
    ax3.set_ylim(0, 1.3)
    ax3.set_yticks([])
    ax3.legend(handles=[success_patch, fail_patch], loc='upper right')
    ax3.grid(True, alpha=0.3, axis='x')

    # Show failure rate
    actual_fail_rate = sum(trial_results) / n_trials * 100
    ax3.text(20, 1.15, f'Actual: {actual_fail_rate:.0f}% failed',
            ha='center', fontsize=10, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # ========================================================================
    # 4. Real-World Mapping
    # ========================================================================
    ax4 = fig.add_subplot(gs[2, :])
    ax4.axis('off')

    # Create table showing real-world examples
    mapping_text = """
    REAL-WORLD FAILURE MAPPING

    Mechanism                  |  Real-World Example                           |  Scenario Name
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    1. Trial Number            |  Infrastructure downtime at specific times    |  late_failures
       Fail trials [20-50]     |  Scheduled maintenance windows                 |  early_failures
                               |  Resource exhaustion after N trials            |

    2. Parameter Range         |  Learning rate too high → divergence          |  param_range_failures ← YOUR ISSUE!
       Fail if -3 ≤ x ≤ 7      |  Batch size too large → OOM error             |
                               |  Physical constraints violated                 |

    3. Random Probability      |  Network timeouts (random)                    |  random_failures
       40% failure rate        |  Hardware glitches                            |
                               |  Stochastic environment noise                 |
    """

    ax4.text(0.05, 0.9, mapping_text, transform=ax4.transAxes,
            fontsize=10, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

    plt.savefig('failure_mechanisms_visual.png', dpi=150, bbox_inches='tight')
    print("✓ Visualization saved to: failure_mechanisms_visual.png")


def create_comparison_diagram():
    """Show how each mechanism affects different samplers."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Impact of Failure Mechanisms on Samplers',
                 fontsize=14, fontweight='bold')

    scenarios = [
        ('Trial Number\nFailures', [0, 0, 0, 0, 0]),  # All pass
        ('Parameter Range\nFailures', [0, 0, 0, 0, 20]),  # GP fails
        ('Random\nFailures', [0, 0, 0, 0, 6])  # GP has some issues
    ]

    samplers = ['Random', 'TPE', 'CMA-ES', 'QMC', 'GP']

    for idx, (title, duplicates) in enumerate(scenarios):
        ax = axes[idx]

        colors = ['green' if d == 0 else 'red' for d in duplicates]
        bars = ax.bar(samplers, duplicates, color=colors, alpha=0.7, edgecolor='black')

        # Add value labels
        for bar, val in zip(bars, duplicates):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2., val,
                       f'{int(val)}',
                       ha='center', va='bottom', fontweight='bold', fontsize=12)

        ax.set_ylabel('Duplicates', fontweight='bold')
        ax.set_title(title, fontweight='bold', pad=10)
        ax.set_ylim(0, max(duplicates) * 1.2 if max(duplicates) > 0 else 1)
        ax.grid(True, alpha=0.3, axis='y')

        # Rotate labels
        ax.set_xticklabels(samplers, rotation=0)

    plt.tight_layout()
    plt.savefig('failure_impact_comparison.png', dpi=150, bbox_inches='tight')
    print("✓ Impact comparison saved to: failure_impact_comparison.png")


if __name__ == "__main__":
    print("Creating failure mechanism visualizations...\n")
    visualize_failure_mechanisms()
    create_comparison_diagram()
    print("\n✓ All visualizations created successfully!")
    print("\nFiles generated:")
    print("  - failure_mechanisms_visual.png (3 mechanisms explained)")
    print("  - failure_impact_comparison.png (sampler comparison)")
