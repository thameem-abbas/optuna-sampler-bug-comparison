#!/usr/bin/env python3
"""
Visualize how duplicate configurations accumulate over trial numbers.
Shows temporal progression of duplicates for each sampler.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def load_results(json_file):
    """Load results from JSON file."""
    if not Path(json_file).exists():
        return None

    with open(json_file) as f:
        return json.load(f)


def plot_duplicate_progression(results, scenario_name, output_file):
    """
    Create line plot showing cumulative duplicates over trial numbers.

    Args:
        results: Dictionary with test results
        scenario_name: Name of the scenario
        output_file: Where to save the plot
    """
    fig, ax = plt.subplots(figsize=(14, 8))

    # Color map for samplers
    colors = {
        'Random': 'green',
        'TPE': 'blue',
        'CMA-ES': 'purple',
        'QMC': 'orange',
        'GP': 'red',
        'BoTorch': 'darkred'
    }

    # Style map
    styles = {
        'Random': '-',
        'TPE': '-',
        'CMA-ES': '--',
        'QMC': '-.',
        'GP': '-',
        'BoTorch': ':'
    }

    max_trial = 0
    has_duplicates = False

    for result in results['results']:
        sampler_name = result['sampler_name']

        if result.get('duplicate_progression') is None:
            continue

        progression = result['duplicate_progression']
        trial_numbers = list(range(len(progression)))

        max_trial = max(max_trial, len(trial_numbers))

        # Only plot if there are duplicates or it's a comparison baseline
        if max(progression) > 0 or sampler_name in ['Random', 'TPE']:
            color = colors.get(sampler_name, 'gray')
            style = styles.get(sampler_name, '-')

            # Thicker line for samplers with duplicates
            linewidth = 3 if max(progression) > 0 else 1.5
            alpha = 1.0 if max(progression) > 0 else 0.6

            ax.plot(trial_numbers, progression,
                   label=f"{sampler_name} ({max(progression)} total)",
                   color=color,
                   linestyle=style,
                   linewidth=linewidth,
                   alpha=alpha,
                   marker='o' if max(progression) > 0 else None,
                   markersize=3 if max(progression) > 0 else 0,
                   markevery=max(1, len(trial_numbers)//20))

            if max(progression) > 0:
                has_duplicates = True

    # Styling
    ax.set_xlabel('Trial Number', fontsize=13, fontweight='bold')
    ax.set_ylabel('Cumulative Duplicate Count', fontsize=13, fontweight='bold')
    ax.set_title(f'Duplicate Configuration Accumulation Over Trials\n'
                f'Scenario: {scenario_name.replace("_", " ").title()}',
                fontsize=15, fontweight='bold', pad=15)

    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='upper left', fontsize=10, framealpha=0.9)

    # Set x-axis to show all trials
    if max_trial > 0:
        ax.set_xlim(0, max_trial)

    # Add annotations
    if has_duplicates:
        ax.text(0.98, 0.02,
               '⚠️ Samplers with rising lines show duplicate configs',
               transform=ax.transAxes,
               fontsize=10,
               ha='right',
               va='bottom',
               bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
    else:
        ax.text(0.98, 0.02,
               '✓ No duplicates detected in any sampler',
               transform=ax.transAxes,
               fontsize=10,
               ha='right',
               va='bottom',
               bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))

    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✓ Saved progression plot: {output_file}")


def plot_all_scenarios():
    """Create progression plots for all scenarios."""
    scenarios = [
        ('param_range_failures', 'sampler_comparison.json'),
        ('late_failures', 'sampler_comparison_late_failures.json'),
        ('random_failures', 'sampler_comparison_random_failures.json')
    ]

    created_plots = []

    for scenario_name, json_file in scenarios:
        results = load_results(json_file)

        if results is None:
            print(f"⚠ Skipping {scenario_name}: {json_file} not found")
            continue

        output_file = f'duplicate_progression_{scenario_name}.png'
        plot_duplicate_progression(results, scenario_name, output_file)
        created_plots.append(output_file)

    if created_plots:
        print(f"\n✓ Created {len(created_plots)} progression plots")
        print("\nFiles:")
        for f in created_plots:
            print(f"  - {f}")
    else:
        print("\n⚠ No plots created. Run test_all_samplers.py first.")


def plot_combined_comparison():
    """Create a combined plot showing all scenarios side by side."""
    scenarios = [
        ('param_range_failures', 'sampler_comparison.json', 'Parameter Range Failures'),
        ('late_failures', 'sampler_comparison_late_failures.json', 'Late Failures'),
        ('random_failures', 'sampler_comparison_random_failures.json', 'Random Failures')
    ]

    # Load all results
    all_results = []
    for scenario_name, json_file, display_name in scenarios:
        results = load_results(json_file)
        if results:
            all_results.append((scenario_name, display_name, results))

    if not all_results:
        print("⚠ No results to plot")
        return

    # Create subplots
    fig, axes = plt.subplots(1, len(all_results), figsize=(18, 6))
    if len(all_results) == 1:
        axes = [axes]

    fig.suptitle('Duplicate Progression Comparison Across Scenarios',
                fontsize=16, fontweight='bold', y=1.02)

    colors = {
        'Random': 'green',
        'TPE': 'blue',
        'CMA-ES': 'purple',
        'QMC': 'orange',
        'GP': 'red',
        'BoTorch': 'darkred'
    }

    for idx, (scenario_name, display_name, results) in enumerate(all_results):
        ax = axes[idx]

        max_dups = 0
        for result in results['results']:
            sampler_name = result['sampler_name']

            if result.get('duplicate_progression') is None:
                continue

            progression = result['duplicate_progression']
            trial_numbers = list(range(len(progression)))

            if max(progression) > 0:
                color = colors.get(sampler_name, 'gray')
                ax.plot(trial_numbers, progression,
                       label=sampler_name,
                       color=color,
                       linewidth=2,
                       alpha=0.8)
                max_dups = max(max_dups, max(progression))

        ax.set_xlabel('Trial Number', fontweight='bold')
        if idx == 0:
            ax.set_ylabel('Cumulative Duplicates', fontweight='bold')
        ax.set_title(display_name, fontweight='bold', pad=10)
        ax.grid(True, alpha=0.3)

        if max_dups > 0:
            ax.legend(loc='upper left', fontsize=9)
            ax.set_ylim(bottom=0, top=max_dups * 1.1)
        else:
            ax.text(0.5, 0.5, '✓ No Duplicates',
                   transform=ax.transAxes,
                   ha='center', va='center',
                   fontsize=14, fontweight='bold',
                   color='green')

    plt.tight_layout()
    output_file = 'duplicate_progression_combined.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✓ Saved combined plot: {output_file}")


def print_progression_summary():
    """Print text summary of duplicate progression."""
    scenarios = [
        ('param_range_failures', 'sampler_comparison.json'),
        ('late_failures', 'sampler_comparison_late_failures.json'),
        ('random_failures', 'sampler_comparison_random_failures.json')
    ]

    print("\n" + "="*80)
    print("DUPLICATE PROGRESSION SUMMARY")
    print("="*80)

    for scenario_name, json_file in scenarios:
        results = load_results(json_file)
        if not results:
            continue

        print(f"\n{scenario_name.replace('_', ' ').title()}:")
        print("-" * 80)

        for result in results['results']:
            sampler_name = result['sampler_name']
            progression = result.get('duplicate_progression', [])

            if not progression:
                continue

            total_dups = max(progression) if progression else 0

            if total_dups > 0:
                # Find when duplicates started appearing
                first_dup_trial = next((i for i, d in enumerate(progression) if d > 0), None)

                # Calculate rate of duplicates in second half
                mid_point = len(progression) // 2
                second_half_rate = (progression[-1] - progression[mid_point]) if len(progression) > 10 else 0

                print(f"  {sampler_name:12} → {total_dups:3} duplicates | "
                     f"First at trial {first_dup_trial:3} | "
                     f"Rate in 2nd half: {second_half_rate:3}")
            else:
                print(f"  {sampler_name:12} → ✓ No duplicates")


if __name__ == "__main__":
    print("Creating duplicate progression visualizations...\n")

    # Individual scenario plots
    plot_all_scenarios()

    # Combined comparison
    print()
    plot_combined_comparison()

    # Text summary
    print_progression_summary()

    print("\n✓ All visualizations complete!")
