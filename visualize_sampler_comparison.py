#!/usr/bin/env python3
"""
Create visualizations comparing all samplers across scenarios.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def load_results():
    """Load all scenario results."""
    results = {}
    files = [
        ('param_range_failures', 'sampler_comparison.json'),
        ('late_failures', 'sampler_comparison_late_failures.json'),
        ('random_failures', 'sampler_comparison_random_failures.json')
    ]

    for scenario, filename in files:
        if Path(filename).exists():
            with open(filename) as f:
                results[scenario] = json.load(f)

    return results


def create_comparison_chart():
    """Create comprehensive comparison chart."""
    results = load_results()

    if not results:
        print("No results files found. Run test_all_samplers.py first.")
        return

    # Setup figure
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Optuna Sampler Comparison - Configuration Repetition Analysis',
                 fontsize=16, fontweight='bold')

    # Extract data
    samplers = ['Random', 'TPE', 'CMA-ES', 'QMC', 'GP']
    scenarios = list(results.keys())

    # 1. Duplicates by Scenario
    ax = axes[0, 0]
    x = np.arange(len(scenarios))
    width = 0.15

    for i, sampler in enumerate(samplers):
        duplicates = []
        for scenario in scenarios:
            sampler_result = next(
                (r for r in results[scenario]['results'] if r['sampler_name'] == sampler),
                None
            )
            duplicates.append(sampler_result['duplicate_count'] if sampler_result else 0)

        color = 'red' if sampler == 'GP' else 'green'
        ax.bar(x + i * width, duplicates, width, label=sampler, alpha=0.8, color=color)

    ax.set_xlabel('Scenario', fontweight='bold')
    ax.set_ylabel('Number of Duplicates', fontweight='bold')
    ax.set_title('Configuration Duplicates by Scenario', fontweight='bold')
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels([s.replace('_', ' ').title() for s in scenarios], rotation=15, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Total Duplicates Across All Scenarios
    ax = axes[0, 1]
    total_duplicates = []
    for sampler in samplers:
        total = sum(
            next((r['duplicate_count'] for r in results[scenario]['results']
                  if r['sampler_name'] == sampler), 0)
            for scenario in scenarios
        )
        total_duplicates.append(total)

    colors = ['green' if d == 0 else 'red' for d in total_duplicates]
    bars = ax.bar(samplers, total_duplicates, color=colors, alpha=0.8)

    # Add value labels on bars
    for bar, val in zip(bars, total_duplicates):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(val)}',
                ha='center', va='bottom', fontweight='bold')

    ax.set_ylabel('Total Duplicates', fontweight='bold')
    ax.set_title('Total Configuration Duplicates (All Scenarios)', fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    # 3. Average Performance Time
    ax = axes[1, 0]
    avg_times = []
    for sampler in samplers:
        times = [
            next((r['duration'] for r in results[scenario]['results']
                  if r['sampler_name'] == sampler), 0)
            for scenario in scenarios
        ]
        avg_times.append(np.mean(times) if times else 0)

    colors_time = ['blue' if t < np.median(avg_times) else 'orange' for t in avg_times]
    bars = ax.bar(samplers, avg_times, color=colors_time, alpha=0.8)

    # Add value labels
    for bar, val in zip(bars, avg_times):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}s',
                ha='center', va='bottom', fontweight='bold')

    ax.set_ylabel('Average Time (seconds)', fontweight='bold')
    ax.set_title('Average Execution Time per Sampler', fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    # 4. Success Rate (% trials without duplicates)
    ax = axes[1, 1]
    success_rates = []
    for sampler in samplers:
        total_trials = sum(
            next((r['total_trials'] for r in results[scenario]['results']
                  if r['sampler_name'] == sampler), 0)
            for scenario in scenarios
        )
        unique_configs = sum(
            next((r['unique_configs'] for r in results[scenario]['results']
                  if r['sampler_name'] == sampler), 0)
            for scenario in scenarios
        )
        success_rate = (unique_configs / total_trials * 100) if total_trials > 0 else 0
        success_rates.append(success_rate)

    colors_success = ['green' if r >= 100 else 'red' for r in success_rates]
    bars = ax.bar(samplers, success_rates, color=colors_success, alpha=0.8)

    # Add value labels
    for bar, val in zip(bars, success_rates):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}%',
                ha='center', va='bottom', fontweight='bold')

    ax.set_ylabel('Success Rate (%)', fontweight='bold')
    ax.set_title('Unique Config Rate (Higher is Better)', fontweight='bold')
    ax.set_ylim([0, 105])
    ax.axhline(y=100, color='g', linestyle='--', alpha=0.5, label='Perfect (100%)')
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend()

    plt.tight_layout()
    plt.savefig('sampler_comparison_chart.png', dpi=150, bbox_inches='tight')
    print("✓ Chart saved to: sampler_comparison_chart.png")

    # Create summary table image
    create_summary_table(results, samplers, scenarios)


def create_summary_table(results, samplers, scenarios):
    """Create a summary table as an image."""
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis('tight')
    ax.axis('off')

    # Prepare table data
    headers = ['Sampler'] + [s.replace('_', ' ').title() for s in scenarios] + ['Total Dups', 'Avg Time', 'Grade']
    table_data = []

    for sampler in samplers:
        row = [sampler]

        # Duplicates per scenario
        scenario_dups = []
        for scenario in scenarios:
            dup_count = next((r['duplicate_count'] for r in results[scenario]['results']
                             if r['sampler_name'] == sampler), 0)
            scenario_dups.append(str(dup_count))
        row.extend(scenario_dups)

        # Total duplicates
        total_dups = sum(int(d) for d in scenario_dups)
        row.append(str(total_dups))

        # Average time
        times = [next((r['duration'] for r in results[scenario]['results']
                      if r['sampler_name'] == sampler), 0) for scenario in scenarios]
        avg_time = np.mean(times) if times else 0
        row.append(f'{avg_time:.1f}s')

        # Grade
        grade = '✓ PASS' if total_dups == 0 else '✗ FAIL'
        row.append(grade)

        table_data.append(row)

    # Color cells
    cell_colors = []
    for i, row in enumerate(table_data):
        row_colors = ['lightgray']  # Sampler name
        # Get original data for coloring
        sampler = samplers[i]
        for scenario in scenarios:
            dup_count = next((r['duplicate_count'] for r in results[scenario]['results']
                             if r['sampler_name'] == sampler), 0)
            row_colors.append('lightcoral' if dup_count > 0 else 'lightgreen')
        # Total dups
        total_dups = sum(next((r['duplicate_count'] for r in results[scenario]['results']
                              if r['sampler_name'] == sampler), 0) for scenario in scenarios)
        row_colors.append('lightcoral' if total_dups > 0 else 'lightgreen')
        row_colors.append('white')  # Time
        row_colors.append('lightgreen' if '✓' in row[-1] else 'lightcoral')  # Grade
        cell_colors.append(row_colors)

    table = ax.table(cellText=table_data, colLabels=headers,
                    cellLoc='center', loc='center',
                    cellColours=cell_colors,
                    colColours=['lightblue'] * len(headers))

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    plt.title('Sampler Comparison Summary', fontsize=14, fontweight='bold', pad=20)
    plt.savefig('sampler_comparison_table.png', dpi=150, bbox_inches='tight')
    print("✓ Table saved to: sampler_comparison_table.png")


if __name__ == "__main__":
    create_comparison_chart()
    print("\n✓ All visualizations created successfully!")
    print("\nFiles generated:")
    print("  - sampler_comparison_chart.png (4-panel comparison)")
    print("  - sampler_comparison_table.png (summary table)")
