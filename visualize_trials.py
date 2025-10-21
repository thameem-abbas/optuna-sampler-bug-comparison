#!/usr/bin/env python3
"""
Visualization script for Optuna trials.
Creates plots to help understand trial distribution and identify patterns.
"""

import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
import argparse
import numpy as np


class TrialVisualizer:
    """Visualize Optuna trial results."""

    def __init__(self, db_path: str = "optuna_diagnostic.db", study_id: int = 1):
        """Initialize visualizer."""
        self.db_path = db_path
        self.study_id = study_id

        if not Path(db_path).exists():
            raise FileNotFoundError(f"Database not found: {db_path}")

        self.conn = sqlite3.connect(db_path)
        self._load_data()

    def _load_data(self):
        """Load trial data from database."""
        # Get trial summary
        query = f"""
        SELECT
            t.trial_id,
            t.number,
            t.state,
            tv.value
        FROM trials t
        LEFT JOIN trial_values tv ON t.trial_id = tv.trial_id
        WHERE t.study_id = {self.study_id}
        ORDER BY t.number
        """
        self.trials_df = pd.read_sql_query(query, self.conn)

        # Get parameters
        query = f"""
        SELECT
            t.trial_id,
            t.number,
            t.state,
            tp.param_name,
            tp.param_value
        FROM trials t
        JOIN trial_params tp ON t.trial_id = tp.trial_id
        WHERE t.study_id = {self.study_id}
        ORDER BY t.number, tp.param_name
        """
        params_df = pd.read_sql_query(query, self.conn)

        # Pivot parameters
        self.params_pivot = params_df.pivot_table(
            index=['trial_id', 'number', 'state'],
            columns='param_name',
            values='param_value',
            aggfunc='first'
        ).reset_index()

        # Merge with trial values
        self.full_df = self.params_pivot.merge(
            self.trials_df[['trial_id', 'value']],
            on='trial_id',
            how='left'
        )

    def plot_trial_states_timeline(self, ax=None):
        """Plot trial states over time."""
        if ax is None:
            fig, ax = plt.subplots(figsize=(12, 6))

        # Color map for states
        color_map = {
            'COMPLETE': 'green',
            'FAIL': 'red',
            'RUNNING': 'orange',
            'PRUNED': 'yellow'
        }

        # Plot each trial
        for _, row in self.trials_df.iterrows():
            color = color_map.get(row['state'], 'gray')
            ax.scatter(row['number'], 0, c=color, s=200, marker='o', alpha=0.7)
            ax.text(row['number'], 0.02, str(row['number']),
                   ha='center', va='bottom', fontsize=8)

        ax.set_xlabel('Trial Number', fontsize=12)
        ax.set_title('Trial States Timeline', fontsize=14, fontweight='bold')
        ax.set_ylim(-0.1, 0.1)
        ax.set_yticks([])
        ax.grid(True, axis='x', alpha=0.3)

        # Legend
        legend_elements = [mpatches.Patch(color=color, label=state)
                          for state, color in color_map.items()
                          if state in self.trials_df['state'].values]
        ax.legend(handles=legend_elements, loc='upper right')

        return ax

    def plot_parameter_distribution(self, param_name: str, ax=None):
        """Plot parameter distribution colored by trial state."""
        if ax is None:
            fig, ax = plt.subplots(figsize=(12, 6))

        if param_name not in self.full_df.columns:
            ax.text(0.5, 0.5, f"Parameter '{param_name}' not found",
                   ha='center', va='center', transform=ax.transAxes)
            return ax

        color_map = {
            'COMPLETE': 'green',
            'FAIL': 'red',
            'RUNNING': 'orange',
            'PRUNED': 'yellow'
        }

        for state in self.full_df['state'].unique():
            state_data = self.full_df[self.full_df['state'] == state]
            color = color_map.get(state, 'gray')

            # Check if parameter is numeric or categorical
            try:
                values = pd.to_numeric(state_data[param_name])
                ax.scatter(state_data['number'], values,
                          c=color, label=state, alpha=0.7, s=100)
            except (ValueError, TypeError):
                # Categorical parameter - convert to numeric for plotting
                unique_vals = self.full_df[param_name].unique()
                val_to_num = {val: i for i, val in enumerate(unique_vals)}
                numeric_vals = state_data[param_name].map(val_to_num)

                ax.scatter(state_data['number'], numeric_vals,
                          c=color, label=state, alpha=0.7, s=100)
                ax.set_yticks(range(len(unique_vals)))
                ax.set_yticklabels(unique_vals)

        ax.set_xlabel('Trial Number', fontsize=12)
        ax.set_ylabel(param_name, fontsize=12)
        ax.set_title(f'Parameter Distribution: {param_name}', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        return ax

    def plot_duplicate_analysis(self, ax=None):
        """Plot analysis of duplicate configurations."""
        if ax is None:
            fig, ax = plt.subplots(figsize=(12, 6))

        # Find duplicates
        param_cols = [col for col in self.full_df.columns
                     if col not in ['trial_id', 'number', 'state', 'value']]

        seen_configs = {}
        duplicates = []

        for _, row in self.full_df.iterrows():
            config_key = tuple(row[col] for col in param_cols)

            if config_key in seen_configs:
                duplicates.append({
                    'trial_number': row['number'],
                    'original_trial': seen_configs[config_key],
                    'state': row['state']
                })
            else:
                seen_configs[config_key] = row['number']

        if not duplicates:
            ax.text(0.5, 0.5, "No duplicate configurations found",
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=14, bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
        else:
            # Plot connections between original and duplicate trials
            for dup in duplicates:
                ax.plot([dup['original_trial'], dup['trial_number']],
                       [0, 1], 'r--', alpha=0.5, linewidth=2)
                ax.scatter([dup['original_trial']], [0],
                          c='blue', s=200, marker='o', zorder=3)
                ax.scatter([dup['trial_number']], [1],
                          c='red', s=200, marker='o', zorder=3)

                # Add labels
                ax.text(dup['original_trial'], -0.05, str(dup['original_trial']),
                       ha='center', va='top', fontsize=8)
                ax.text(dup['trial_number'], 1.05, str(dup['trial_number']),
                       ha='center', va='bottom', fontsize=8)

            ax.set_ylim(-0.2, 1.2)
            ax.set_xlabel('Trial Number', fontsize=12)
            ax.set_title(f'Duplicate Configurations Found: {len(duplicates)}',
                        fontsize=14, fontweight='bold', color='red')
            ax.set_yticks([0, 1])
            ax.set_yticklabels(['Original', 'Duplicate'])
            ax.grid(True, axis='x', alpha=0.3)

        return ax

    def plot_objective_values(self, ax=None):
        """Plot objective values for completed trials."""
        if ax is None:
            fig, ax = plt.subplots(figsize=(12, 6))

        complete_trials = self.full_df[self.full_df['state'] == 'COMPLETE']

        if len(complete_trials) == 0:
            ax.text(0.5, 0.5, "No completed trials",
                   ha='center', va='center', transform=ax.transAxes)
            return ax

        ax.plot(complete_trials['number'], complete_trials['value'],
               'o-', color='blue', alpha=0.6, linewidth=2, markersize=8)

        # Highlight best value
        if not complete_trials['value'].isna().all():
            best_idx = complete_trials['value'].idxmin()
            best_trial = complete_trials.loc[best_idx]
            ax.scatter([best_trial['number']], [best_trial['value']],
                      c='gold', s=300, marker='*', zorder=5,
                      edgecolors='black', linewidths=2,
                      label=f'Best: Trial {best_trial["number"]}')

        ax.set_xlabel('Trial Number', fontsize=12)
        ax.set_ylabel('Objective Value', fontsize=12)
        ax.set_title('Objective Values (Completed Trials)', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        return ax

    def create_full_report(self, output_file: str = "trial_analysis.png"):
        """Create comprehensive visualization report."""
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

        # Timeline
        ax1 = fig.add_subplot(gs[0, :])
        self.plot_trial_states_timeline(ax1)

        # Objective values
        ax2 = fig.add_subplot(gs[1, :])
        self.plot_objective_values(ax2)

        # Parameter distributions
        param_cols = [col for col in self.full_df.columns
                     if col not in ['trial_id', 'number', 'state', 'value']]

        for i, param in enumerate(param_cols[:2]):  # First 2 parameters
            ax = fig.add_subplot(gs[2, i])
            self.plot_parameter_distribution(param, ax)

        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {output_file}")

        # Create duplicate analysis separately
        fig2, ax = plt.subplots(figsize=(14, 6))
        self.plot_duplicate_analysis(ax)
        duplicate_file = output_file.replace('.png', '_duplicates.png')
        plt.savefig(duplicate_file, dpi=150, bbox_inches='tight')
        print(f"Duplicate analysis saved to {duplicate_file}")

        return output_file, duplicate_file

    def close(self):
        """Close database connection."""
        self.conn.close()


def main():
    parser = argparse.ArgumentParser(
        description="Visualize Optuna trial results"
    )
    parser.add_argument(
        "--db",
        type=str,
        default="optuna_diagnostic.db",
        help="Database file path"
    )
    parser.add_argument(
        "--study-id",
        type=int,
        default=1,
        help="Study ID to visualize"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="trial_analysis.png",
        help="Output file path"
    )

    args = parser.parse_args()

    try:
        visualizer = TrialVisualizer(args.db, args.study_id)
        visualizer.create_full_report(args.output)
        visualizer.close()

        print("\nVisualization complete!")

    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Run diagnostic_study.py first to create the database.")
        return 1

    except Exception as e:
        print(f"Error creating visualization: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
