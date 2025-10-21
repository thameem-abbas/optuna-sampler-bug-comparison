#!/usr/bin/env python3
"""
Database analysis script to inspect Optuna's internal state and trial history.
This helps understand how Optuna is tracking and suggesting trials.
"""

import sqlite3
import pandas as pd
import argparse
from pathlib import Path
import json


class OptunaDBAnalyzer:
    """Analyzer for Optuna SQLite database."""

    def __init__(self, db_path: str = "optuna_diagnostic.db"):
        """Initialize database analyzer."""
        self.db_path = db_path
        if not Path(db_path).exists():
            raise FileNotFoundError(f"Database not found: {db_path}")

        self.conn = sqlite3.connect(db_path)
        self.cursor = self.conn.cursor()

    def get_tables(self):
        """Get list of tables in the database."""
        self.cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        return [row[0] for row in self.cursor.fetchall()]

    def get_study_info(self):
        """Get study information."""
        query = "SELECT * FROM studies"
        df = pd.read_sql_query(query, self.conn)
        return df

    def get_trial_summary(self, study_id: int = 1):
        """Get summary of all trials."""
        query = f"""
        SELECT
            trial_id,
            number,
            state,
            datetime_start,
            datetime_complete
        FROM trials
        WHERE study_id = {study_id}
        ORDER BY number
        """
        df = pd.read_sql_query(query, self.conn)
        return df

    def get_trial_params(self, study_id: int = 1):
        """Get all trial parameters."""
        query = f"""
        SELECT
            t.trial_id,
            t.number,
            t.state,
            tp.param_name,
            tp.param_value
        FROM trials t
        JOIN trial_params tp ON t.trial_id = tp.trial_id
        WHERE t.study_id = {study_id}
        ORDER BY t.number, tp.param_name
        """
        df = pd.read_sql_query(query, self.conn)
        return df

    def find_duplicate_configs(self, study_id: int = 1):
        """Find trials with duplicate parameter configurations."""
        params_df = self.get_trial_params(study_id)

        # Pivot to get one row per trial with all parameters
        pivot_df = params_df.pivot_table(
            index=['trial_id', 'number', 'state'],
            columns='param_name',
            values='param_value',
            aggfunc='first'
        ).reset_index()

        # Find duplicates based on parameter values
        param_cols = [col for col in pivot_df.columns if col not in ['trial_id', 'number', 'state']]

        duplicates = []
        seen_configs = {}

        for _, row in pivot_df.iterrows():
            config_key = tuple(row[col] for col in param_cols)

            if config_key in seen_configs:
                duplicates.append({
                    'trial_number': row['number'],
                    'trial_id': row['trial_id'],
                    'state': row['state'],
                    'duplicate_of_trial': seen_configs[config_key]['number'],
                    'duplicate_of_state': seen_configs[config_key]['state'],
                    'params': {col: row[col] for col in param_cols}
                })
            else:
                seen_configs[config_key] = {
                    'number': row['number'],
                    'state': row['state'],
                    'trial_id': row['trial_id']
                }

        return duplicates

    def get_trial_values(self, study_id: int = 1):
        """Get trial objective values."""
        query = f"""
        SELECT
            t.trial_id,
            t.number,
            t.state,
            tv.value
        FROM trials t
        LEFT JOIN trial_values tv ON t.trial_id = tv.trial_id
        WHERE t.study_id = {study_id}
        ORDER BY t.number
        """
        df = pd.read_sql_query(query, self.conn)
        return df

    def print_full_report(self, study_id: int = 1):
        """Print comprehensive analysis report."""
        print(f"\n{'='*80}")
        print("OPTUNA DATABASE ANALYSIS")
        print(f"{'='*80}\n")

        # Study info
        print("STUDY INFORMATION:")
        print("-" * 80)
        studies = self.get_study_info()
        print(studies.to_string(index=False))

        # Trial summary
        print(f"\n\nTRIAL SUMMARY:")
        print("-" * 80)
        trials = self.get_trial_summary(study_id)
        print(f"Total trials: {len(trials)}")

        state_counts = trials['state'].value_counts()
        for state, count in state_counts.items():
            print(f"  {state}: {count}")

        # Detailed trial information
        print(f"\n\nDETAILED TRIAL INFORMATION:")
        print("-" * 80)
        params_df = self.get_trial_params(study_id)
        values_df = self.get_trial_values(study_id)

        # Merge and display
        pivot_params = params_df.pivot_table(
            index=['trial_id', 'number', 'state'],
            columns='param_name',
            values='param_value',
            aggfunc='first'
        ).reset_index()

        full_df = pivot_params.merge(
            values_df[['trial_id', 'value']],
            on='trial_id',
            how='left'
        )

        print(full_df.to_string(index=False))

        # Duplicate analysis
        print(f"\n\nDUPLICATE CONFIGURATION ANALYSIS:")
        print("-" * 80)
        duplicates = self.find_duplicate_configs(study_id)

        if duplicates:
            print(f"Found {len(duplicates)} duplicate configurations:\n")
            for i, dup in enumerate(duplicates, 1):
                print(f"Duplicate #{i}:")
                print(f"  Trial {dup['trial_number']} (state: {dup['state']})")
                print(f"  Duplicates trial {dup['duplicate_of_trial']} (state: {dup['duplicate_of_state']})")
                print(f"  Parameters: {dup['params']}")
                print()
        else:
            print("No duplicate configurations found.")

        print(f"{'='*80}\n")

    def export_to_csv(self, output_dir: str = "analysis_output"):
        """Export analysis to CSV files."""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        # Export trials
        trials = self.get_trial_summary()
        trials.to_csv(output_path / "trials_summary.csv", index=False)

        # Export parameters
        params = self.get_trial_params()
        params.to_csv(output_path / "trial_params.csv", index=False)

        # Export duplicates
        duplicates = self.find_duplicate_configs()
        if duplicates:
            pd.DataFrame(duplicates).to_csv(output_path / "duplicates.csv", index=False)

        print(f"Analysis exported to {output_dir}/")

    def close(self):
        """Close database connection."""
        self.conn.close()


def main():
    parser = argparse.ArgumentParser(
        description="Analyze Optuna database for configuration repetition"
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
        help="Study ID to analyze"
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Export analysis to CSV files"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="analysis_output",
        help="Output directory for exports"
    )

    args = parser.parse_args()

    try:
        analyzer = OptunaDBAnalyzer(args.db)
        analyzer.print_full_report(args.study_id)

        if args.export:
            analyzer.export_to_csv(args.output_dir)

        analyzer.close()

    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Run diagnostic_study.py first to create the database.")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
