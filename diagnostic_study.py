#!/usr/bin/env python3
"""
Diagnostic script to investigate Optuna config repetition issue.
This script helps test different scenarios where Optuna might repeat configurations
even with retry_failed_trial=0.
"""

import optuna
import sqlite3
from typing import Optional, Dict, Any, List
import argparse
import json
from pathlib import Path


class OptunaConfigDiagnostic:
    """Diagnostic tool for investigating Optuna configuration repetition."""

    def __init__(self,
                 storage_name: str = "sqlite:///optuna_diagnostic.db",
                 study_name: str = "diagnostic_study",
                 clean_start: bool = False,
                 sampler_name: str = "tpe"):
        """
        Initialize the diagnostic tool.

        Args:
            storage_name: Database connection string
            study_name: Name of the study
            clean_start: If True, delete existing study
            sampler_name: Sampler to use ('tpe' or 'gp')
        """
        self.storage_name = storage_name
        self.study_name = study_name

        if clean_start:
            try:
                optuna.delete_study(study_name=study_name, storage=storage_name)
                print(f"Deleted existing study: {study_name}")
            except KeyError:
                print(f"No existing study to delete: {study_name}")

        # Select sampler
        if sampler_name.lower() == "gp":
            sampler = optuna.samplers.GPSampler(seed=42)
            sampler_desc = "GPSampler (Gaussian Process)"
        else:
            sampler = optuna.samplers.TPESampler(seed=42)
            sampler_desc = "TPESampler (Tree-structured Parzen Estimator)"

        # Create study with retry_failed_trial=0
        self.study = optuna.create_study(
            study_name=study_name,
            storage=storage_name,
            direction="minimize",
            load_if_exists=not clean_start,
            sampler=sampler
        )

        print(f"Study created/loaded: {study_name}")
        print(f"Storage: {storage_name}")
        print(f"Sampler: {sampler_desc}")
        print(f"Note: Optuna does not retry failed trials by default")

    def objective_function(self, trial: optuna.Trial,
                          failure_config: Optional[Dict[str, Any]] = None) -> float:
        """
        Sample objective function with configurable failure conditions.

        Args:
            trial: Optuna trial object
            failure_config: Configuration for when to fail trials
                - 'fail_on_params': Dict of param values that should cause failure
                - 'fail_probability': Probability of random failure (0-1)
                - 'fail_trial_numbers': List of trial numbers to fail

        Returns:
            Objective value
        """
        # Suggest hyperparameters
        x = trial.suggest_float('x', -10, 10)
        y = trial.suggest_int('y', 0, 20)
        z = trial.suggest_categorical('z', ['a', 'b', 'c'])

        # Check failure conditions
        if failure_config:
            # Fail on specific parameter values
            if 'fail_on_params' in failure_config:
                fail_params = failure_config['fail_on_params']
                should_fail = True
                for param, value in fail_params.items():
                    if param == 'x' and not (value[0] <= x <= value[1]):
                        should_fail = False
                    elif param == 'y' and y not in value:
                        should_fail = False
                    elif param == 'z' and z not in value:
                        should_fail = False

                if should_fail:
                    print(f"Trial {trial.number}: FAILING due to param match - x={x:.2f}, y={y}, z={z}")
                    raise ValueError("Simulated failure based on parameters")

            # Fail specific trial numbers
            if 'fail_trial_numbers' in failure_config:
                if trial.number in failure_config['fail_trial_numbers']:
                    print(f"Trial {trial.number}: FAILING by trial number - x={x:.2f}, y={y}, z={z}")
                    raise ValueError(f"Simulated failure for trial {trial.number}")

            # Random failure
            if 'fail_probability' in failure_config:
                import random
                if random.random() < failure_config['fail_probability']:
                    print(f"Trial {trial.number}: FAILING randomly - x={x:.2f}, y={y}, z={z}")
                    raise ValueError("Random failure")

        # Simple objective function
        result = (x - 2) ** 2 + (y - 10) ** 2 + (0 if z == 'b' else 5)
        print(f"Trial {trial.number}: SUCCESS - x={x:.2f}, y={y}, z={z} -> {result:.2f}")
        return result

    def run_optimization(self,
                        n_trials: int = 20,
                        failure_config: Optional[Dict[str, Any]] = None):
        """
        Run optimization with specified configuration.

        Args:
            n_trials: Number of trials to run
            failure_config: Failure configuration for the objective function
        """
        print(f"\n{'='*70}")
        print(f"Running optimization: {n_trials} trials")
        print(f"Failure config: {json.dumps(failure_config, indent=2) if failure_config else 'None'}")
        print(f"{'='*70}\n")

        for i in range(n_trials):
            try:
                trial = self.study.ask()
                value = self.objective_function(trial, failure_config)
                self.study.tell(trial, value)
            except Exception as e:
                # Mark trial as failed
                self.study.tell(trial, state=optuna.trial.TrialState.FAIL)
                print(f"  -> Marked as FAILED\n")

    def analyze_trials(self) -> Dict[str, Any]:
        """
        Analyze trials for duplicate configurations.

        Returns:
            Dictionary with analysis results
        """
        trials = self.study.get_trials(deepcopy=False)

        # Track parameter combinations
        param_combinations = {}
        duplicates = []

        for trial in trials:
            # Create a hashable representation of parameters
            param_tuple = tuple(sorted(trial.params.items()))

            if param_tuple in param_combinations:
                duplicates.append({
                    'params': trial.params,
                    'original_trial': param_combinations[param_tuple],
                    'duplicate_trial': trial.number,
                    'original_state': trials[param_combinations[param_tuple]].state.name,
                    'duplicate_state': trial.state.name
                })
            else:
                param_combinations[param_tuple] = trial.number

        # Count states
        state_counts = {}
        for trial in trials:
            state = trial.state.name
            state_counts[state] = state_counts.get(state, 0) + 1

        analysis = {
            'total_trials': len(trials),
            'unique_configs': len(param_combinations),
            'duplicate_count': len(duplicates),
            'duplicates': duplicates,
            'state_counts': state_counts
        }

        return analysis

    def print_analysis(self):
        """Print analysis of trials."""
        analysis = self.analyze_trials()

        print(f"\n{'='*70}")
        print("TRIAL ANALYSIS")
        print(f"{'='*70}")
        print(f"Total trials: {analysis['total_trials']}")
        print(f"Unique configs: {analysis['unique_configs']}")
        print(f"Duplicate configs: {analysis['duplicate_count']}")
        print(f"\nState distribution:")
        for state, count in analysis['state_counts'].items():
            print(f"  {state}: {count}")

        if analysis['duplicates']:
            print(f"\n{'='*70}")
            print("DUPLICATE CONFIGURATIONS FOUND:")
            print(f"{'='*70}")
            for i, dup in enumerate(analysis['duplicates'], 1):
                print(f"\nDuplicate #{i}:")
                print(f"  Parameters: {dup['params']}")
                print(f"  Original trial: {dup['original_trial']} (State: {dup['original_state']})")
                print(f"  Duplicate trial: {dup['duplicate_trial']} (State: {dup['duplicate_state']})")
        else:
            print("\nNo duplicate configurations found.")

        print(f"{'='*70}\n")

        return analysis


def main():
    parser = argparse.ArgumentParser(
        description="Diagnostic tool for Optuna configuration repetition"
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="basic_failures",
        choices=["basic_failures", "early_failures", "random_failures", "param_based_failures", "custom"],
        help="Test scenario to run"
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=30,
        help="Number of trials to run"
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Clean start (delete existing study)"
    )
    parser.add_argument(
        "--db",
        type=str,
        default="sqlite:///optuna_diagnostic.db",
        help="Database storage string"
    )
    parser.add_argument(
        "--study-name",
        type=str,
        default="diagnostic_study",
        help="Study name"
    )
    parser.add_argument(
        "--sampler",
        type=str,
        default="tpe",
        choices=["tpe", "gp"],
        help="Sampler to use: tpe (TPESampler) or gp (GPSampler)"
    )

    args = parser.parse_args()

    # Initialize diagnostic tool
    diagnostic = OptunaConfigDiagnostic(
        storage_name=args.db,
        study_name=args.study_name,
        clean_start=args.clean,
        sampler_name=args.sampler
    )

    # Define scenarios
    scenarios = {
        "basic_failures": {
            "description": "Fail specific trial numbers to see if configs repeat",
            "config": {
                "fail_trial_numbers": [2, 5, 8, 12, 15]
            }
        },
        "early_failures": {
            "description": "Fail first few trials heavily",
            "config": {
                "fail_trial_numbers": [0, 1, 2, 3, 4, 10, 11]
            }
        },
        "random_failures": {
            "description": "Random 30% failure rate",
            "config": {
                "fail_probability": 0.3
            }
        },
        "param_based_failures": {
            "description": "Fail when parameters in specific ranges",
            "config": {
                "fail_on_params": {
                    "x": [-5, 5],  # Fail if x is between -5 and 5
                    "z": ["a"]     # Fail if z is 'a'
                }
            }
        }
    }

    if args.scenario in scenarios:
        scenario = scenarios[args.scenario]
        print(f"\n{'#'*70}")
        print(f"SCENARIO: {args.scenario}")
        print(f"Description: {scenario['description']}")
        print(f"{'#'*70}\n")

        diagnostic.run_optimization(
            n_trials=args.n_trials,
            failure_config=scenario['config']
        )
    else:
        # Custom scenario
        diagnostic.run_optimization(n_trials=args.n_trials)

    # Analyze results
    diagnostic.print_analysis()


if __name__ == "__main__":
    main()
