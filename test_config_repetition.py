#!/usr/bin/env python3
"""
Test for ACTUAL config repetition bug - where GPSampler suggests
the same parameter VALUES multiple times (not empty configs).

This is the real issue: GPSampler is working and suggesting parameters,
but it's repeating the exact same configurations even after they've failed.
"""

import optuna
from optuna.samplers import TPESampler, GPSampler
from optuna.trial import TrialState
import argparse
from typing import Dict, List, Tuple
import json


class ConfigRepetitionDetector:
    """Detect when identical parameter configurations are repeated."""

    def __init__(self, sampler_name: str = "gp", seed: int = 42):
        self.sampler_name = sampler_name
        self.seed = seed
        self.seen_configs: Dict[Tuple, List[int]] = {}  # config -> trial numbers

    def create_study(self, study_name: str, clean: bool = True):
        """Create study with specified sampler."""
        storage = "sqlite:///config_repetition.db"

        if clean:
            try:
                optuna.delete_study(study_name=study_name, storage=storage)
                print(f"Deleted existing study: {study_name}")
            except KeyError:
                pass

        if self.sampler_name.lower() == "gp":
            sampler = GPSampler(seed=self.seed)
            sampler_desc = "GPSampler"
        else:
            sampler = TPESampler(seed=self.seed)
            sampler_desc = "TPESampler"

        study = optuna.create_study(
            study_name=study_name,
            storage=storage,
            direction="minimize",
            sampler=sampler,
            load_if_exists=False
        )

        print(f"Study: {study_name}")
        print(f"Sampler: {sampler_desc}")
        print(f"Storage: {storage}\n")

        return study

    def track_config(self, trial_number: int, params: dict) -> bool:
        """
        Track configuration and detect if it's a repeat.

        Returns:
            True if this is a repeated configuration
        """
        # Create hashable key from parameters
        # Round floats to avoid floating point comparison issues
        config_key = tuple(sorted([
            (k, round(v, 6) if isinstance(v, float) else v)
            for k, v in params.items()
        ]))

        if config_key in self.seen_configs:
            self.seen_configs[config_key].append(trial_number)
            return True
        else:
            self.seen_configs[config_key] = [trial_number]
            return False

    def run_experiment(self, study, n_trials: int, fail_config: dict):
        """Run optimization and track config repetition."""
        print(f"{'='*70}")
        print(f"Running {n_trials} trials")
        print(f"Failure config: {json.dumps(fail_config, indent=2)}")
        print(f"{'='*70}\n")

        repetitions = []

        for i in range(n_trials):
            trial = study.ask()

            # Suggest parameters (this populates trial.params)
            try:
                x = trial.suggest_float('x', -10, 10)
                y = trial.suggest_int('y', 0, 20)
                z = trial.suggest_categorical('z', ['a', 'b', 'c'])
                params = {'x': x, 'y': y, 'z': z}
            except Exception as e:
                print(f"Trial {trial.number}: ERROR suggesting params: {e}")
                study.tell(trial, state=TrialState.FAIL)
                continue

            # Check if params were actually set
            if len(trial.params) == 0:
                print(f"Trial {trial.number}: EMPTY PARAMS after suggest (different bug!)")
                study.tell(trial, state=TrialState.FAIL)
                continue

            # Check for repetition
            is_repeat = self.track_config(trial.number, params)

            if is_repeat:
                original_trials = self.seen_configs[tuple(sorted([
                    (k, round(v, 6) if isinstance(v, float) else v)
                    for k, v in params.items()
                ]))]
                repetitions.append({
                    'trial': trial.number,
                    'params': params,
                    'original_trials': original_trials[:-1]  # Exclude current
                })

            # Evaluate objective
            try:
                # Check failure conditions
                should_fail = False

                # Fail specific trial numbers
                if 'fail_trial_numbers' in fail_config:
                    if trial.number in fail_config['fail_trial_numbers']:
                        should_fail = True

                # Fail specific parameter ranges
                if 'fail_param_range' in fail_config:
                    for param, (low, high) in fail_config['fail_param_range'].items():
                        if param in params:
                            val = params[param]
                            if isinstance(val, (int, float)) and low <= val <= high:
                                should_fail = True
                                break

                # Fail random percentage
                if 'fail_probability' in fail_config:
                    import random
                    if random.random() < fail_config['fail_probability']:
                        should_fail = True

                if should_fail:
                    status = "FAIL (forced)"
                    if is_repeat:
                        status += " *** REPEAT ***"
                    print(f"Trial {trial.number}: {status} - x={x:.4f}, y={y}, z={z}")
                    raise ValueError("Forced failure")

                # Calculate objective
                value = (x - 2) ** 2 + (y - 10) ** 2 + (0 if z == 'b' else 5)
                status = "SUCCESS"
                if is_repeat:
                    status += " *** REPEAT ***"
                print(f"Trial {trial.number}: {status} - x={x:.4f}, y={y}, z={z} -> {value:.2f}")
                study.tell(trial, value)

            except Exception as e:
                study.tell(trial, state=TrialState.FAIL)

        return repetitions

    def print_analysis(self, study, repetitions):
        """Print detailed analysis of repetitions."""
        print(f"\n{'='*70}")
        print("REPETITION ANALYSIS")
        print(f"{'='*70}")

        trials = study.get_trials(deepcopy=False)
        complete_count = sum(1 for t in trials if t.state == TrialState.COMPLETE)
        fail_count = sum(1 for t in trials if t.state == TrialState.FAIL)

        print(f"Total trials: {len(trials)}")
        print(f"Complete: {complete_count}")
        print(f"Failed: {fail_count}")
        print(f"Unique configs: {len(self.seen_configs)}")
        print(f"Repeated configs: {len(repetitions)}")

        if repetitions:
            print(f"\n{'='*70}")
            print("REPEATED CONFIGURATIONS DETECTED:")
            print(f"{'='*70}")

            for i, rep in enumerate(repetitions, 1):
                print(f"\nRepetition #{i}:")
                print(f"  Trial {rep['trial']} repeats config from trial(s): {rep['original_trials']}")
                print(f"  Parameters: x={rep['params']['x']:.4f}, y={rep['params']['y']}, z={rep['params']['z']}")

                # Get state of original trials
                for orig in rep['original_trials']:
                    orig_trial = trials[orig]
                    print(f"    Trial {orig}: state={orig_trial.state.name}")

            print(f"\n{'='*70}")
            print("KEY FINDING:")
            print(f"GPSampler suggested the same config {len(repetitions)} times!")
            print("This is the bug we're investigating.")
            print(f"{'='*70}")
        else:
            print("\nNo repeated configurations found.")
            print("Sampler is working correctly - each trial gets unique config.")

        print()


def main():
    parser = argparse.ArgumentParser(
        description="Test for actual config repetition (not empty configs)"
    )
    parser.add_argument(
        "--sampler",
        type=str,
        default="gp",
        choices=["gp", "tpe"],
        help="Sampler to test"
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=40,
        help="Number of trials"
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="param_range_failures",
        choices=["many_failures", "early_failures", "param_range_failures", "random_failures", "late_failures"],
        help="Failure scenario"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )

    args = parser.parse_args()

    # Define scenarios
    scenarios = {
        "many_failures": {
            "description": "Let GPSampler warm up, then fail many trials",
            "config": {
                "fail_trial_numbers": list(range(15, 50, 2))  # Start failing after trial 15
            }
        },
        "early_failures": {
            "description": "Fail many early trials",
            "config": {
                "fail_trial_numbers": [0, 1, 2, 3, 4, 5, 8, 10, 12, 15, 18, 20]
            }
        },
        "param_range_failures": {
            "description": "Fail when x is in middle range (realistic scenario)",
            "config": {
                "fail_param_range": {
                    "x": (-3, 7)  # Fail if -3 <= x <= 7 (covers optimal region)
                }
            }
        },
        "random_failures": {
            "description": "Random 40% failure rate",
            "config": {
                "fail_probability": 0.4
            }
        },
        "late_failures": {
            "description": "Start failing after 20 successful trials",
            "config": {
                "fail_trial_numbers": list(range(20, 50))  # Fail all after trial 20
            }
        }
    }

    print(f"\n{'#'*70}")
    print(f"CONFIG REPETITION TEST")
    print(f"Scenario: {args.scenario}")
    print(f"Description: {scenarios[args.scenario]['description']}")
    print(f"{'#'*70}\n")

    # Run test
    detector = ConfigRepetitionDetector(sampler_name=args.sampler, seed=args.seed)
    study_name = f"repeat_test_{args.sampler}_{args.scenario}"
    study = detector.create_study(study_name, clean=True)

    repetitions = detector.run_experiment(
        study,
        args.n_trials,
        scenarios[args.scenario]['config']
    )

    detector.print_analysis(study, repetitions)


if __name__ == "__main__":
    main()
