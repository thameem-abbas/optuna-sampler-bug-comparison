#!/usr/bin/env python3
"""
Comprehensive test of ALL Optuna samplers for config repetition.
Tests each sampler and records detailed metrics.
"""

import optuna
from optuna.samplers import (
    TPESampler,
    RandomSampler,
    GridSampler,
    CmaEsSampler,
    NSGAIISampler,
    QMCSampler,
    BruteForceSampler,
)

# Try to import optional samplers
try:
    from optuna.samplers import GPSampler
    HAS_GP = True
except ImportError:
    HAS_GP = False
    print("Warning: GPSampler not available (needs scipy and torch)")

try:
    from optuna_integration.botorch import BoTorchSampler
    HAS_BOTORCH = True
except ImportError:
    HAS_BOTORCH = False

import argparse
import json
import time
from typing import Dict, List, Tuple, Any, Optional
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
import traceback


@dataclass
class SamplerTestResult:
    """Results from testing a single sampler."""
    sampler_name: str
    total_trials: int
    unique_configs: int
    duplicate_count: int
    max_repeats: int
    complete_trials: int
    failed_trials: int
    error_trials: int
    duration: float
    success: bool
    error_message: Optional[str] = None
    duplicate_details: Optional[List[Dict]] = None
    duplicate_progression: Optional[List[int]] = None  # Cumulative duplicates at each trial


class AllSamplerTester:
    """Test all available Optuna samplers."""

    def __init__(self, storage: str = "sqlite:///all_samplers_test.db"):
        self.storage = storage
        self.results: List[SamplerTestResult] = []
        self.scenario_name = ""

    def get_available_samplers(self) -> Dict[str, Any]:
        """Get all available samplers with their configs."""
        samplers = {
            "Random": {
                "class": RandomSampler,
                "kwargs": {"seed": 42},
                "description": "Random sampling (baseline)"
            },
            "TPE": {
                "class": TPESampler,
                "kwargs": {"seed": 42, "n_startup_trials": 20},
                "description": "Tree-structured Parzen Estimator"
            },
            "CMA-ES": {
                "class": CmaEsSampler,
                "kwargs": {"seed": 42, "n_startup_trials": 20},
                "description": "Covariance Matrix Adaptation Evolution Strategy"
            },
            "QMC": {
                "class": QMCSampler,
                "kwargs": {"seed": 42},
                "description": "Quasi-Monte Carlo sampling"
            },
        }

        # Add GP if available
        if HAS_GP:
            samplers["GP"] = {
                "class": GPSampler,
                "kwargs": {"seed": 42},
                "description": "Gaussian Process (EXPERIMENTAL)"
            }

        # Add BoTorch if available
        if HAS_BOTORCH:
            samplers["BoTorch"] = {
                "class": BoTorchSampler,
                "kwargs": {"seed": 42},
                "description": "Bayesian Optimization with BoTorch"
            }

        return samplers

    def track_duplicates(self, trials) -> Tuple[int, int, List[Dict], int, List[int]]:
        """
        Track duplicate configurations.

        Returns:
            (unique_count, duplicate_count, duplicate_details, max_repeats, duplicate_progression)
        """
        seen_configs = {}
        duplicates = []
        duplicate_progression = []  # Cumulative count at each trial
        cumulative_dups = 0

        for trial in trials:
            if not trial.params:
                duplicate_progression.append(cumulative_dups)
                continue

            # Create hashable config key
            config_key = tuple(sorted([
                (k, round(v, 6) if isinstance(v, float) else v)
                for k, v in trial.params.items()
            ]))

            if config_key in seen_configs:
                cumulative_dups += 1
                duplicates.append({
                    'trial_number': trial.number,
                    'params': trial.params,
                    'state': trial.state.name,
                    'original_trial': seen_configs[config_key]['number'],
                    'original_state': seen_configs[config_key]['state']
                })
            else:
                seen_configs[config_key] = {
                    'number': trial.number,
                    'state': trial.state.name
                }

            duplicate_progression.append(cumulative_dups)

        # Find max repeats
        config_counts = Counter([
            tuple(sorted(t.params.items()))
            for t in trials if t.params
        ])
        max_repeats = max(config_counts.values()) if config_counts else 1

        return len(seen_configs), len(duplicates), duplicates, max_repeats, duplicate_progression

    def run_sampler_test(
        self,
        sampler_name: str,
        sampler_config: Dict,
        n_trials: int,
        failure_config: Dict,
        timeout: float = 60.0
    ) -> SamplerTestResult:
        """Run test for a single sampler."""
        print(f"\n{'='*70}")
        print(f"Testing: {sampler_name}")
        print(f"Description: {sampler_config['description']}")
        print(f"{'='*70}")

        study_name = f"sampler_test_{sampler_name.lower().replace('-', '_')}_{self.scenario_name}"

        try:
            # Delete existing study
            try:
                optuna.delete_study(study_name=study_name, storage=self.storage)
            except KeyError:
                pass

            # Create sampler
            start_time = time.time()
            sampler = sampler_config['class'](**sampler_config['kwargs'])

            # Create study
            study = optuna.create_study(
                study_name=study_name,
                storage=self.storage,
                direction="minimize",
                sampler=sampler,
                load_if_exists=False
            )

            # Run optimization
            for i in range(n_trials):
                if time.time() - start_time > timeout:
                    print(f"  Timeout reached at trial {i}")
                    break

                try:
                    trial = study.ask()

                    # Suggest parameters
                    x = trial.suggest_float('x', -10, 10)
                    y = trial.suggest_int('y', 0, 20)
                    z = trial.suggest_categorical('z', ['a', 'b', 'c'])

                    # Check failure conditions
                    should_fail = False

                    if 'fail_trial_numbers' in failure_config:
                        if trial.number in failure_config['fail_trial_numbers']:
                            should_fail = True

                    if 'fail_param_range' in failure_config:
                        for param, (low, high) in failure_config['fail_param_range'].items():
                            if param == 'x' and low <= x <= high:
                                should_fail = True
                                break

                    if 'fail_probability' in failure_config:
                        import random
                        if random.random() < failure_config['fail_probability']:
                            should_fail = True

                    if should_fail:
                        study.tell(trial, state=optuna.trial.TrialState.FAIL)
                        print(f"  Trial {trial.number}: FAIL")
                    else:
                        value = (x - 2) ** 2 + (y - 10) ** 2 + (0 if z == 'b' else 5)
                        study.tell(trial, value)
                        print(f"  Trial {trial.number}: SUCCESS -> {value:.2f}")

                except Exception as e:
                    print(f"  Trial {i}: ERROR - {e}")
                    try:
                        study.tell(trial, state=optuna.trial.TrialState.FAIL)
                    except:
                        pass

            duration = time.time() - start_time

            # Analyze results
            trials = study.get_trials(deepcopy=False)
            unique_count, duplicate_count, duplicate_details, max_repeats, duplicate_progression = self.track_duplicates(trials)

            # Count states
            complete_count = sum(1 for t in trials if t.state == optuna.trial.TrialState.COMPLETE)
            failed_count = sum(1 for t in trials if t.state == optuna.trial.TrialState.FAIL)
            error_count = len(trials) - complete_count - failed_count

            result = SamplerTestResult(
                sampler_name=sampler_name,
                total_trials=len(trials),
                unique_configs=unique_count,
                duplicate_count=duplicate_count,
                max_repeats=max_repeats,
                complete_trials=complete_count,
                failed_trials=failed_count,
                error_trials=error_count,
                duration=duration,
                success=True,
                duplicate_details=duplicate_details[:10] if duplicate_details else None,  # First 10
                duplicate_progression=duplicate_progression
            )

            print(f"\n  Results:")
            print(f"    Total trials: {len(trials)}")
            print(f"    Unique configs: {unique_count}")
            print(f"    Duplicates: {duplicate_count}")
            print(f"    Max repeats: {max_repeats}")
            print(f"    States: Complete={complete_count}, Fail={failed_count}, Error={error_count}")
            print(f"    Duration: {duration:.2f}s")

            return result

        except Exception as e:
            print(f"\n  FAILED: {e}")
            traceback.print_exc()

            return SamplerTestResult(
                sampler_name=sampler_name,
                total_trials=0,
                unique_configs=0,
                duplicate_count=0,
                max_repeats=0,
                complete_trials=0,
                failed_trials=0,
                error_trials=0,
                duration=0.0,
                success=False,
                error_message=str(e),
                duplicate_progression=None
            )

    def run_all_tests(
        self,
        scenario_name: str,
        failure_config: Dict,
        n_trials: int = 50,
        timeout: float = 60.0
    ):
        """Run tests on all available samplers."""
        self.scenario_name = scenario_name
        self.results = []

        print(f"\n{'#'*70}")
        print(f"COMPREHENSIVE SAMPLER TEST")
        print(f"Scenario: {scenario_name}")
        print(f"Trials per sampler: {n_trials}")
        print(f"Timeout per sampler: {timeout}s")
        print(f"{'#'*70}")

        samplers = self.get_available_samplers()

        for sampler_name, sampler_config in samplers.items():
            result = self.run_sampler_test(
                sampler_name,
                sampler_config,
                n_trials,
                failure_config,
                timeout
            )
            self.results.append(result)

    def print_summary(self):
        """Print summary comparison table."""
        print(f"\n{'='*100}")
        print("SAMPLER COMPARISON SUMMARY")
        print(f"{'='*100}")

        # Table header
        header = f"{'Sampler':<15} {'Trials':<8} {'Unique':<8} {'Dups':<8} {'Max Rep':<8} {'Complete':<10} {'Failed':<8} {'Time':<8} {'Status':<10}"
        print(header)
        print("-" * 100)

        # Sort by duplicate count (descending)
        sorted_results = sorted(self.results, key=lambda r: r.duplicate_count, reverse=True)

        for result in sorted_results:
            status = "✓ PASS" if result.success and result.duplicate_count == 0 else "✗ DUPS" if result.duplicate_count > 0 else "ERROR"

            row = (
                f"{result.sampler_name:<15} "
                f"{result.total_trials:<8} "
                f"{result.unique_configs:<8} "
                f"{result.duplicate_count:<8} "
                f"{result.max_repeats:<8} "
                f"{result.complete_trials:<10} "
                f"{result.failed_trials:<8} "
                f"{result.duration:<8.2f} "
                f"{status:<10}"
            )
            print(row)

        print(f"{'='*100}\n")

        # Highlight issues
        problematic = [r for r in self.results if r.success and r.duplicate_count > 0]
        if problematic:
            print(f"⚠️  SAMPLERS WITH CONFIG REPETITION:")
            for result in sorted(problematic, key=lambda r: r.duplicate_count, reverse=True):
                print(f"  - {result.sampler_name}: {result.duplicate_count} duplicates (max {result.max_repeats} repeats)")
        else:
            print("✓ No samplers showed configuration repetition!")

        print()

    def save_results(self, output_file: str = "sampler_comparison.json"):
        """Save detailed results to JSON."""
        output = {
            'scenario': self.scenario_name,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'results': [asdict(r) for r in self.results],
            'summary': {
                'total_samplers_tested': len(self.results),
                'samplers_with_duplicates': len([r for r in self.results if r.duplicate_count > 0]),
                'worst_sampler': max(self.results, key=lambda r: r.duplicate_count).sampler_name if self.results else None
            }
        }

        with open(output_file, 'w') as f:
            json.dump(output, f, indent=2)

        print(f"Results saved to: {output_file}")

        # Also save CSV for easy viewing
        import csv
        csv_file = output_file.replace('.json', '.csv')
        with open(csv_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'sampler_name', 'total_trials', 'unique_configs', 'duplicate_count',
                'max_repeats', 'complete_trials', 'failed_trials', 'error_trials',
                'duration', 'success'
            ])
            writer.writeheader()
            for result in self.results:
                row = asdict(result)
                row.pop('error_message', None)
                row.pop('duplicate_details', None)
                writer.writerow(row)

        print(f"CSV saved to: {csv_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Test all Optuna samplers for config repetition"
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="param_range_failures",
        choices=["param_range_failures", "late_failures", "random_failures", "many_failures"],
        help="Test scenario"
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=150,
        help="Number of trials per sampler (default: 150 for 3 params)"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Timeout per sampler (seconds)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="sampler_comparison.json",
        help="Output file for results"
    )

    args = parser.parse_args()

    # Define scenarios
    scenarios = {
        "param_range_failures": {
            "description": "Fail when x is in middle range",
            "config": {
                "fail_param_range": {
                    "x": (-3, 7)
                }
            }
        },
        "late_failures": {
            "description": "Start failing after 20 trials",
            "config": {
                "fail_trial_numbers": list(range(20, 100))
            }
        },
        "random_failures": {
            "description": "Random 40% failure rate",
            "config": {
                "fail_probability": 0.4
            }
        },
        "many_failures": {
            "description": "Fail every 3rd trial",
            "config": {
                "fail_trial_numbers": list(range(2, 100, 3))
            }
        }
    }

    tester = AllSamplerTester()
    tester.run_all_tests(
        args.scenario,
        scenarios[args.scenario]['config'],
        args.n_trials,
        args.timeout
    )

    tester.print_summary()
    tester.save_results(args.output)


if __name__ == "__main__":
    main()
