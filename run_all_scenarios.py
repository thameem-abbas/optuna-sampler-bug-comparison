#!/usr/bin/env python3
"""
Run all diagnostic scenarios and compare results.
This script automates testing multiple scenarios to help identify patterns.
"""

import subprocess
import sys
from pathlib import Path
import json
import time


class ScenarioRunner:
    """Run multiple diagnostic scenarios."""

    def __init__(self, base_db: str = "sqlite:///optuna_diagnostic.db"):
        self.base_db = base_db
        self.results = {}

    def run_scenario(self, scenario_name: str, n_trials: int = 30, clean: bool = True):
        """Run a single scenario."""
        print(f"\n{'#'*80}")
        print(f"RUNNING SCENARIO: {scenario_name}")
        print(f"{'#'*80}\n")

        # Construct command
        cmd = [
            sys.executable,
            "diagnostic_study.py",
            "--scenario", scenario_name,
            "--n-trials", str(n_trials),
            "--db", self.base_db,
            "--study-name", f"study_{scenario_name}"
        ]

        if clean:
            cmd.append("--clean")

        # Run the scenario
        start_time = time.time()
        result = subprocess.run(cmd, capture_output=True, text=True)
        duration = time.time() - start_time

        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)

        # Parse output to extract duplicate count
        duplicate_count = 0
        for line in result.stdout.split('\n'):
            if 'Duplicate configs:' in line:
                try:
                    duplicate_count = int(line.split(':')[1].strip())
                except:
                    pass

        self.results[scenario_name] = {
            'return_code': result.returncode,
            'duration': duration,
            'duplicate_count': duplicate_count,
            'success': result.returncode == 0
        }

        return result.returncode == 0

    def run_all_scenarios(self, n_trials: int = 30):
        """Run all predefined scenarios."""
        scenarios = [
            "basic_failures",
            "early_failures",
            "random_failures",
            "param_based_failures"
        ]

        for scenario in scenarios:
            self.run_scenario(scenario, n_trials=n_trials, clean=True)
            time.sleep(1)  # Brief pause between scenarios

    def print_summary(self):
        """Print summary of all scenario results."""
        print(f"\n{'='*80}")
        print("SCENARIO COMPARISON SUMMARY")
        print(f"{'='*80}\n")

        print(f"{'Scenario':<25} {'Status':<10} {'Duplicates':<12} {'Duration':<10}")
        print("-" * 80)

        for scenario, result in self.results.items():
            status = "PASS" if result['success'] else "FAIL"
            duplicates = result['duplicate_count']
            duration = f"{result['duration']:.2f}s"

            # Highlight scenarios with duplicates
            if duplicates > 0:
                print(f"{scenario:<25} {status:<10} {duplicates:<12} {duration:<10} *** DUPLICATES FOUND ***")
            else:
                print(f"{scenario:<25} {status:<10} {duplicates:<12} {duration:<10}")

        print(f"\n{'='*80}\n")

        # Additional insights
        scenarios_with_duplicates = [s for s, r in self.results.items() if r['duplicate_count'] > 0]
        if scenarios_with_duplicates:
            print(f"WARNING: {len(scenarios_with_duplicates)} scenario(s) showed config repetition:")
            for scenario in scenarios_with_duplicates:
                print(f"  - {scenario}: {self.results[scenario]['duplicate_count']} duplicates")
        else:
            print("No duplicate configurations detected in any scenario.")

        print()

    def save_results(self, output_file: str = "scenario_results.json"):
        """Save results to JSON file."""
        with open(output_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"Results saved to {output_file}")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Run all diagnostic scenarios"
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=30,
        help="Number of trials per scenario"
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        help="Specific scenarios to run (default: all)"
    )
    parser.add_argument(
        "--save-results",
        action="store_true",
        help="Save results to JSON file"
    )

    args = parser.parse_args()

    runner = ScenarioRunner()

    if args.scenarios:
        for scenario in args.scenarios:
            runner.run_scenario(scenario, n_trials=args.n_trials)
    else:
        runner.run_all_scenarios(n_trials=args.n_trials)

    runner.print_summary()

    if args.save_results:
        runner.save_results()


if __name__ == "__main__":
    main()
