#!/usr/bin/env python3
"""
Example workarounds for GPSampler configuration repetition bug.
Demonstrates safe practices when using GPSampler or alternatives.
"""

import optuna
from optuna.samplers import TPESampler, GPSampler
from optuna.trial import Trial, TrialState


# ============================================================================
# WORKAROUND 1: Use TPESampler (RECOMMENDED)
# ============================================================================

def workaround_1_use_tpe():
    """
    Best practice: Use TPESampler instead of GPSampler.
    TPESampler doesn't have the configuration repetition bug.
    """
    print("WORKAROUND 1: Using TPESampler")
    print("=" * 70)

    study = optuna.create_study(
        study_name="workaround_1_tpe",
        storage="sqlite:///workarounds.db",
        direction="minimize",
        sampler=TPESampler(seed=42),  # No repetition issues
        load_if_exists=False
    )

    def objective(trial):
        x = trial.suggest_float('x', -10, 10)
        y = trial.suggest_int('y', 0, 20)

        # Simulate some failures
        if trial.number in [2, 5, 8]:
            raise ValueError("Simulated failure")

        return (x - 2) ** 2 + (y - 10) ** 2

    study.optimize(objective, n_trials=20, catch=(ValueError,))

    print(f"Completed trials: {len([t for t in study.trials if t.state == TrialState.COMPLETE])}")
    print(f"Failed trials: {len([t for t in study.trials if t.state == TrialState.FAIL])}")
    print(f"Best value: {study.best_value}")
    print()


# ============================================================================
# WORKAROUND 2: Monitored Ask/Tell with GPSampler
# ============================================================================

def workaround_2_monitored_gp():
    """
    If you must use GPSampler, monitor for empty parameter dictionaries
    and implement safety stops.
    """
    print("WORKAROUND 2: Monitored GPSampler with safety checks")
    print("=" * 70)

    study = optuna.create_study(
        study_name="workaround_2_monitored",
        storage="sqlite:///workarounds.db",
        direction="minimize",
        sampler=GPSampler(seed=42),
        load_if_exists=False
    )

    consecutive_empty_params = 0
    max_empty_params = 3  # Safety threshold

    for i in range(30):
        trial = study.ask()

        # SAFETY CHECK: Detect empty parameters
        if len(trial.params) == 0:
            consecutive_empty_params += 1
            print(f"WARNING: Trial {trial.number} has empty parameters!")

            if consecutive_empty_params >= max_empty_params:
                print(f"ERROR: GPSampler stopped suggesting parameters after {trial.number} trials")
                print("Recommendation: Switch to TPESampler or investigate data quality")
                study.tell(trial, state=TrialState.FAIL)
                break

            study.tell(trial, state=TrialState.FAIL)
            continue
        else:
            consecutive_empty_params = 0  # Reset counter

        # Normal objective evaluation
        try:
            x = trial.params.get('x')
            y = trial.params.get('y')

            if x is None or y is None:
                raise ValueError("Parameters not properly suggested")

            # Simulate some failures
            if trial.number in [2, 5, 8]:
                raise ValueError("Simulated failure")

            value = (x - 2) ** 2 + (y - 10) ** 2
            study.tell(trial, value)
            print(f"Trial {trial.number}: x={x:.2f}, y={y} -> {value:.2f}")

        except Exception as e:
            print(f"Trial {trial.number} failed: {e}")
            study.tell(trial, state=TrialState.FAIL)

    print(f"\nCompleted trials: {len([t for t in study.trials if t.state == TrialState.COMPLETE])}")
    print(f"Failed trials: {len([t for t in study.trials if t.state == TrialState.FAIL])}")
    print()


# ============================================================================
# WORKAROUND 3: Hybrid Sampler Strategy
# ============================================================================

def workaround_3_hybrid():
    """
    Use TPESampler for warmup, only switch to GPSampler when enough
    successful trials exist.
    """
    print("WORKAROUND 3: Hybrid TPE -> GP strategy")
    print("=" * 70)

    # Start with TPE
    study = optuna.create_study(
        study_name="workaround_3_hybrid",
        storage="sqlite:///workarounds.db",
        direction="minimize",
        sampler=TPESampler(seed=42),
        load_if_exists=False
    )

    n_warmup = 15
    n_total = 40

    def objective(trial):
        x = trial.suggest_float('x', -10, 10)
        y = trial.suggest_int('y', 0, 20)

        # Simulate some failures
        if trial.number in [2, 5, 8, 12]:
            raise ValueError("Simulated failure")

        return (x - 2) ** 2 + (y - 10) ** 2

    # Phase 1: Warmup with TPESampler
    print(f"Phase 1: Warmup with TPESampler ({n_warmup} trials)")
    study.optimize(objective, n_trials=n_warmup, catch=(ValueError,))

    # Check if we have enough successful trials
    successful = [t for t in study.trials if t.state == TrialState.COMPLETE]
    print(f"Successful trials after warmup: {len(successful)}")

    if len(successful) >= 10:
        # Phase 2: Switch to GPSampler
        print(f"\nPhase 2: Switching to GPSampler for remaining trials")

        # Create new study with GPSampler (using same storage)
        study_gp = optuna.create_study(
            study_name=study.study_name,
            storage="sqlite:///workarounds.db",
            direction="minimize",
            sampler=GPSampler(seed=42),
            load_if_exists=True  # Load existing trials
        )

        study_gp.optimize(objective, n_trials=n_total - n_warmup, catch=(ValueError,))
        final_study = study_gp
    else:
        print(f"\nNot enough successful trials, continuing with TPESampler")
        study.optimize(objective, n_trials=n_total - n_warmup, catch=(ValueError,))
        final_study = study

    print(f"\nFinal results:")
    print(f"Total trials: {len(final_study.trials)}")
    print(f"Completed: {len([t for t in final_study.trials if t.state == TrialState.COMPLETE])}")
    print(f"Failed: {len([t for t in final_study.trials if t.state == TrialState.FAIL])}")
    print(f"Best value: {final_study.best_value}")
    print()


# ============================================================================
# WORKAROUND 4: Robust Objective Function
# ============================================================================

def workaround_4_robust_objective():
    """
    Implement robust objective function that validates parameter suggestions.
    """
    print("WORKAROUND 4: Robust objective function with validation")
    print("=" * 70)

    study = optuna.create_study(
        study_name="workaround_4_robust",
        storage="sqlite:///workarounds.db",
        direction="minimize",
        sampler=GPSampler(seed=42),
        load_if_exists=False
    )

    def robust_objective(trial: Trial) -> float:
        """Objective function with parameter validation."""

        # VALIDATION: Check if parameters were suggested
        if not hasattr(trial, 'distributions') or len(trial.distributions) == 0:
            raise RuntimeError(
                f"Trial {trial.number}: Sampler failed to suggest parameters. "
                "This may indicate a GPSampler bug. Consider switching to TPESampler."
            )

        # Suggest parameters with error handling
        try:
            x = trial.suggest_float('x', -10, 10)
            y = trial.suggest_int('y', 0, 20)
        except Exception as e:
            raise RuntimeError(
                f"Trial {trial.number}: Failed to suggest parameters: {e}. "
                "GPSampler may have encountered an error."
            )

        # VALIDATION: Ensure parameters were actually set
        if 'x' not in trial.params or 'y' not in trial.params:
            raise RuntimeError(
                f"Trial {trial.number}: Parameters were not properly set. "
                "Expected ['x', 'y'], got {list(trial.params.keys())}"
            )

        # Simulate some failures
        if trial.number in [2, 5]:
            raise ValueError("Simulated failure")

        # Compute objective
        return (x - 2) ** 2 + (y - 10) ** 2

    # Run optimization with error handling
    try:
        study.optimize(
            robust_objective,
            n_trials=25,
            catch=(ValueError,),  # Catch expected failures
            # RuntimeError will stop optimization
        )
    except RuntimeError as e:
        print(f"\nOptimization stopped due to error: {e}")
        print("This is expected when GPSampler fails.")

    print(f"\nCompleted trials: {len([t for t in study.trials if t.state == TrialState.COMPLETE])}")
    print(f"Failed trials: {len([t for t in study.trials if t.state == TrialState.FAIL])}")
    if study.best_trial:
        print(f"Best value: {study.best_value}")
    print()


# ============================================================================
# Main
# ============================================================================

def main():
    print("\n")
    print("=" * 70)
    print("GPSampler Bug Workarounds Demonstration")
    print("=" * 70)
    print()

    # Clean up previous runs
    try:
        import os
        if os.path.exists("workarounds.db"):
            os.remove("workarounds.db")
    except:
        pass

    # Run workarounds
    try:
        workaround_1_use_tpe()
    except Exception as e:
        print(f"Workaround 1 error: {e}\n")

    try:
        workaround_2_monitored_gp()
    except Exception as e:
        print(f"Workaround 2 error: {e}\n")

    try:
        workaround_3_hybrid()
    except Exception as e:
        print(f"Workaround 3 error: {e}\n")

    try:
        workaround_4_robust_objective()
    except Exception as e:
        print(f"Workaround 4 error: {e}\n")

    print("=" * 70)
    print("Summary:")
    print("- Workaround 1 (TPESampler): RECOMMENDED for production")
    print("- Workaround 2 (Monitoring): Good for debugging GPSampler issues")
    print("- Workaround 3 (Hybrid): Best of both worlds with safety")
    print("- Workaround 4 (Validation): Catches bugs early")
    print("=" * 70)


if __name__ == "__main__":
    main()
