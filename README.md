# Optuna GPSampler Configuration Repetition Diagnostic Tool

## **YOUR ISSUE: Config Repetition → See CONFIG_REPETITION_FINDINGS.md**

This diagnostic toolset investigates GPSampler bugs where **the same configurations are suggested repeatedly** even when trials fail and `retry_failed_trial=0`.

## Two Separate Issues Discovered

### Issue #1: **Config Repetition** (YOUR ISSUE) ← **START HERE**
**File:** `CONFIG_REPETITION_FINDINGS.md`

**Problem:** GPSampler suggests the **exact same parameter values** 30+ times after they fail.

**Evidence:**
```
Trial 21: x=1.4635, y=11, z=a (FAIL)
Trial 22: x=1.4635, y=11, z=a (FAIL)  ← REPEAT
Trial 23: x=1.4635, y=11, z=a (FAIL)  ← REPEAT
... 36 more identical configs ...
```

**Test:** `test_config_repetition.py`
**Solution:** Switch to TPESampler (works perfectly)

### Issue #2: Empty Config Bug (Different Issue)
**Folder:** `empty-config-bug/`

**Problem:** GPSampler returns empty parameter dictionaries after ~10 trials.

This is NOT the issue you're experiencing, but we discovered it during testing.

## What This Tool Does

This diagnostic suite provides:

1. **Reproducible test scenarios** to simulate configuration repetition
2. **Database inspection tools** to examine Optuna's internal state
3. **Visualization capabilities** to identify patterns
4. **Comprehensive analysis** to help pinpoint the root cause

## Setup

### Prerequisites

- Python 3.7+
- pip

### Installation

```bash
# Install required dependencies
pip install -r requirements.txt
```

## Quick Start

### Option 1: Run a Single Scenario

```bash
# Run with basic failures (recommended starting point)
python diagnostic_study.py --scenario basic_failures --n-trials 30 --clean

# Analyze the results
python analyze_database.py
```

### Option 2: Run All Scenarios

```bash
# Run all predefined test scenarios
python run_all_scenarios.py --n-trials 30 --save-results

# This will automatically run all scenarios and provide a comparison summary
```

### Option 3: Visualize Results

```bash
# Create visualization plots
python visualize_trials.py --output my_analysis.png
```

## Available Scripts

### 1. `diagnostic_study.py` - Main Diagnostic Script

Run individual optimization scenarios with controlled failure patterns.

**Usage:**
```bash
python diagnostic_study.py [OPTIONS]
```

**Options:**
- `--scenario`: Choose test scenario (default: `basic_failures`)
  - `basic_failures`: Fail specific trial numbers
  - `early_failures`: Fail first few trials heavily
  - `random_failures`: Random 30% failure rate
  - `param_based_failures`: Fail when parameters in specific ranges
- `--n-trials`: Number of trials to run (default: 30)
- `--clean`: Clean start (delete existing study)
- `--db`: Database storage string (default: `sqlite:///optuna_diagnostic.db`)
- `--study-name`: Study name (default: `diagnostic_study`)

**Examples:**
```bash
# Basic scenario with 50 trials
python diagnostic_study.py --scenario basic_failures --n-trials 50 --clean

# Parameter-based failures
python diagnostic_study.py --scenario param_based_failures --n-trials 40 --clean

# Random failures
python diagnostic_study.py --scenario random_failures --n-trials 30 --clean
```

**What to look for:**
- The script will print trial outcomes in real-time
- At the end, it shows duplicate configuration analysis
- Look for "DUPLICATE CONFIGURATIONS FOUND" section

### 2. `analyze_database.py` - Database Inspector

Deep dive into Optuna's SQLite database to understand trial history and configuration tracking.

**Usage:**
```bash
python analyze_database.py [OPTIONS]
```

**Options:**
- `--db`: Database file path (default: `optuna_diagnostic.db`)
- `--study-id`: Study ID to analyze (default: 1)
- `--export`: Export analysis to CSV files
- `--output-dir`: Output directory for exports (default: `analysis_output`)

**Examples:**
```bash
# Basic analysis
python analyze_database.py

# Export to CSV
python analyze_database.py --export --output-dir my_analysis

# Analyze specific study
python analyze_database.py --study-id 2
```

**Output includes:**
- Study information
- Trial state distribution
- Detailed trial parameters
- Duplicate configuration detection with original/duplicate trial mapping

### 3. `run_all_scenarios.py` - Batch Scenario Runner

Automatically run all predefined scenarios and compare results.

**Usage:**
```bash
python run_all_scenarios.py [OPTIONS]
```

**Options:**
- `--n-trials`: Number of trials per scenario (default: 30)
- `--scenarios`: Specific scenarios to run (default: all)
- `--save-results`: Save results to JSON file

**Examples:**
```bash
# Run all scenarios
python run_all_scenarios.py --n-trials 30 --save-results

# Run specific scenarios only
python run_all_scenarios.py --scenarios basic_failures random_failures
```

**Output:**
- Real-time progress for each scenario
- Comparison table showing duplicates found per scenario
- Summary highlighting problematic scenarios

### 4. `visualize_trials.py` - Visualization Tool

Create visual plots to identify patterns in trial execution and parameter selection.

**Usage:**
```bash
python visualize_trials.py [OPTIONS]
```

**Options:**
- `--db`: Database file path (default: `optuna_diagnostic.db`)
- `--study-id`: Study ID to visualize (default: 1)
- `--output`: Output file path (default: `trial_analysis.png`)

**Examples:**
```bash
# Create visualization
python visualize_trials.py --output my_analysis.png

# Visualize specific study
python visualize_trials.py --study-id 2 --output study2_analysis.png
```

**Generated plots:**
1. **Trial States Timeline**: Visual timeline showing COMPLETE/FAIL status
2. **Objective Values**: Progression of objective values for completed trials
3. **Parameter Distributions**: How parameters are sampled over time
4. **Duplicate Analysis**: Visual connections between duplicate configurations

## Test Scenarios Explained

### 1. Basic Failures
- **Purpose**: Test if Optuna repeats configs after specific trials fail
- **Behavior**: Fails trials at numbers [2, 5, 8, 12, 15]
- **Use case**: Simulates intermittent failures

### 2. Early Failures
- **Purpose**: Test behavior when initial trials fail heavily
- **Behavior**: Fails trials [0, 1, 2, 3, 4, 10, 11]
- **Use case**: Simulates early-stage optimization problems

### 3. Random Failures
- **Purpose**: Test with unpredictable failure pattern
- **Behavior**: 30% random failure probability
- **Use case**: Simulates realistic noisy optimization

### 4. Parameter-Based Failures
- **Purpose**: Test if certain parameter ranges cause repetition
- **Behavior**: Fails when x ∈ [-5, 5] AND z = 'a'
- **Use case**: Simulates parameter-dependent failures

## Understanding the Results

### What Constitutes a "Duplicate"?

A duplicate configuration occurs when:
1. Two or more trials have **identical** hyperparameter values
2. The trials are **different** (different trial numbers)

### Expected Behavior

With `retry_failed_trial=0`, Optuna should:
- **NOT** retry a configuration that has already been evaluated
- Sample new configurations even after failures
- Only suggest the same config if it genuinely appears optimal based on the surrogate model

### Problematic Behavior

If you see duplicates, this indicates:
- Optuna is re-suggesting previously evaluated configurations
- The retry mechanism might not be working as expected
- There may be an issue with how Optuna tracks evaluated configurations

## Interpreting Output

### Terminal Output

```
Trial 5: SUCCESS - x=3.45, y=12, z=b -> 15.23
Trial 6: FAILING due to param match - x=2.10, y=8, z=a
  -> Marked as FAILED

TRIAL ANALYSIS
======================================================================
Total trials: 30
Unique configs: 28
Duplicate configs: 2

DUPLICATE CONFIGURATIONS FOUND:
======================================================================

Duplicate #1:
  Parameters: {'x': 2.1, 'y': 8, 'z': 'a'}
  Original trial: 6 (State: FAIL)
  Duplicate trial: 14 (State: FAIL)
```

**Key metrics:**
- **Total trials**: Total number of trials executed
- **Unique configs**: Number of distinct parameter combinations
- **Duplicate configs**: Number of repeated configurations (should be 0 ideally)

### Database Analysis Output

The database analyzer provides deeper insights:

```
DUPLICATE CONFIGURATION ANALYSIS:
--------------------------------------------------------------------------------
Found 2 duplicate configurations:

Duplicate #1:
  Trial 14 (state: FAIL)
  Duplicates trial 6 (state: FAIL)
  Parameters: {'x': 2.1, 'y': 8, 'z': 'a'}
```

This shows:
- Which trial numbers have duplicates
- The state of both original and duplicate trials
- The exact parameter values that were repeated

## Troubleshooting Common Issues

### Issue: "Database not found"

**Solution**: Run `diagnostic_study.py` first to create the database:
```bash
python diagnostic_study.py --clean
```

### Issue: No duplicates found in any scenario

**Possible reasons:**
1. Your Optuna installation is working correctly
2. The issue might be specific to your study setup
3. Try modifying the failure patterns to match your actual scenario

**Action**: Customize the diagnostic script to match your actual use case:
- Adjust parameter search spaces
- Modify failure conditions
- Increase number of trials

### Issue: Import errors

**Solution**: Ensure all dependencies are installed:
```bash
pip install -r requirements.txt
```

### Issue: Plots not displaying

**Solution**: If running on a headless server, plots are saved to files automatically. Check for `.png` files in the current directory.

## Customizing for Your Use Case

### Modify Search Space

Edit `diagnostic_study.py` in the `objective_function` method:

```python
def objective_function(self, trial: optuna.Trial, ...):
    # Customize these parameters to match your problem
    x = trial.suggest_float('learning_rate', 1e-5, 1e-1, log=True)
    y = trial.suggest_int('n_layers', 1, 10)
    z = trial.suggest_categorical('optimizer', ['adam', 'sgd', 'rmsprop'])

    # Your objective computation here
    ...
```

### Add Custom Failure Conditions

Add your own scenario in `diagnostic_study.py`:

```python
scenarios = {
    "my_custom_scenario": {
        "description": "My custom failure pattern",
        "config": {
            "fail_trial_numbers": [1, 3, 5, 7],
            # or
            "fail_on_params": {
                "learning_rate": [1e-4, 1e-3],
                "optimizer": ["sgd"]
            }
        }
    }
}
```

Then run:
```bash
python diagnostic_study.py --scenario my_custom_scenario --clean
```

## Advanced Usage

### Multiple Studies Comparison

```bash
# Run multiple studies with different configurations
for scenario in basic_failures early_failures random_failures; do
    python diagnostic_study.py \
        --scenario $scenario \
        --study-name "study_$scenario" \
        --n-trials 50 \
        --clean
done

# Analyze each study
python analyze_database.py --export
```

### Continuous Monitoring

```bash
# Run optimization in one terminal
python diagnostic_study.py --scenario random_failures --n-trials 1000

# Monitor in another terminal
watch -n 5 'python analyze_database.py | grep -A 10 "DUPLICATE"'
```

### Exporting for External Analysis

```bash
# Export database analysis to CSV
python analyze_database.py --export --output-dir results/

# The output includes:
# - results/trials_summary.csv
# - results/trial_params.csv
# - results/duplicates.csv
```

## Files Generated

After running the diagnostics, you'll find:

- `optuna_diagnostic.db` - SQLite database with trial history
- `trial_analysis.png` - Comprehensive visualization
- `trial_analysis_duplicates.png` - Duplicate configuration plot
- `scenario_results.json` - Batch scenario results (if using `--save-results`)
- `analysis_output/` - Exported CSV files (if using `--export`)

## Contributing

If you find patterns or behaviors that should be added to the diagnostic suite, please:

1. Document the scenario
2. Add it to the scenarios dictionary in `diagnostic_study.py`
3. Test with multiple trial counts

## Next Steps

1. **Start simple**: Run `python diagnostic_study.py --scenario basic_failures --clean`
2. **Analyze**: Run `python analyze_database.py`
3. **Visualize**: Run `python visualize_trials.py`
4. **Compare**: Run `python run_all_scenarios.py --save-results`
5. **Customize**: Modify the scripts to match your specific problem

## Getting Help

If you encounter configuration repetition in your actual Optuna studies:

1. Run these diagnostics to confirm the issue
2. Document the scenario parameters and failure patterns
3. Check Optuna's GitHub issues for similar reports
4. Consider reporting with reproducible examples from this tool

## References

- [Optuna Documentation](https://optuna.readthedocs.io/)
- [Optuna GitHub](https://github.com/optuna/optuna)
- [Optuna Issue Tracker](https://github.com/optuna/optuna/issues)
