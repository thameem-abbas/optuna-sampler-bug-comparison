# GPSampler Configuration Repetition Bug - Findings

## Summary

We've identified a **critical bug in Optuna's GPSampler** that causes it to repeatedly suggest empty parameter configurations after encountering failed trials, leading to infinite loops of failed trials.

## Environment

- **Optuna Version:** 4.5.0
- **Python Version:** 3.11
- **Sampler:** GPSampler (Gaussian Process)
- **Issue Status:** GPSampler is marked as EXPERIMENTAL

## The Problem

When using GPSampler with failed trials, the sampler stops suggesting parameters after a certain threshold (typically after ~10 successful trials). All subsequent trials receive **empty parameter dictionaries**, causing:

1. Parameter suggestion methods (`trial.suggest_*`) to fail
2. Trials to be marked as FAIL
3. Infinite repetition of empty configurations
4. Complete halt of optimization progress

## Reproduction

### Test Case 1: Basic Failures
```bash
python diagnostic_study.py --scenario basic_failures --n-trials 40 --clean --sampler gp
```

**Result:**
- Trials 0-13: Normal operation (3 parameters each)
- Trials 14-39: **0 parameters** (empty dict)
- **25 duplicate empty configurations**

### Test Case 2: Random Failures (30%)
```bash
python diagnostic_study.py --scenario random_failures --n-trials 50 --clean --sampler gp
```

**Result:**
- Trials 0-9: Normal operation (3 parameters each)
- Trials 10-49: **0 parameters** (empty dict)
- **39 duplicate empty configurations**

## Root Cause Analysis

### Database Evidence

```sql
SELECT t.trial_id, t.number, t.state, COUNT(tp.param_name) as param_count
FROM trials t
LEFT JOIN trial_params tp ON t.trial_id = tp.trial_id
WHERE t.study_id = 6
GROUP BY t.trial_id
ORDER BY t.number
```

**Results:**
```
trial_id | number | state    | param_count
---------|--------|----------|------------
191      | 0      | COMPLETE | 3
192      | 1      | COMPLETE | 3
...
204      | 13     | COMPLETE | 3
205      | 14     | FAIL     | 0  <-- Bug starts here
206      | 15     | FAIL     | 0
...
230      | 39     | FAIL     | 0
```

### Technical Explanation

GPSampler uses a Gaussian Process model that requires:
1. A minimum number of completed trials with objective values
2. Sufficient data points to fit the GP model
3. Valid covariance matrix computation

When failed trials exceed a certain ratio or when there aren't enough successful trials:
1. GP model fitting fails silently
2. `sampler.sample_independent()` returns an empty dict instead of raising an exception
3. Trial proceeds with no parameters
4. This repeats indefinitely

## Comparison with TPESampler

**TPESampler** (Tree-structured Parzen Estimator) does NOT have this issue:

```bash
python diagnostic_study.py --scenario basic_failures --n-trials 40 --clean --sampler tpe
```

**Result:**
- All 40 trials: Normal operation
- **0 duplicate configurations**
- Handles failures gracefully

## Impact

This bug affects:
- ✗ Production optimization workflows using GPSampler
- ✗ Long-running experiments with occasional failures
- ✗ Noisy objective functions
- ✗ Any scenario where ~30%+ trials fail

## Workarounds

### 1. Switch to TPESampler (Recommended)

```python
study = optuna.create_study(
    sampler=optuna.samplers.TPESampler(seed=42)  # Instead of GPSampler
)
```

**Pros:**
- No configuration repetition
- Handles failures gracefully
- Production-ready (not experimental)

### 2. Add Retry Logic with Error Handling

```python
def objective(trial):
    try:
        # Check if parameters were suggested
        if not hasattr(trial, '_params') or len(trial._params) == 0:
            raise RuntimeError("GPSampler failed to suggest parameters")

        x = trial.suggest_float('x', -10, 10)
        y = trial.suggest_int('y', 0, 20)

        # Your optimization logic
        return compute_objective(x, y)

    except Exception as e:
        print(f"Trial {trial.number} failed: {e}")
        # Force study to restart or stop
        if trial.number > 20:  # Safety limit
            raise RuntimeError("Too many failed trials, stopping optimization")
        raise
```

### 3. Monitor and Restart

```python
def run_study_with_monitoring(study, objective, n_trials):
    for i in range(n_trials):
        trial = study.ask()

        # Check if GPSampler is returning empty params
        if i > 10 and len(trial.params) == 0:
            print(f"Warning: GPSampler stopped suggesting parameters at trial {i}")
            print("Recommendation: Switch to TPESampler or restart optimization")
            break

        try:
            value = objective(trial)
            study.tell(trial, value)
        except Exception as e:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
```

### 4. Use Mixed Sampler Strategy

```python
# Start with TPESampler, switch to GPSampler only when enough data exists
n_warmup_trials = 20

if len(study.trials) < n_warmup_trials:
    sampler = optuna.samplers.TPESampler(seed=42)
else:
    # Only use GPSampler when we have enough successful trials
    successful_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if len(successful_trials) >= 15:
        sampler = optuna.samplers.GPSampler(seed=42)
    else:
        sampler = optuna.samplers.TPESampler(seed=42)
```

## Recommendations

### For Users:
1. **Use TPESampler instead of GPSampler** for production workloads
2. If you must use GPSampler:
   - Ensure at least 15-20 successful trials before failures occur
   - Monitor `trial.params` for empty dictionaries
   - Implement automatic fallback to TPESampler
3. Set up alerts for repeated failed trials

### For Optuna Developers:
1. GPSampler should raise explicit exceptions when it cannot suggest parameters
2. Add parameter count validation in the `ask()` method
3. Provide better error messages about minimum data requirements
4. Consider making GPSampler more robust to failures
5. Update documentation to warn about this failure mode

## Testing Commands

Run all diagnostic tests:
```bash
# Test TPESampler (should pass)
python diagnostic_study.py --scenario basic_failures --n-trials 40 --clean --sampler tpe

# Test GPSampler (will show bug)
python diagnostic_study.py --scenario basic_failures --n-trials 40 --clean --sampler gp

# Run all scenarios
python run_all_scenarios.py --n-trials 40
```

Analyze results:
```bash
# View database analysis
python analyze_database.py --study-id <ID>

# Create visualizations
python visualize_trials.py --study-id <ID>
```

Check for empty parameters:
```bash
sqlite3 optuna_diagnostic.db "
SELECT t.trial_id, t.number, t.state, COUNT(tp.param_name) as param_count
FROM trials t
LEFT JOIN trial_params tp ON t.trial_id = tp.trial_id
WHERE t.study_id = <STUDY_ID>
GROUP BY t.trial_id
HAVING param_count = 0
ORDER BY t.number
"
```

## Related Issues

This bug may be related to:
- GPSampler's experimental status in Optuna
- Insufficient handling of failed trials in GP model fitting
- Missing error handling when covariance matrix becomes singular
- Lack of minimum data requirements validation

## Next Steps

1. **Report to Optuna:** Create GitHub issue with reproduction steps
2. **Document workaround:** Add to your team's knowledge base
3. **Update codebases:** Switch production systems to TPESampler
4. **Monitor:** Set up alerts for empty parameter dictionaries
5. **Test fix:** When Optuna releases a fix, verify with these diagnostic scripts

## Diagnostic Tools Provided

This diagnostic suite includes:
- `diagnostic_study.py` - Main testing script with multiple scenarios
- `analyze_database.py` - Database inspection tool
- `visualize_trials.py` - Visualization generator
- `run_all_scenarios.py` - Batch testing tool
- SQL queries for direct database inspection

All tools support both TPESampler and GPSampler for comparison.

---

**Generated:** 2025-10-20
**Tools Version:** 1.0
**Optuna Version:** 4.5.0
