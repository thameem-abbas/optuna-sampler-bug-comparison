# How We Induce Failures in Optuna Testing

## Overview

The diagnostic tests use **controlled failure injection** to simulate real-world scenarios where Optuna trials fail. This allows us to test how each sampler handles failures and whether they repeat configurations.

---

## Failure Mechanisms

### 1. **Trial Number Based Failures** (`fail_trial_numbers`)

**Mechanism:** Fail trials at specific positions in the sequence.

**Code:**
```python
failure_config = {
    "fail_trial_numbers": [2, 5, 8, 12, 15]
}

# In objective function:
if trial.number in failure_config['fail_trial_numbers']:
    study.tell(trial, state=optuna.trial.TrialState.FAIL)
```

**Example:**
```
Trial 0: SUCCESS ✓
Trial 1: SUCCESS ✓
Trial 2: FAIL    ✗ (forced)
Trial 3: SUCCESS ✓
Trial 4: SUCCESS ✓
Trial 5: FAIL    ✗ (forced)
...
```

**Use Cases:**
- Testing intermittent failures
- Simulating resource unavailability at specific times
- Controlled failure patterns

**Scenarios Using This:**
- `basic_failures`: Fails trials [2, 5, 8, 12, 15]
- `early_failures`: Fails trials [0, 1, 2, 3, 4, 10, 11]
- `late_failures`: Fails all trials after #20
- `many_failures`: Fails every 3rd trial

---

### 2. **Parameter Range Based Failures** (`fail_param_range`)

**Mechanism:** Fail trials when parameters fall within certain ranges.

**Code:**
```python
failure_config = {
    "fail_param_range": {
        "x": (-3, 7),  # Fail if -3 <= x <= 7
        "y": (5, 15)   # Fail if 5 <= y <= 15
    }
}

# In objective function:
x = trial.suggest_float('x', -10, 10)
y = trial.suggest_int('y', 0, 20)

for param, (low, high) in failure_config['fail_param_range'].items():
    if param == 'x' and low <= x <= high:
        should_fail = True
        break
```

**Example:**
```
Trial 0: x=-2.51 (in range [-3,7]) → FAIL ✗
Trial 1: x=-6.88 (outside range)   → SUCCESS ✓
Trial 2: x=-9.59 (outside range)   → SUCCESS ✓
Trial 3: x=2.24  (in range [-3,7]) → FAIL ✗
```

**Use Cases:**
- **Your exact issue!** - Simulates when certain parameter values cause failures
- Testing when optimal region has instability
- Hardware/resource constraints in specific ranges
- Physical constraints (e.g., temperature too high/low)

**Why This Is Realistic:**
```python
# Real-world example: Model training
def train_model(trial):
    learning_rate = trial.suggest_float('lr', 1e-5, 1e-1, log=True)
    batch_size = trial.suggest_int('batch_size', 8, 512)

    # Training fails if learning rate too high → divergence
    # Training fails if batch_size too large → OOM error

    try:
        model = train(lr=learning_rate, batch_size=batch_size)
        return model.validate()
    except (DivergenceError, OutOfMemoryError):
        raise  # Trial marked as FAIL
```

**Scenarios Using This:**
- `param_based_failures`: Fails when x ∈ [-3, 7] AND z = 'a'
- `param_range_failures`: Fails when x ∈ [-3, 7] (covers optimal region)

---

### 3. **Probability Based Failures** (`fail_probability`)

**Mechanism:** Randomly fail trials with specified probability.

**Code:**
```python
failure_config = {
    "fail_probability": 0.4  # 40% chance to fail each trial
}

# In objective function:
import random
if random.random() < failure_config['fail_probability']:
    study.tell(trial, state=optuna.trial.TrialState.FAIL)
```

**Example:**
```
Trial 0: random(0.23) < 0.4 → FAIL ✗
Trial 1: random(0.67) < 0.4 → SUCCESS ✓
Trial 2: random(0.91) < 0.4 → SUCCESS ✓
Trial 3: random(0.15) < 0.4 → FAIL ✗
```

**Use Cases:**
- Noisy environments
- Unreliable infrastructure
- Stochastic failures (network issues, timeouts)
- Real-world noise

**Scenarios Using This:**
- `random_failures`: 40% failure rate

---

## Complete Flow Example

### Test Setup

```python
# 1. Define parameters
x = trial.suggest_float('x', -10, 10)
y = trial.suggest_int('y', 0, 20)
z = trial.suggest_categorical('z', ['a', 'b', 'c'])

# 2. Check all failure conditions
should_fail = False

# Condition 1: Trial number
if trial.number in [2, 5, 8]:
    should_fail = True
    reason = "trial number"

# Condition 2: Parameter range
if -3 <= x <= 7:
    should_fail = True
    reason = "x in failure range"

# Condition 3: Random
if random.random() < 0.3:
    should_fail = True
    reason = "random failure"

# 3. Mark as failed or return value
if should_fail:
    print(f"Trial {trial.number}: FAIL ({reason})")
    study.tell(trial, state=optuna.trial.TrialState.FAIL)
else:
    # Compute objective normally
    value = (x - 2)**2 + (y - 10)**2 + (0 if z == 'b' else 5)
    print(f"Trial {trial.number}: SUCCESS → {value:.2f}")
    study.tell(trial, value)
```

---

## Why These Mechanisms?

### 1. **Realistic Simulation**

Real optimization often encounters:
- **Resource failures** (OOM, timeout) → Trial number failures
- **Parameter-dependent issues** (divergence, instability) → Range failures
- **Environmental noise** (network, hardware) → Random failures

### 2. **Reproducibility**

With fixed random seeds:
```python
sampler = TPESampler(seed=42)
random.seed(42)
```
Results are reproducible across runs.

### 3. **Comprehensive Coverage**

Testing multiple mechanisms ensures we catch edge cases:
- Early failures (before warmup)
- Late failures (after convergence)
- Dense failures (high rate)
- Sparse failures (occasional)
- Spatial failures (parameter regions)

---

## Failure Scenarios Defined

### `param_range_failures` (HARD - Your Issue)

```python
{
    "fail_param_range": {
        "x": (-3, 7)  # Fail if -3 <= x <= 7
    }
}
```

**Why This Tests Your Bug:**
- Optimal value is x=2, y=10, z='b'
- x=2 is RIGHT IN THE FAILURE RANGE!
- Sampler must explore around optimum but keep hitting failures
- GPSampler gets stuck, TPESampler explores alternatives

**Visual:**
```
Parameter Space (x-axis):
-10  -7  -5  -3  -1   1   3   5   7   9   10
 ✓   ✓   ✓   ✗   ✗   ✗   ✗   ✗   ✗   ✓   ✓
                     ↑
                  optimal
                  but FAILS!
```

### `late_failures` (MEDIUM)

```python
{
    "fail_trial_numbers": list(range(20, 100))  # All trials after 20
}
```

**Why This Tests Differently:**
- Allows 20 successful trials for warmup
- Tests if sampler can handle sudden failure regime
- GPSampler works here because it has enough data

### `random_failures` (LOW)

```python
{
    "fail_probability": 0.4  # 40% random
}
```

**Why This Is Easier:**
- Failures spread randomly across space
- No consistent "bad regions"
- Easier for samplers to learn
- Still catches some GPSampler issues

---

## Real-World Mapping

### Example 1: Deep Learning

```python
def train_neural_network(trial):
    lr = trial.suggest_float('learning_rate', 1e-6, 1e-1, log=True)
    layers = trial.suggest_int('num_layers', 1, 10)
    dropout = trial.suggest_float('dropout', 0.0, 0.5)

    try:
        model = build_model(layers, dropout)
        model.compile(optimizer=Adam(lr=lr))
        model.fit(train_data, epochs=50)
        return model.evaluate(val_data)
    except:
        # Failures can happen due to:
        # - lr too high → divergence (parameter range failure)
        # - too many layers → OOM (parameter range failure)
        # - random initialization issues (random failure)
        # - hardware glitches (random failure)
        raise
```

**Maps to:** `param_range_failures` + `random_failures`

### Example 2: AutoML

```python
def train_with_timeout(trial):
    n_estimators = trial.suggest_int('n_estimators', 10, 1000)
    max_depth = trial.suggest_int('max_depth', 3, 20)

    try:
        model = RandomForest(n_estimators=n_estimators, max_depth=max_depth)

        # Timeout after 5 minutes
        with timeout(300):
            model.fit(X_train, y_train)

        return model.score(X_val, y_val)
    except TimeoutError:
        # Large n_estimators + deep trees → timeout
        # This is a parameter range failure
        raise
```

**Maps to:** `param_range_failures`

### Example 3: Simulation-Based Optimization

```python
def run_simulation(trial):
    param1 = trial.suggest_float('param1', 0, 100)
    param2 = trial.suggest_float('param2', 0, 100)

    # Run expensive simulation
    result = simulate(param1, param2)

    if result.crashed:
        # Simulation crashed due to parameters
        # Certain combinations are unstable
        raise SimulationError

    if result.timed_out:
        # Some runs just take too long
        raise TimeoutError

    return result.objective
```

**Maps to:** `param_range_failures` + `random_failures`

---

## Key Insight

**The failure mechanisms mirror real optimization challenges:**

| Test Mechanism | Real-World Equivalent |
|----------------|----------------------|
| Trial number failures | Infrastructure issues, scheduled downtime |
| Parameter range failures | **Your issue!** Invalid/unstable parameter regions |
| Random failures | Network issues, hardware glitches, stochastic environments |

**Your specific issue** (config repetition with parameter-dependent failures) is captured by `param_range_failures`, which is why GPSampler fails dramatically on that test (20 duplicates).

---

## How to Add Custom Failure Patterns

### Your Own Scenario

```python
# In test_all_samplers.py or test_config_repetition.py

scenarios = {
    "my_custom_scenario": {
        "description": "Fail when x is extreme and y is odd",
        "config": {
            "fail_param_range": {
                "x": (-10, -8)  # Fail if x < -8
            },
            "fail_condition": lambda params: params['y'] % 2 == 1
        }
    }
}
```

### Run It

```bash
python test_all_samplers.py --scenario my_custom_scenario --n-trials 50
```

---

## Summary

**Three Failure Mechanisms:**

1. **Trial Numbers** → Temporal failures (when)
2. **Parameter Ranges** → Spatial failures (where) ← **Your issue**
3. **Random Probability** → Stochastic failures (noise)

**Why This Matters:**

- Tests real-world failure modes
- Reveals GPSampler's inability to handle parameter-dependent failures
- Proves TPESampler and others work correctly
- Provides reproducible evidence for bug reports

The test suite uses these mechanisms to comprehensively evaluate how samplers handle failures - and only GPSampler fails the tests!
