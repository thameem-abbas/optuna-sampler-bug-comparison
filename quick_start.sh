#!/bin/bash
# Quick start script for Optuna configuration repetition diagnostics

set -e

echo "=========================================="
echo "Optuna Configuration Repetition Diagnostic"
echo "=========================================="
echo ""

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "Error: python3 not found. Please install Python 3.7+"
    exit 1
fi

# Check if pip is available
if ! command -v pip &> /dev/null && ! command -v pip3 &> /dev/null; then
    echo "Error: pip not found. Please install pip"
    exit 1
fi

# Install dependencies if needed
echo "Checking dependencies..."
pip install -q -r requirements.txt 2>&1 | grep -v "already satisfied" || true
echo "Dependencies OK"
echo ""

# Make scripts executable
chmod +x diagnostic_study.py analyze_database.py run_all_scenarios.py visualize_trials.py 2>/dev/null || true

# Default options
SCENARIO="basic_failures"
N_TRIALS=30
RUN_ALL=false
VISUALIZE=true

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --all)
            RUN_ALL=true
            shift
            ;;
        --scenario)
            SCENARIO="$2"
            shift 2
            ;;
        --n-trials)
            N_TRIALS="$2"
            shift 2
            ;;
        --no-viz)
            VISUALIZE=false
            shift
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --all               Run all scenarios instead of single"
            echo "  --scenario NAME     Scenario to run (default: basic_failures)"
            echo "  --n-trials N        Number of trials (default: 30)"
            echo "  --no-viz            Skip visualization"
            echo "  --help              Show this help"
            echo ""
            echo "Available scenarios:"
            echo "  - basic_failures"
            echo "  - early_failures"
            echo "  - random_failures"
            echo "  - param_based_failures"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

if [ "$RUN_ALL" = true ]; then
    echo "Running all scenarios with $N_TRIALS trials each..."
    echo "=========================================="
    python3 run_all_scenarios.py --n-trials $N_TRIALS --save-results
else
    echo "Running scenario: $SCENARIO"
    echo "Number of trials: $N_TRIALS"
    echo "=========================================="
    echo ""

    # Run diagnostic study
    echo "Step 1/3: Running optimization..."
    python3 diagnostic_study.py --scenario $SCENARIO --n-trials $N_TRIALS --clean

    echo ""
    echo "Step 2/3: Analyzing database..."
    python3 analyze_database.py

    if [ "$VISUALIZE" = true ]; then
        echo ""
        echo "Step 3/3: Creating visualizations..."
        python3 visualize_trials.py --output "${SCENARIO}_analysis.png"

        echo ""
        echo "Visualization saved to: ${SCENARIO}_analysis.png"
        echo "Duplicate analysis saved to: ${SCENARIO}_analysis_duplicates.png"
    fi
fi

echo ""
echo "=========================================="
echo "Diagnostic complete!"
echo "=========================================="
echo ""
echo "Generated files:"
echo "  - optuna_diagnostic.db (database)"
if [ "$RUN_ALL" = true ]; then
    echo "  - scenario_results.json (results)"
elif [ "$VISUALIZE" = true ]; then
    echo "  - ${SCENARIO}_analysis.png (visualization)"
    echo "  - ${SCENARIO}_analysis_duplicates.png (duplicates)"
fi
echo ""
echo "Next steps:"
echo "  - Review the analysis output above"
echo "  - Check for 'DUPLICATE CONFIGURATIONS FOUND' sections"
echo "  - Examine visualization plots"
echo "  - Run with different scenarios: $0 --scenario <name>"
echo ""
