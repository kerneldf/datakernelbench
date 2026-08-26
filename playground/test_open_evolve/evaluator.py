import time
import numpy as np
from initial_program import solve as baseline_solve

def evaluate(program_path):
    # Many integers in a small range: Python's sorted() is O(n log n) comparison sort;
    # counting sort or radix sort can be O(n) / O(n + k) and win.
    rng = np.random.default_rng(0)
    n, max_val = 10_000, 10_000
    test_data = rng.integers(0, max_val, size=n).tolist()

    # Load the program from program_path and get the solve function
    with open(program_path, "r") as file:
        program = file.read()
    namespace = {"np": np}
    exec(compile(program, program_path, "exec"), namespace)
    solve_function = namespace["solve"]

    # Measure the baseline performance
    start_time = time.perf_counter()
    result = baseline_solve(test_data)
    end_time = time.perf_counter()
    baseline_execution_time = end_time - start_time

    # Measure performance
    start_time = time.perf_counter()
    result = solve_function(test_data)
    end_time = time.perf_counter()
    execution_time = end_time - start_time
    
    # Check correctness and calculate speedup
    is_correct = (result == sorted(test_data))
    speedup = baseline_execution_time / execution_time
    combined_score = speedup if is_correct else 0
    
    return {
        "combined_score": combined_score,
        "is_correct": is_correct,
        "speedup": speedup
    }