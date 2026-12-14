"""Run small benchmark to understand false alarm sources."""
import sys
sys.path.insert(0, 'src')
from bioastra.evaluate.benchmark import run_benchmark

if __name__ == "__main__":
    run_benchmark(n_astronauts=5, n_sols=30, events='random', seed=42)
