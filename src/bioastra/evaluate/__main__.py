"""CLI entry point for benchmark evaluation."""
from bioastra.evaluate.benchmark import run_benchmark, evaluate_against_raw

if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Run detector benchmark")
    parser.add_argument("--n-astronauts", type=int, default=100, help="Number of astronauts")
    parser.add_argument("--n-sols", type=int, default=180, help="Mission duration in sols")
    parser.add_argument("--seed", type=int, default=7, help="Random seed")
    parser.add_argument("--profile", type=str, default="mars_transit", help="Mission profile")
    parser.add_argument("--events", type=str, default="random", help="Event mode")
    parser.add_argument("--out", type=str, default="data/benchmark", help="Output directory")
    parser.add_argument("--raw", action="store_true", help="Evaluate against raw dataset")

    args = parser.parse_args()

    output_dir = Path(args.out) if args.out else None

    if args.raw:
        print("Evaluating against raw dataset...")
        summary = evaluate_against_raw("data/raw/bioAstra_crew_vitals.json", output_dir)
        print(json.dumps(summary, indent=2))
    else:
        print(f"Running benchmark: {args.n_astronauts} astronauts × {args.n_sols} sols")
        result = run_benchmark(
            n_astronauts=args.n_astronauts,
            n_sols=args.n_sols,
            seed=args.seed,
            profile=args.profile,
            events=args.events,
            output_dir=output_dir,
        )