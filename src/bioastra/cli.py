"""Command line: `bioastra simulate ...` and `bioastra validate ...`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bioastra.config import load_params
from bioastra.ingest import IngestError, ingest
from bioastra.simulate import expand_labels, generate, to_bundle_json


def _cmd_simulate(a: argparse.Namespace) -> int:
    params = load_params(a.params)
    if a.event_rate_multiplier is not None:
        params["events"]["rate_multiplier"] = a.event_rate_multiplier
    res = generate(params, profile=a.profile, seed=a.seed, n_astronauts=a.n_astronauts,
                   n_sols=a.n_sols, scenario=a.scenario, events="none" if a.no_events else "random")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res.telemetry.to_csv(out / "telemetry.csv", index=False)
    res.events.to_csv(out / "events.csv", index=False)
    res.baselines.to_csv(out / "baselines.csv", index=False)
    (out / "bundle.json").write_text(json.dumps(to_bundle_json(res), indent=1, default=str))
    labels = expand_labels(res.telemetry, res.events)
    labels.rename("truth_label").to_frame().assign(
        astronaut_id=res.telemetry["astronaut_id"], sol=res.telemetry["sol"]
    ).to_csv(out / "labels.csv", index=False)
    (out / "meta.json").write_text(json.dumps(res.meta, indent=2))
    print(f"wrote {out}/  ({len(res.telemetry)} rows, {res.meta['n_events']} ground-truth events, "
          f"params_hash={res.meta['params_hash']})")
    return 0


def _cmd_validate(a: argparse.Namespace) -> int:
    try:
        r = ingest(a.telemetry, a.baselines, raise_on_fatal=False)
    except IngestError as exc:
        print(exc.report.to_frame().to_string(index=False))
        print(exc.report.summary())
        return 2
    print(r.report.to_frame().to_string(index=False, max_colwidth=90))
    print(r.report.summary(), "| stats:", {k: v for k, v in r.report.stats.items()
                                           if k.startswith(("n_", "sol_"))})
    return 0 if r.report.ok else 2


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="bioastra")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("simulate", help="generate a labelled synthetic mission")
    s.add_argument("--profile", default=None)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--n-astronauts", type=int, default=None)
    s.add_argument("--n-sols", type=int, default=None)
    s.add_argument("--scenario", default=None, help="explicit event list, e.g. provided_replica")
    s.add_argument("--no-events", action="store_true")
    s.add_argument("--event-rate-multiplier", type=float, default=None)
    s.add_argument("--params", default=None, help="alternative params.yaml")
    s.add_argument("--out", default="data/synthetic/run")
    s.set_defaults(func=_cmd_simulate)

    v = sub.add_parser("validate", help="validate a telemetry file")
    v.add_argument("telemetry")
    v.add_argument("--baselines", default=None)
    v.set_defaults(func=_cmd_validate)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
