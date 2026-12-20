"""Command-line interface: ``ambiglyphnet <command> ...``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .io import PredictionSet
from .metadata import GlyphMetadata, default_metadata
from .report import compare_predictions, evaluate_predictions


def _load(path: str, key: str, prefix: str) -> PredictionSet:
    p = Path(path)
    if p.suffix == ".npz":
        return PredictionSet.load_npz(p, probs_key=key)
    if p.suffix == ".csv":
        return PredictionSet.load_csv(p, prefix=prefix)
    raise SystemExit(f"Unsupported prediction file: {path} (use .npz or .csv)")


def _metadata(path: str | None) -> GlyphMetadata:
    return GlyphMetadata.from_csv(path) if path else default_metadata()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ambiglyphnet", description=__doc__)
    ap.add_argument("--version", action="version", version=f"ambiglyphnet {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("evaluate", help="metrics, calibration, CIs and structural report")
    e.add_argument("predictions"); e.add_argument("--output-dir", default="report")
    e.add_argument("--probs-key", default="probs"); e.add_argument("--proba-prefix", default="p_")
    e.add_argument("--metadata"); e.add_argument("--bootstrap-reps", type=int, default=5000)
    e.add_argument("--seed", type=int, default=20261107)
    e.add_argument("--scores", action="store_true", help="inputs are uncalibrated scores")

    c = sub.add_parser("compare", help="paired McNemar + paired bootstrap of two prediction files")
    c.add_argument("a"); c.add_argument("b"); c.add_argument("--output-dir", default="comparison")
    c.add_argument("--probs-key", default="probs"); c.add_argument("--proba-prefix", default="p_")
    c.add_argument("--metadata"); c.add_argument("--reps", type=int, default=10000)
    c.add_argument("--seed", type=int, default=0)

    m = sub.add_parser("metadata", help="export the default class metadata as CSV")
    m.add_argument("--output", default="metadata.csv")

    x = sub.add_parser("export-csv", help="convert .npz predictions to a CSV table (y_true, p_0 ... p_K-1)")
    x.add_argument("predictions"); x.add_argument("output"); x.add_argument("--probs-key", default="probs")

    args = ap.parse_args(argv)
    if args.cmd == "evaluate":
        res = evaluate_predictions(_load(args.predictions, args.probs_key, args.proba_prefix),
                                   args.output_dir, _metadata(args.metadata), args.bootstrap_reps,
                                   args.seed, require_probabilities=not args.scores)
        print(json.dumps(res["summary"]["metrics"], indent=2))
    elif args.cmd == "compare":
        md = _metadata(args.metadata)
        res = compare_predictions(_load(args.a, args.probs_key, args.proba_prefix),
                                  _load(args.b, args.probs_key, args.proba_prefix),
                                  args.output_dir, md, args.reps, args.seed,
                                  Path(args.a).stem, Path(args.b).stem)
        print(json.dumps(res["mcnemar"], indent=2))
    elif args.cmd == "metadata":
        default_metadata().to_csv(args.output); print(args.output)
    elif args.cmd == "export-csv":
        PredictionSet.load_npz(args.predictions, args.probs_key).save_csv(args.output); print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
