"""CLI for auto-ehrmonize-flowsheet."""

from __future__ import annotations

import argparse
import os
import sys


def cmd_lookup(args: argparse.Namespace) -> None:
    from auto_ehrmonize_flowsheet import AutoEHRmonizeFlowsheet

    harmonizer = AutoEHRmonizeFlowsheet(
        data=args.data,
        label_col=args.label_col,
        value_col=args.value_col,
        sample_k=args.sample_k,
        source=args.source,
        label_sim_min=args.threshold,
        base_top_k=args.base_top_k,
        final_top_k=args.top_k,
    )

    results = harmonizer.harmonize(args.label)

    if results.empty:
        print("No matches found.")
        sys.exit(1)

    print(results.to_string(index=False))


def cmd_labels(args: argparse.Namespace) -> None:
    from auto_ehrmonize_flowsheet.data_handler import DataHandler

    handler = DataHandler(label_col=args.label_col, value_cols=[args.value_col])
    handler.read(args.data)
    labels = sorted(handler.df[args.label_col].unique())
    print(f"Found {len(labels)} unique labels:\n")
    for label in labels:
        print(f"  {label}")


def cmd_setup(args: argparse.Namespace) -> None:
    from auto_ehrmonize_flowsheet.setup_db import setup

    # Try to load .env if python-dotenv is available, but don't require it.
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    token = args.token or os.getenv("HUGGING_FACE_KEY")
    repo_id = args.repo_id or os.getenv("HF_REPO_ID")

    if not token:
        print("Error: provide --token or set HUGGING_FACE_KEY environment variable")
        sys.exit(1)
    if not repo_id:
        print("Error: provide --repo-id or set HF_REPO_ID environment variable")
        sys.exit(1)

    setup(token=token, repo_id=repo_id, force=args.force)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="ehrmonize",
        description="auto-ehrmonize-flowsheet — clinical data harmonization CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_lookup = sub.add_parser("lookup", help="Look up a single clinical label")
    p_lookup.add_argument("label", help="Clinical label to look up (e.g. 'Heart Rate')")
    p_lookup.add_argument("--data", required=True, help="Path to input CSV/parquet")
    p_lookup.add_argument(
        "--source", default=None, help="EHR source to exclude self-matches"
    )
    p_lookup.add_argument("--label-col", default="label")
    p_lookup.add_argument("--value-col", default="value")
    p_lookup.add_argument("--sample-k", type=int, default=500)
    p_lookup.add_argument("--threshold", type=float, default=0.5)
    p_lookup.add_argument("--base-top-k", type=int, default=20)
    p_lookup.add_argument("--top-k", type=int, default=10)
    p_lookup.set_defaults(func=cmd_lookup)

    p_labels = sub.add_parser("labels", help="List all unique labels in the dataset")
    p_labels.add_argument("--data", required=True)
    p_labels.add_argument("--label-col", default="label")
    p_labels.add_argument("--value-col", default="value")
    p_labels.set_defaults(func=cmd_labels)

    p_setup = sub.add_parser("setup", help="Download vector database from HuggingFace")
    p_setup.add_argument(
        "--token", default=None, help="HuggingFace token (or HUGGING_FACE_KEY env)"
    )
    p_setup.add_argument(
        "--repo-id", default=None, help="HuggingFace repo ID (or HF_REPO_ID env)"
    )
    p_setup.add_argument("--force", action="store_true")
    p_setup.set_defaults(func=cmd_setup)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
