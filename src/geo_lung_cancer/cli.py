"""Command line entry point."""

import argparse
import logging

from .config import Config
from .pipeline import run_analysis

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="GSE10072 lung adenocarcinoma classification baseline"
    )
    parser.add_argument(
        "--config", type=str, default="config/default.yaml",
        help="Path to YAML config (default: config/default.yaml)",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Override output directory",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Quick mode: single CV repeat, 100 bootstrap samples",
    )
    parser.add_argument(
        "--gse-id", type=str, default=None,
        help="Override GEO accession (default: GSE10072)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    config = Config.from_yaml(args.config)
    if args.output_dir:
        config.output_dir = args.output_dir
    if args.gse_id:
        config.gse_id = args.gse_id
    if args.quick:
        config.n_repeats = 1
        config.n_bootstrap = 100

    result = run_analysis(config)

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(result["metrics"].to_string(index=False))
    print(f"\nBest model: {result['best_model']}")
    print(f"Full outputs: {config.output_dir}")
