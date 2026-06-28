"""End-to-end pipeline runner (idempotent, stage-by-stage).

Usage:
    python scripts/run_pipeline.py --stage all
    python scripts/run_pipeline.py --stage ingest    # one stage
Stages: ingest -> bars -> spot -> yahoo -> labels -> features -> validate -> model
"""
from __future__ import annotations

import typer

from nifty_gamma.config import load_settings

app = typer.Typer(add_completion=False)

ORDER = ["ingest", "bars", "spot", "yahoo", "labels", "features", "validate", "model"]


def _run(stage: str) -> None:
    s = load_settings()
    print(f"\n===== STAGE: {stage} =====")
    if stage == "ingest":
        from nifty_gamma.io.ingest import ingest_all
        ingest_all(s, n_workers=10)
    elif stage == "bars":
        from nifty_gamma.bars.build_bars import build_all_bars
        build_all_bars(s, n_workers=10)
    elif stage == "spot":
        from nifty_gamma.spot.parity import build_all_spot
        build_all_spot(s)
    elif stage == "yahoo":
        from nifty_gamma.spot.yahoo import cross_check
        cross_check(s)
    elif stage == "labels":
        from nifty_gamma.labeling.triple_barrier import build_all_labels
        build_all_labels(s)
    elif stage == "features":
        from nifty_gamma.features.build_features import build_all_features
        build_all_features(s)
    elif stage == "validate":
        import runpy
        runpy.run_path("scripts/validate_backtester.py", run_name="__main__")
    elif stage == "model":
        from nifty_gamma.models.baseline_gbm import run
        run(s)
    else:
        raise ValueError(f"unknown stage {stage}")


@app.command()
def main(stage: str = "all") -> None:
    stages = ORDER if stage == "all" else [stage]
    for st in stages:
        _run(st)


if __name__ == "__main__":
    app()
