"""Generate v2 statistical summaries, figures, and report tables."""

from pathlib import Path

from v2_analysis import analyze_campaign


if __name__ == "__main__":
    analyze_campaign(Path(__file__).resolve().parents[1] / "results")
