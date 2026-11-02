from pathlib import Path

from evaluation.ci_benchmark import evaluate, load_dataset


DATA = Path(__file__).resolve().parents[1] / "evaluation" / "data" / "ci_smoke.json"


def test_ci_benchmark_meets_smoke_threshold():
    dataset = load_dataset(DATA)
    result = evaluate(dataset["nodes"], dataset["cases"], k=3)
    assert result["top_k_hit_rate"] >= 0.8


def test_ci_benchmark_reports_misses():
    dataset = load_dataset(DATA)
    result = evaluate(dataset["nodes"], dataset["cases"], k=1)
    assert result["total"] == len(dataset["cases"])
    assert all("hit" in detail for detail in result["details"])


def test_ci_benchmark_exits_nonzero_below_threshold():
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, str(DATA.parents[1] / "ci_benchmark.py"), "--min-hit-rate", "1.01"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "Below threshold" in result.stderr
