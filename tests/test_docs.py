"""The metric tables in the README and docs/RESULTS.md are the committed results, rounded."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = json.loads((ROOT / "results" / "test_summary.json").read_text())
LABEL_TO_KEY = {v["label"]: k for k, v in SUMMARY["methods"].items()}
RESULTS = SUMMARY["results"]


def _table(text: str, header: str) -> list[list[str]]:
    """Body cells of the first markdown table at or after ``header``."""
    block = text[text.index(header) :].split("\n\n")[0].splitlines()
    return [[c.strip() for c in row.strip().strip("|").split("|")] for row in block[2:]]


def _num(ds: str, key: str, region: str, metric: str) -> str:
    return f"{RESULTS[ds][key][region][metric]:.2f}"


def test_readme_headline_table():
    rows = _table((ROOT / "README.md").read_text(), "| method (test split) |")
    assert len(rows) == 4
    keys = {"OpenCV SGBM (tuned)": "sgbm"}
    for label, *cells in rows:
        k = keys.get(label, LABEL_TO_KEY.get(label))
        expected = [
            _num("middeval3", k, "noc", "bad2"),
            _num("middeval3", k, "all", "d1"),
            _num("eth3d", k, "noc", "bad2"),
            _num("eth3d", k, "all", "d1"),
            f"{_num('middeval3', k, 'all', 'epe')} / {_num('eth3d', k, 'all', 'epe')}",
        ]
        assert [c.strip("*") for c in cells] == expected, label
    # bold marks the lowest value of its column
    for j in range(1, 5):
        bold = [r for r in rows if r[j].startswith("**")]
        for r in bold:
            assert float(r[j].strip("*")) == min(float(x[j].strip("*")) for x in rows)


@pytest.mark.parametrize(
    "ds, header", [("middeval3", "Middlebury MiddEval3-Q"), ("eth3d", "ETH3D two-view")]
)
def test_results_md_tables(ds, header):
    text = (ROOT / "docs" / "RESULTS.md").read_text()
    rows = _table(text[text.index(header) :], "| method |")
    assert [r[0] for r in rows] == [m["label"] for m in SUMMARY["methods"].values()]
    columns = [
        ("noc", "bad2"),
        ("all", "bad2"),
        ("noc", "d1"),
        ("all", "d1"),
        ("noc", "bad1"),
        ("noc", "epe"),
        ("all", "epe"),
    ]
    for label, *cells in rows:
        k = LABEL_TO_KEY[label]
        expected = [_num(ds, k, region, m) for region, m in columns]
        expected.append(f"{RESULTS[ds][k]['noc']['runtime_ms_per_mpix_median']:.0f}")
        assert cells == expected, label
