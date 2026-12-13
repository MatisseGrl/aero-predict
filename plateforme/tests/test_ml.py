"""Contrôles autonomes de l’inférence, du simulateur et de l’import français."""
from pathlib import Path

import numpy as np
import pytest

from server import ml

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "Moteurs-Aero-Predict.csv"


# Références de calcul V3 (valeurs de prédiction uniquement).
@pytest.mark.parametrize("key, expected, xgb, shap11", [
    ("4-103", [126.12369, 126.01687, 125.6922, 9.33181], 8.413370, -35.939508),
    ("4-55", [125.64591, 126.6855, 125.58967, 125.11363], 119.071922, 14.815709),
    ("1-57", [125.36457, 125.261, 125.28914, 94.40517], 90.391426, 6.952172),
    ("1-82", [124.75564, 124.45963, 125.04544, 10.39831], 8.043093, -20.230745),
    ("2-1", [124.52834, 124.69175, 124.77836, 20.12181], 18.362867, -26.002046),
    ("3-1", [125.17634, 124.76665, 124.97209, 46.8519], 43.443630, -13.568508),
])
def test_original_outputs(key, expected, xgb, shap11):
    rows = ml.seed(key)
    report = ml.analyze(int(key[0]), rows)
    assert set(report) == {"pred", "members", "series", "xgb", "base"}
    assert len(report["pred"]) == len(report["series"]) == len(rows)
    assert len(report["members"]) == 5
    assert np.mean(report["members"]) == pytest.approx(report["pred"][-1])
    np.testing.assert_allclose(np.array(report["pred"])[[0, 9, 19, -1]], expected, atol=1e-4, rtol=0)
    groups = report["series"][str(len(rows))]
    assert report["xgb"] == pytest.approx(xgb, abs=1e-4)
    assert groups["11"] == pytest.approx(shap11, abs=1e-4)
    assert report["base"] + sum(groups.values()) == pytest.approx(xgb, abs=1e-4)


def test_causality_and_real_measurement_effect():
    rows = ml.seed("4-103")
    short = ml.analyze(4, rows[:17])
    complete = ml.analyze(4, rows)
    altered = ml.analyze(4, rows[:17] + rows[17:][::-1])
    for result in (complete, altered):
        assert result["pred"][:17] == pytest.approx(short["pred"], abs=1e-4)
        assert result["series"]["17"] == short["series"]["17"]
    assert abs(complete["pred"][-1] - altered["pred"][-1]) > 1
    assert complete["xgb"] != altered["xgb"]


@pytest.mark.parametrize("p", ml.profiles())
def test_simulation_is_incremental(p):
    ds = p["ds"]
    observed = ml.generate(ds, 35, p, "test")
    assert observed == ml.generate(ds, 34, p, "test") + ml.generate(ds, 1, p, "test", 34)
    assert observed[0][:3] == [p["altitude"] / 1000, p["mach"], p["power"]]
    assert all(len(row) == 24 for row in observed)
    assert ml.generate(ds, 0, p, "test") == []
    with pytest.raises(ValueError):
        ml.analyze(ds, [])


def test_personalized_conditions():
    custom = dict(id="custom", altitude=32100, mach=.79, power=99)
    base = ml.generate(4, 20, custom, "test")
    for change in (dict(altitude=25000), dict(mach=.55), dict(power=70)):
        modified = ml.generate(4, 20, custom | change, "test")
        assert modified[0][:3] != base[0][:3]
        assert ml.analyze(4, modified)["pred"] != ml.analyze(4, base)["pred"]
    with pytest.raises(ValueError):
        ml.validate_profile(custom, 1)
    for change in (dict(altitude=43000), dict(mach=-1), dict(power=59), dict(power=float("inf"))):
        with pytest.raises(ValueError):
            ml.validate_profile(custom | change, 4)


def test_csv_is_multi_engine_and_raw():
    engines = ml.parse_csv(EXAMPLE.read_bytes())
    assert [len(e["rows"]) for e in engines] == [281, 94, 199]
    for engine, key in zip(engines, ("4-248", "4-247", "2-257")):
        np.testing.assert_allclose(engine["rows"], ml.seed(key), atol=1e-12, rtol=0)
        assert engine["price"] > 0
    assert "truth" not in ml.CSV_FIELDS


@pytest.mark.parametrize("col, replacement", [
    (0, "=BAD"), (1, "Autre"), (2, "X"), (3, "-1"), (3, "NaN"),
    (3, "8000000"), (4, "1"), (4, "3"), (5, "55000"), (6, "-1"),
    (7, "0"), (8, "inf"), (14, "300000"), (19, ""), (28, "nan"),
])
def test_csv_rejects_bad_second_row(col, replacement):
    lines = EXAMPLE.read_text(encoding="utf-8-sig").splitlines()[:3]
    fields = lines[2].split(";")
    fields[col] = replacement
    lines[2] = ";".join(fields)
    with pytest.raises(ValueError, match="Ligne 3"):
        ml.parse_csv("\n".join(lines).encode())


def test_csv_rejects_empty_file_unknown_columns_and_duplicates():
    header, row = EXAMPLE.read_bytes().splitlines()[:2]
    for data in (b"", header, header + b";prediction", b"\n".join([header, row, row]),
                 b"\n".join([header, row, row.replace(b"AP-301", b"AP-999")])):
        with pytest.raises(ValueError):
            ml.parse_csv(data)
