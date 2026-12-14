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


@pytest.mark.parametrize("ds", [1, 2, 3, 4])
def test_donor_trajectory_is_coherent_and_incremental(ds):
    """Un moteur neuf suit une seule trajectoire NASA, relevé après relevé."""
    donor = ml.healthy_donor(ds, "test", 0)
    assert donor == ml.healthy_donor(ds, "test", 0) and donor["pos"] == 0
    whole = ml.next_rows(ds, donor, 35)
    first = ml.next_rows(ds, donor, 34)
    rest = ml.next_rows(ds, dict(donor, pos=34), 1)
    assert whole == first + rest
    assert all(len(row) == 24 for row in whole)
    assert ml.next_rows(ds, dict(donor, pos=donor["len"]), 3) == []
    assert len(ml.analyze(ds, whole)["pred"]) == 35
    with pytest.raises(ValueError):
        ml.analyze(ds, [])
    with pytest.raises(ValueError, match="trop long"):
        ml.healthy_donor(ds, "test", 10_000)


DEMO_ENGINES = ["4-103", "4-55", "4-2", "4-3", "4-4", "4-10", "1-82", "2-232"]


def _fall(ds, rows, donor):
    """Estimation brute des modèles sur l'historique prolongé jusqu'à la panne du donneur."""
    return ml.analyze(ds, rows + ml.next_rows(ds, donor, 10_000))["pred"]


def test_match_donor_is_deterministic_and_follows_the_estimate():
    """Le donneur se choisit sur les relevés et l'estimation courante, sans vraie RUL."""
    assert not hasattr(ml, "true_rul")
    rows = ml.seed("4-103")
    last = ml.analyze(4, rows)["pred"][-1]
    donor = ml.match_donor(4, rows, last)
    assert donor == ml.match_donor(4, rows, last)
    assert abs(donor["len"] - donor["pos"] - last) <= max(10, .25 * last)
    assert len(donor["off"]) == len(ml.no_offset(4))
    # Une estimation plafonnée (moteur sain) exige au moins autant de vols devant soi.
    healthy = ml.match_donor(4, ml.seed("4-55"), 125.1)
    assert healthy["len"] - healthy["pos"] >= 125
    # Un donneur déjà pris est écarté tant qu'il en reste d'autres.
    assert ml.match_donor(4, rows, last, exclude={donor["unit"]})["unit"] != donor["unit"]


def test_healthy_donor_has_no_offset_and_raw_rows():
    """Début de vie d'un donneur sain : aucun décalage, relevés NASA tels quels."""
    donor = ml.healthy_donor(4, "test", 0)
    assert donor["off"] == ml.no_offset(4)
    units, data, _ = ml._bank(4)
    assert ml.next_rows(4, donor, 5) == data[units.index(donor["unit"])][:5].tolist()


@pytest.mark.parametrize("ds", [1, 4])
def test_offset_joins_without_sensor_level_jump(ds):
    """Un moteur dont les capteurs sont décalés se prolonge sans saut de niveau.

    L'historique est le début d'un donneur auquel on ajoute un décalage connu (0,15 en
    unités normalisées) ; le décalage retrouvé au raccord est celui-là, et la suite
    reste au même niveau, alors que sans décalage les capteurs sautent de 0,15.
    """
    units, data, _ = ml._bank(ds)
    unit = 0
    shift = np.full(len(ml.no_offset(ds)), .15)
    start = dict(unit=units[unit], len=len(data[unit]), pos=0, off=shift.tolist())
    history = ml.next_rows(ds, start, 100)
    joined = dict(start, pos=100)
    off = ml.raccord_offset(ds, history, joined)
    np.testing.assert_allclose(off, shift, atol=1e-9)
    jumps = []
    for donor in (dict(joined, off=off), dict(joined, off=ml.no_offset(ds))):
        smooth = ml._smoothed(ds, np.array(history + ml.next_rows(ds, donor, 20)))
        jumps.append(float(np.abs(smooth[100:110].mean(0) - smooth[90:100].mean(0)).mean()))
    assert jumps[0] < .03 and jumps[1] > .1


def test_estimate_does_not_climb_after_the_join_on_demo_engines():
    """Aucune remontée de l'estimation brute au-delà de 12 vols sur les moteurs de démo.

    Mesuré après correction : au plus ~6 vols (bruit propre aux LSTM, surtout sur les jeux à six
    régimes) ; avant correction, jusqu'à 26 vols. 12 vols laisse la marge du bruit sans
    laisser passer un saut de raccord.
    """
    for key in DEMO_ENGINES:
        ds, rows = int(key[0]), ml.seed(key)
        donor = ml.match_donor(ds, rows, ml.analyze(ds, rows)["pred"][-1])
        pred = _fall(ds, rows, donor)
        low, worst = float("inf"), 0.
        for value in pred[len(rows) - 1:]:
            low = min(low, value)
            worst = max(worst, value - low)
        assert worst <= 12, (key, worst)


@pytest.mark.parametrize("key", ["4-55", "4-10", "2-232"])
def test_estimate_does_not_climb_when_the_best_donors_are_taken(key):
    """Les 5 premiers choix pris : le donneur suivant ne fait pas non plus remonter l'estimation."""
    ds, rows = int(key[0]), ml.seed(key)
    last = ml.analyze(ds, rows)["pred"][-1]
    taken = set()
    for _ in range(5):
        taken.add(ml.match_donor(ds, rows, last, taken)["unit"])
    donor = ml.match_donor(ds, rows, last, taken)
    assert ml._rises()[str(ds)][str(donor["unit"])] <= ml._REMONTEE_MAX
    assert ml.rise(_fall(ds, rows, donor)[len(rows) - 1:]) <= 12


def test_calm_donors_only_when_some_remain():
    """Aucun tirage ne retombe sur un donneur qui remonte seul ; les 7 de FD004 existent bien."""
    rises = ml._rises()["4"]
    assert sum(v > 25 for v in rises.values()) == 7
    for salt in range(60):
        donor = ml.healthy_donor(4, f"x/{salt}")
        assert rises[str(donor["unit"])] <= ml._REMONTEE_MAX


def test_profile_validation():
    custom = dict(id="custom", altitude=32100, mach=.79, power=99)
    assert ml.validate_profile(custom, 4)["power"] == 99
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
