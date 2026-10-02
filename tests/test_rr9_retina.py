import pandas as pd
import pytest

from tabular_models.rr9_retina import (
    PHENOTYPE_FILES,
    RR9Retina,
    group_from_source_name,
    load_rr9_metadata,
    load_rr9_retina,
    normalize_source_name,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("F15_Mouse_Eye", "F15"),
        ("GC3_Mouse_Eye", "GC3"),
        ("Gc17_Mouse_Eye", "GC17"),
        ("V10_Mouse_Eye", "Viv10"),
        ("Viv15_Mouse_Eye", "Viv15"),
        ("VG15_Mouse_Eye", "CC2_15"),
        ("CC2_18_Mouse_Eye", "CC2_18"),
        ("FViv1_CC1_Mouse_Eye", "CC1_1"),
    ],
)
def test_normalize_source_name(raw, expected):
    assert normalize_source_name(raw) == expected


def test_normalize_source_name_rejects_unknown():
    with pytest.raises(ValueError):
        normalize_source_name("Mouse_Eye_42")


@pytest.mark.parametrize(
    ("name", "group"),
    [("F1", "F"), ("GC20", "GC"), ("Viv7", "Viv"), ("CC1_3", "CC1"), ("CC2_19", "CC2")],
)
def test_group_from_source_name(name, group):
    assert group_from_source_name(name) == group


def test_availability_and_subset():
    df = pd.DataFrame(
        {"g1": [1.0, None, None], "p1": [None, 2.0, None], "p2": [None, None, 3.0]},
        index=pd.Index(["F1", "GC1", "Viv1"], name="Source Name"),
    )
    df["group"] = pd.Categorical(["F", "GC", "Viv"])
    data = RR9Retina(df=df, assays={"rnaseq": ["g1"], "tunel": ["p1", "p2"]})

    avail = data.availability()
    assert avail.loc["F1"].tolist() == [True, False]
    assert avail.loc["Viv1"].tolist() == [False, True]
    assert data.subset(["F", "GC"], ["tunel"]).index.tolist() == ["GC1"]
    assert data.phenotype_columns == ["p1", "p2"]


# Source Name lists hand-written in the reference notebook (cell 7), in file row order.
NOTEBOOK_SOURCE_NAMES = {
    "zo1": ["F15", "F16", "F17", "F18", "F19", "F20", "GC15", "GC16", "GC17", "GC18", "GC19", "GC20"],
    "tunel": ["F15", "F16", "F17", "F18", "F19", "F20", "GC15", "GC16", "GC17", "GC18", "GC19", "GC20",
              "CC2_15", "CC2_16", "CC2_17", "CC2_18", "CC2_20", "Viv15", "Viv16", "Viv17", "Viv18", "Viv19", "Viv20"],
    "pecam": ["F15", "F16", "F17", "F18", "F19", "F20", "GC15", "GC16", "GC17", "GC18", "GC19"],
    "microct": ["F10", "F12", "F13", "F14", "Viv10", "Viv12", "Viv13", "Viv14", "GC10", "GC11", "GC13", "GC14"],
    "hne": ["F15", "F16", "F17", "F18", "F19", "F20", "GC15", "GC16", "GC17", "GC18", "GC19",
            "Viv15", "Viv16", "Viv17", "Viv18", "Viv19", "Viv20", "CC2_15", "CC2_16", "CC2_17", "CC2_18", "CC2_19", "CC2_20"],
    "tonometry": [f"F{i}" for i in range(1, 21)] + [f"CC1_{i}" for i in range(1, 21)]
    + [f"GC{i}" for i in range(1, 21)] + [f"Viv{i}" for i in range(1, 21)] + [f"CC2_{i}" for i in range(1, 21)],
}


@pytest.mark.network
@pytest.mark.parametrize("assay", sorted(NOTEBOOK_SOURCE_NAMES))
def test_parsed_names_match_notebook(assay):
    from tabular_models.osdr import fetch_study_file

    osd, filename, name_col = PHENOTYPE_FILES[assay]
    raw = pd.read_csv(fetch_study_file(osd, filename))
    assert raw[name_col].map(normalize_source_name).tolist() == NOTEBOOK_SOURCE_NAMES[assay]


@pytest.mark.network
def test_load_rr9_retina():
    data = load_rr9_retina()
    assert data.df.shape[0] == 100
    assert data.df["group"].value_counts().eq(20).all()
    assert len(data.genes) == 1000 and len(data.proteins) == 1000
    assert len(data.df.columns) - 2 == 2036  # same feature count as the reference notebook
    avail = data.availability()
    assert avail["rnaseq"].sum() == 16
    assert avail["protein"].sum() == 12
    assert avail["tonometry"].all()


@pytest.mark.network
def test_metadata_covers_all_mice():
    meta = load_rr9_metadata()
    data = load_rr9_retina()
    assert set(meta.index) == set(data.df.index)
    assert (meta["group"] == data.df.loc[meta.index, "group"].astype(str)).all()
