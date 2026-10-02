"""Rodent Research 9 (RR-9) mouse retina: multi-assay table from OSDR.

Port of the AWG reference notebook ``notebooks/reference/RR9_Retina_CVAE.ipynb``
(data preparation, cells 3-13 and 81) with these deliberate differences:

* Source Names are parsed from each file's own sample-name column rather than
  assigned from hand-written positional lists (the parsed names reproduce the
  notebook's lists exactly; see ``tests/test_rr9_retina.py``).
* ``group`` is derived from the Source Name, not assigned positionally after the merge.
* No scaling and no imputation: values stay raw with NaNs, since TabPFN handles
  missing values natively and fitting a scaler/imputer before a train/test
  split leaks information.

Assays (all from RR-9; one row per mouse after merging):

    rnaseq     OSD-255  RNA-seq normalized counts (right eye)              F/GC only, n=16
    protein    OSD-715  proteomics, log2 iBAQ ComBat-corrected (left eye)  F/GC only, n=12
    zo1        OSD-568  ZO-1 immunostaining (blood-retinal barrier)        n=12 (see DATA_QUALITY_NOTES)
    tunel      OSD-568  TUNEL apoptosis / DNA damage                       n=23
    pecam      OSD-568  PECAM-1 immunostaining (endothelial cells)         n=11
    microct    OSD-557  micro-CT eye structure / layer thickness           n=12
    pna        OSD-557  PNA immunostaining (cone photoreceptors)           n=10
    hne        OSD-557  4-HNE immunostaining (oxidative stress)            n=23
    tonometry  OSD-583  intra-ocular pressure, both eyes                   n=100 (all mice)

Note: the reference notebook calls ``hne`` "H&E"; OSD-557 lists it as a 4-HNE
(4-hydroxynonenal) immunostaining assay.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from tabular_models.osdr import fetch_study_file, fetch_study_metadata

GROUPS = ["F", "GC", "Viv", "CC1", "CC2"]
GROUP_DESCRIPTIONS = {
    "F": "Flight: 35 days on the ISS",
    "GC": "Ground control: flight-habitat hardware on Earth, matched cohort",
    "Viv": "Vivarium: standard vivarium cages on Earth, matched cohort",
    "CC1": "Cohort control 1: added after Hurricane Irma delayed GC/Viv (formerly 'FViv')",
    "CC2": "Cohort control 2: ground cohort-matched control",
}

OMICS_ASSAYS = ["rnaseq", "protein"]
PHENOTYPE_FILES = {
    # assay: (OSD study, data-manager filename, sample-name column)
    "zo1": ("OSD-568", "LSDS-5_immunostaining_microscopy_Zo-1tr_TRANSFORMED.csv", "Sample_Name"),
    "tunel": ("OSD-568", "LSDS-5_immunostaining_microscopy_TUNELtr_TRANSFORMED.csv", "Sample_Name"),
    "pecam": ("OSD-568", "LSDS-5_immunostaining_microscopy_PECAMtr_TRANSFORMED.csv", "Sample_Name"),
    "microct": ("OSD-557", "LSDS-1_microCT_MicroCT_Transformed_Reusable_Results.csv", "Sample Name"),
    "pna": ("OSD-557", "LSDS-1_immunostaining_microscopy_PNAtr_Transformed_Reusable_Results.csv", "Sample Name"),
    "hne": ("OSD-557", "LSDS-1_immunostaining_microscopy_HNEtr_Transformed_Reusable_Results.csv", "Sample Name"),
    "tonometry": ("OSD-583", "LSDS-16_tonometry_maoTRANSFORMED.csv", "Sample Name"),
}
RNASEQ_FILE = ("OSD-255", "GLDS-255_rna_seq_Normalized_Counts.csv")
PROTEIN_FILE = ("OSD-715", "GLDS-639_proteomics_01_Mao_RR9_Retina_092018_MQ_iBAQ.xlsx")

# GEO sample -> Source Name for the RNA-seq columns (from the reference notebook)
GSM_TO_SOURCE = {
    "GSM3932693": "GC9",
    "GSM3932694": "GC11",
    "GSM3932695": "GC15",
    "GSM3932696": "GC16",
    "GSM3932697": "GC17",
    "GSM3932698": "GC18",
    "GSM3932699": "GC19",
    "GSM3932700": "GC20",
    "GSM3932701": "F9",
    "GSM3932702": "F11",
    "GSM3932703": "F15",
    "GSM3932704": "F16",
    "GSM3932705": "F17",
    "GSM3932706": "F18",
    "GSM3932707": "F19",
    "GSM3932708": "F20",
}

DATA_QUALITY_NOTES = {
    "zo1": (
        "OSD-568 ZO-1: GC15/GC16 values are identical to F15/F16, and GC17, GC18 and "
        "GC20 share their 4 decimal places with F17, F18 and F20 (they differ by a "
        "whole number). This looks like a copy/paste artifact; confirm with the data "
        "submitters before drawing conclusions from ZO-1."
    ),
    "tonometry": (
        "Measurement start/end times are dropped: CC1 was measured ~5 h later in the "
        "day than F, so time of day would leak group membership."
    ),
}

# Prefixes seen in OSDR sample names, mapped to the canonical group.
# Order matters: longer prefixes first.
_PREFIX_TO_GROUP = {
    "fviv": "CC1",  # tonometry: "FViv1_CC1_Mouse_Eye"
    "cc1_": "CC1",
    "cc2_": "CC2",
    "vg": "CC2",  # TUNEL: "VG15_Mouse_Eye"
    "viv": "Viv",
    "v": "Viv",  # microCT/TUNEL: "V15_Mouse_Eye"
    "gc": "GC",  # ZO-1 has a stray "Gc17"
    "f": "F",
}
_SAMPLE_RE = re.compile(r"^(" + "|".join(_PREFIX_TO_GROUP) + r")(\d+)", re.IGNORECASE)
_FACTOR_TO_GROUP = {
    "Space Flight": "F",
    "Ground Control": "GC",
    "Vivarium Control": "Viv",
    "Cohort Control 1": "CC1",
    "Cohort Control 2": "CC2",
}


def source_name(group: str, animal: int | str) -> str:
    """Canonical Source Name, e.g. ``F15``, ``GC3``, ``Viv20``, ``CC1_4``, ``CC2_18``."""
    return f"{group}_{animal}" if group.startswith("CC") else f"{group}{animal}"


def normalize_source_name(sample_name: str) -> str:
    """Map any RR-9 sample label to its canonical Source Name.

    ``"FViv1_CC1_Mouse_Eye" -> "CC1_1"``, ``"VG15_Mouse_Eye" -> "CC2_15"``,
    ``"V10_Mouse_Eye" -> "Viv10"``, ``"Gc17_Mouse_Eye" -> "GC17"``.
    """
    m = _SAMPLE_RE.match(sample_name.strip())
    if not m:
        raise ValueError(f"Unrecognized RR-9 sample name: {sample_name!r}")
    return source_name(_PREFIX_TO_GROUP[m.group(1).lower()], int(m.group(2)))


def group_from_source_name(name: str) -> str:
    """Experimental group (one of ``GROUPS``) for a canonical Source Name."""
    return _PREFIX_TO_GROUP[_SAMPLE_RE.match(name).group(1).lower()]


@dataclass
class RR9Retina:
    """Merged RR-9 retina table.

    ``df`` is indexed by Source Name (one row per mouse) and holds every feature
    column plus ``group`` (categorical, ordered as ``GROUPS``) and
    ``spaceflight`` (bool). ``assays`` maps each assay to its feature columns.
    """

    df: pd.DataFrame
    assays: dict[str, list[str]]

    @property
    def genes(self) -> list[str]:
        return self.assays.get("rnaseq", [])

    @property
    def proteins(self) -> list[str]:
        return self.assays.get("protein", [])

    @property
    def phenotypes(self) -> dict[str, list[str]]:
        return {a: cols for a, cols in self.assays.items() if a not in OMICS_ASSAYS}

    @property
    def phenotype_columns(self) -> list[str]:
        return [c for cols in self.phenotypes.values() for c in cols]

    def availability(self) -> pd.DataFrame:
        """Samples x assays boolean matrix: does the mouse have any value for the assay?"""
        return pd.DataFrame(
            {a: self.df[cols].notna().any(axis=1) for a, cols in self.assays.items()},
            index=self.df.index,
        )

    def subset(self, groups: list[str], assays: list[str]) -> pd.DataFrame:
        """Rows in ``groups`` that have at least one measured assay in ``assays``."""
        avail = self.availability()[assays].any(axis=1)
        return self.df[self.df["group"].isin(groups) & avail]


def _read_phenotype(assay: str) -> pd.DataFrame:
    osd, filename, name_col = PHENOTYPE_FILES[assay]
    raw = pd.read_csv(fetch_study_file(osd, filename))
    # Numeric measurement columns only: drops sample names, Treatment, factor values, and
    # tonometry's time_Start/Time_End (strings).
    values = raw.select_dtypes("number")
    values.columns = [f"{c}_{assay}" for c in values.columns]
    values.index = pd.Index(raw[name_col].map(normalize_source_name), name="Source Name")
    return values


def _read_rnaseq() -> pd.DataFrame:
    rnaseq = pd.read_csv(fetch_study_file(*RNASEQ_FILE), index_col=0).transpose()
    rnaseq.index = pd.Index(rnaseq.index.map(GSM_TO_SOURCE), name="Source Name")
    return rnaseq


def _read_protein() -> pd.DataFrame:
    # Sheet layout: a few header rows (ID, Sample, Category, batch, Group) above
    # one row per protein; transpose so samples are rows.
    protein = pd.read_excel(
        fetch_study_file(*PROTEIN_FILE), sheet_name="Combat corrected", index_col=0
    ).transpose()
    protein = (
        protein.drop(protein.columns[[0, 1, 2, 4, 5, 6]], axis=1)
        .rename(columns={"Sample": "Source Name"})
        .set_index("Source Name")
        .apply(pd.to_numeric, errors="coerce")
    )
    protein.index = protein.index.map(str)
    protein.columns = protein.columns.map(str)
    return protein


def _filter_omics(df: pd.DataFrame, n_top: int, max_zero_frac: float) -> pd.DataFrame:
    """Drop features with too many zeros, keep the ``n_top`` most variable (label-free)."""
    df = df.loc[:, (df == 0).mean() < max_zero_frac]
    return df.loc[:, df.var().nlargest(n_top).index]


def load_rr9_retina(
    n_top_genes: int = 1000,
    n_top_proteins: int = 1000,
    max_zero_frac: float = 0.01,
    log1p_rnaseq: bool = False,
) -> RR9Retina:
    """Download (cached) and merge all RR-9 retina assays into one table.

    Defaults match the reference notebook: drop omics features with >=1% zeros,
    then keep the 1000 most variable genes and proteins. The variance filter
    uses no labels, so applying it before cross-validation does not leak.
    ``log1p_rnaseq`` log-transforms the normalized counts before filtering
    (proteomics is already log2).
    """
    rnaseq = _read_rnaseq()
    if log1p_rnaseq:
        rnaseq = rnaseq.transform("log1p")
    tables = {
        "rnaseq": _filter_omics(rnaseq, n_top_genes, max_zero_frac),
        "protein": _filter_omics(_read_protein(), n_top_proteins, max_zero_frac),
        **{assay: _read_phenotype(assay) for assay in PHENOTYPE_FILES},
    }
    df = pd.concat(tables.values(), axis=1, join="outer")
    df = df.loc[sorted(df.index, key=_sort_key)]
    df.index.name = "Source Name"

    df["group"] = pd.Categorical(df.index.map(group_from_source_name), categories=GROUPS)
    df["spaceflight"] = df["group"] == "F"
    return RR9Retina(df=df, assays={a: list(t.columns) for a, t in tables.items()})


def _sort_key(name: str) -> tuple[int, int]:
    """Order by group (as in ``GROUPS``), then animal number."""
    return GROUPS.index(group_from_source_name(name)), int(re.search(r"(\d+)$", name).group(1))


def load_rr9_metadata() -> pd.DataFrame:
    """Per-mouse characteristics from the OSD-583 (tonometry, all 100 mice) metadata.

    Characteristics are looked up by their category name rather than list
    position, and Source Names are rebuilt from the factor value + animal number.
    """
    study = fetch_study_metadata(583)["study"]["OSD-583"]["studies"][0]
    categories = {
        c["@id"]: c["characteristicType"]["annotationValue"] for c in study["characteristicCategories"]
    }
    rows = {}
    for sample in study["materials"]["samples"]:
        group = _FACTOR_TO_GROUP[sample["factorValues"][0]["value"]["annotationValue"]]
        animal = int(re.search(r"(\d+)$", sample["name"]).group(1))
        row = {"group": group}
        for c in sample["characteristics"]:
            value = c["value"]
            row[categories[c["category"]["@id"]]] = (
                value["annotationValue"] if isinstance(value, dict) else value
            )
        rows[source_name(group, animal)] = row
    meta = pd.DataFrame.from_dict(rows, orient="index").rename_axis("Source Name")
    meta = meta.loc[sorted(meta.index, key=_sort_key)]
    if "Age at Launch" in meta:
        meta["Age at Launch"] = pd.to_numeric(meta["Age at Launch"])
    return meta
