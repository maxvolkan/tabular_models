# tabular-models

Tabular foundation models on NASA [OSDR](https://www.nasa.gov/osdr/) data for the
**Digital Twin Retina** subgroup of the OSDR/GeneLab
[AI/ML Analysis Working Group (AWG)](https://science.nasa.gov/citizen-science/osdr-awg/).

The current focus is evaluating **[TabPFN-3.5](https://docs.priorlabs.ai/changelog/tabpfn-3.5)**
(Prior Labs, Sept 2026) on the multi-assay **Rodent Research 9 (RR-9) mouse retina** data. That is the same data
the group's reference notebook (`notebooks/reference/RR9_Retina_CVAE.ipynb`) prepares for synthetic-data
and digital-twin work.

## How this fits the subgroup's mission

The AI/ML AWG builds AI/ML tools for spaceflight biology and human health. In NASA's description, digital
twins are "trained to predict biological system responses to spaceflight stressors"
([NASA Ames AI4LS](https://www.nasa.gov/ames/space-biosciences/research-branch/artificial-intelligence-for-life-in-space/)).
The Digital Twin Retina subgroup applies that to the mouse retina after 35 days on the ISS, using RR-9:
RNA-seq, proteomics, histology, micro-CT and intra-ocular pressure from the same cohort.

The core obstacle is data. There are 100 mice, and most assays cover only 10-23 of them. The group's pipeline has
therefore been to **amplify the data with generative models before training the twin**. The AWG's
[AI4LS GAN](https://github.com/nasa/AI4LS/tree/gan-pub) generates synthetic expression data, and a
**Conditional VAE (CVAE)** is the next architecture under evaluation (hence the reference notebook's name).
That notebook names two open questions:

1. *"The ML model for the digital twin has not been identified yet."*
2. *"Testing needs to be done to see whether a larger synthetic dataset should be generated prior to digital twin training."*

TabPFN is relevant to both. It is pretrained to do in-context learning on small tables, so it may serve as
the twin itself without any synthetic augmentation (question 1). It can also act as a generator and imputer
through `tabpfn-extensions`, which makes it a direct comparison point for the GAN and CVAE (question 2).

**Start with `notebooks/00_rr9_tabpfn_overview`.** It runs the whole study in one place, written to be presented:
the data, flight vs ground classification, phenotype prediction with intervals, imputation (including distribution
checks of the imputed values) and impute → CVAE synthetic data, with takeaways after each part and a summary for the
subgroup. Notebooks 01-05 are the detailed versions of each part.

| Subgroup question | Where it is addressed |
|---|---|
| Which model for the twin? | `02` (flight vs ground) and `03` (phenotype prediction, intervals) benchmark TabPFN-3.5 against baselines and the notebook's KNN-imputation pipeline |
| Does the twin give calibrated uncertainty? | `03` §2: coverage of TabPFN's 80% predictive intervals |
| Twin interface (condition → phenotype) | `03` §3: switch an animal's condition and see the predicted change |
| How good is imputation, and is the current KNN step sound? | `04`: TabPFN imputers vs the reference notebook's KNN on hidden assay blocks and RNA-seq. Also documents a column-shift bug in the reference pipeline |
| Is synthetic data needed / which generator? | `05`: imputation (KNN / group mean / TabPFN / TabPFN multiple imputation) → CVAE, synthetic mice scored on held-out real mice. GAN comparison not started |
| Future modalities from the reference notebook | Raw images (OSD-568/557) and RR-9 environmental telemetry are not started |

## First results (2026-10-03, TabPFN-3.5 on an RTX 3090)

- **Classification (`02`):**
  - Every flight-vs-ground task beats chance (p ≤ 0.01).
  - TabPFN-3.5 is competitive but not dominant. It ties or trails simple models on most tasks and leads only on F vs all ground (AUC 0.75 vs 0.70–0.72).
  - RNA-seq and proteomics separate F from GC perfectly for nearly every model, so they can't rank models.
- **Phenotype prediction (`03`):**
  - A plain group-mean predictor beats or ties every model, TabPFN included, on point accuracy.
  - TabPFN's 80% predictive intervals are roughly calibrated (pooled coverage 0.76).
  - RNA-seq → TUNEL looks impressive for TabPFN (R² 0.76), but the F/GC label alone gives 0.73.
- **Data:**
  - Flight IOP sits *between* the controls: below GC, Viv and CC2, above the timing-matched CC1. A single
    "spaceflight effect" depends on which control you pick.
- **Reference-pipeline bug (`04` §B1):** cells 45 and 49 of `RR9_Retina_CVAE.ipynb` label the KNN output with
  columns shifted by 36 positions.
  - The reported imputation check (ρ ≈ −0.03) measures the shift, not the imputer. Labelled correctly, the same
    KNN gives ρ = +0.08 and +0.20.
  - The imputed table written for the GAN (`imp_df_knn.csv`) has the same mislabelled columns.

The takeaways cell at the end of each notebook has the details and caveats.

## Layout

```
src/tabular_models/
  osdr.py          cached downloads from the OSDR data + metadata APIs (any study)
  rr9_retina.py    RR-9 retina table: 5 studies, 9 assays, 100 mice (port of the reference notebook's data prep)
  modeling.py      TabPFN-3.5 factories, baselines, small-n CV, permutation tests, predictive quantiles
  imputation.py    TabPFN imputers (column-wise, multiple imputation, official tabpfn-extensions), baselines, benchmark
  cvae.py          mask-aware conditional VAE with early stopping and TensorBoard logging
  synthetic.py     scoring synthetic data against held-out real mice (CRPS, coverage), masking unmeasured cells
  plotting.py      shared figure style / model-comparison plot
  report.py        result caching (data/results/) and the larger figures for notebook 00
notebooks/
  00_rr9_tabpfn_overview.py           the whole study in one presentable notebook (start here)
  01_rr9_retina_data.ipynb            build the table, assay availability, confounds, data-quality flags
  02_tabpfn_classify_flight.ipynb     flight vs ground classification: TabPFN-3.5 vs baselines
  03_tabpfn_predict_phenotypes.ipynb  phenotype regression, interval calibration, what-if (digital-twin view)
  04_tabpfn_imputation.ipynb          TabPFN imputation vs the reference pipeline's KNN (hidden assay blocks, RNA-seq)
  05_impute_then_cvae.ipynb           impute (KNN / group mean / TabPFN / TabPFN multiple imputation) -> CVAE -> score synthetic mice
  reference/RR9_Retina_CVAE.ipynb     the AWG reference notebook (unchanged)
tests/                                 pytest; `-m "not network"` skips OSDR downloads
data/                                  (gitignored) raw/ OSDR cache, processed/
```

## Setup (local, GPU)

Requires [uv](https://docs.astral.sh/uv/). The default PyPI torch wheel includes CUDA.

```bash
uv sync                      # creates .venv with tabpfn, torch, jupyterlab, ...
cp .env.example .env         # then fill in TABPFN_TOKEN (below)
uv run jupyter lab           # or point VS Code's kernel at .venv/bin/python
```

### TabPFN-3.5 weights (one-time)

The open weights are free for research, government and non-commercial use under the
TABPFN-3.5 License v1.0. They cannot be used for production or commercial purposes.
The download is gated on accepting that license:

1. Sign in at <https://platform.priorlabs.ai/account/licenses> and accept the TabPFN-3.5 license.
2. Create an API key at <https://platform.priorlabs.ai/account/api-keys>.
3. Put it in `.env` as `TABPFN_TOKEN=...` (the notebooks load `.env`).

A valid key is not enough on its own. If the account hasn't accepted the license, the download fails with
`TabPFNLicenseError`.

Alternatively, fit any TabPFN model once from an interactive terminal. It opens the login page and caches the
token in `~/.cache/tabpfn/auth_token`. This does not work from a non-interactive shell. Weights (~1.2 GB for base +
Fast) are cached in `~/.cache/tabpfn/`.

```python
from tabular_models.modeling import tabpfn_classifier   # TabPFN-3.5 (fast=True: 3.5-Fast alpha)
```

`tabpfn-extensions` (used for imputation) sends anonymous usage telemetry: fit and predict events with row and column
counts, no data values. Set `TABPFN_DISABLE_TELEMETRY=1` in `.env` to opt out.

## Google Colab

The repo is **private**, so Colab needs two secrets. Click the key icon in Colab's left sidebar, add each one, and
switch on "Notebook access":

| Secret | Value |
|---|---|
| `TABPFN_TOKEN` | Prior Labs API key. The account must have accepted the TabPFN-3.5 license. |
| `GITHUB_TOKEN` | A GitHub *fine-grained* token: Settings → Developer settings → Fine-grained tokens. Grant **only** this repo, permission **Contents: Read-only**. |

Then:

1. **Open a notebook.** Go to File → Open notebook → GitHub, tick "Include private repos", and choose `maxvolkan/tabular_models`.
   Or use a link: `https://colab.research.google.com/github/maxvolkan/tabular_models/blob/main/notebooks/05_impute_then_cvae.ipynb`
2. **Pick the GPU.** Go to Runtime → Change runtime type and choose **L4**. The tables are tiny, so each TabPFN fit is dominated by
   fixed overhead. An A100 or H100 spends compute units faster without finishing noticeably sooner. A T4 works but is slower.
3. **Run all cells.** The first cell installs this package from the private repo and loads the secrets. Each fresh session
   re-downloads the TabPFN weights (~1.2 GB) and the OSDR files (~30 MB).

Results live in the Colab session. Use File → Download .ipynb, or File → Save a copy in GitHub, to keep them.

## Running the overview notebook (00)

`notebooks/00_rr9_tabpfn_overview.py` is a jupytext "percent" file. Open it in VS Code, nvim-colab or JupyterLab
(with jupytext), or convert it: `uvx jupytext --to ipynb notebooks/00_rr9_tabpfn_overview.py`.

- `MODE = "quick"` runs everything end to end in ~25 min on a laptop (M3: TabPFN-3.5-Fast, fewer CV repeats and
  imputation draws, no permutation tests). Use it to check the notebook runs.
- `MODE = "full"` is the presentation run, on a CUDA GPU (RTX 3090 or Colab L4, roughly an hour). The numbers quoted in the
  notebook's text come from full runs.
- Every expensive step is cached in `data/results/`, keyed by its settings, so re-running redraws the figures in
  seconds. `RECOMPUTE = True` (or deleting the folder) forces a refit.

## Watching training (TensorBoard)

`TabularCVAE(log_dir=...)` writes TensorBoard curves:
- training loss, reconstruction and KL
- the validation ELBO used for early stopping (in the `early_stopping` run)
- the final refit (in the `final` run)

Notebook 05 logs every fold and imputer under `runs/`.

- **Inside the notebook** (JupyterLab or Colab): run the TensorBoard cell before the training cell. The panel keeps
  updating while training runs.
- **Locally, in a terminal:** `uv run tensorboard --logdir runs`, then open <http://localhost:6006>.

The slow step in notebook 05 is TabPFN imputation, which is not gradient training. Its progress shows in the cell output
(one line per fold and imputer), not in TensorBoard.

## Data notes (read before interpreting results)

- **Tiny n.** There are 100 mice, but only tonometry covers all of them. RNA-seq covers 16 (F/GC) and proteomics 12 (F/GC, different
  animals from the RNA-seq mice). Histology and imaging cover 10-23.
- **Confounded contrasts.** Hurricane Irma pushed the GC and Viv dissections months past flight, so F vs GC mixes
  spaceflight with dissection date. CC1 is matched to the flight timing but ate a different diet.
- **Missingness carries group information.** Whole groups lack whole assays. Notebook 02 includes a
  "missingness-only" model as a leakage check.
- **ZO-1 (OSD-568)**: several GC values equal the F values or share their decimals. This is likely a copy/paste
  artifact, so ZO-1 is excluded from modeling until it is confirmed.
- **`hne` is 4-HNE** (oxidative-stress immunostaining, OSD-557), not H&E as the reference notebook says.
- No scaling or imputation is done up front. TabPFN handles NaN natively, and the baselines impute inside
  their CV pipelines.

## Tests

```bash
uv run pytest                    # includes OSDR network tests
uv run pytest -m "not network"   # offline only
```
