# TabPFN-3.5 on RR-9 mouse retina: a model for the Digital Twin?

**Digital Twin Retina subgroup, OSDR/GeneLab AI/ML Analysis Working Group** · Max Volkan

The subgroup's reference notebook (`reference/RR9_Retina_CVAE.ipynb`) leaves two questions open:

1. *Which ML model should the digital twin use?*
2. *Should a larger synthetic dataset be generated before training it?*

This notebook tests **TabPFN-3.5** (Prior Labs, Sept 2026) against both. TabPFN is a tabular foundation model: it is pretrained to learn from a small table in context, with no tuning, which suits RR-9, where most assays cover 10-23 mice.

| Part | Question |
|---|---|
| 1 | What data is there, and what limits it? |
| 2 | Can a model tell flight from ground? |
| 3 | Can it predict an unmeasured phenotype, with honest uncertainty? |
| 4 | Is imputation sound? Do imputed values look real? |
| 5 | Does synthetic data (impute, then a CVAE) add information? |

Each part ends with its takeaways. The summary for the subgroup is at the end.

**Running it.** Set `MODE` in the settings cell. `"quick"` checks everything end to end on a laptop in about 25 minutes (M3 MacBook), with the TabPFN-3.5-Fast checkpoint and fewer repeats. `"full"` is the GPU run that the numbers in the text come from (RTX 3090, roughly an hour). Results are cached in `data/results/`, so a second run only redraws the figures.


```python
# Setup: works locally (uv venv + .env) and in Google Colab (Secrets)
import os
import subprocess
import sys
import warnings

REPO = "maxvolkan/tabular_models"  # private GitHub repo

if "google.colab" in sys.modules:
    # Colab Secrets (key icon in the left sidebar), each with "Notebook access" switched on:
    #   TABPFN_TOKEN  Prior Labs API key (the account must have accepted the TabPFN-3.5 license)
    #   GITHUB_TOKEN  fine-grained GitHub token with read-only "Contents" access to this repo
    #   HF_TOKEN      optional Hugging Face read token (higher download rate limits)
    from google.colab import userdata

    _gh = userdata.get("GITHUB_TOKEN")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    f"git+https://x-access-token:{_gh}@github.com/{REPO}.git"], check=True)
    os.environ["TABPFN_TOKEN"] = userdata.get("TABPFN_TOKEN")
    os.environ["TABPFN_NO_BROWSER"] = "1"
else:
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True))  # <repo>/.env

from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", message="IProgress not found")  # tqdm without ipywidgets
warnings.filterwarnings("ignore", category=ConvergenceWarning)  # IterativeImputer baseline

import torch

if torch.cuda.is_available():
    device = torch.cuda.get_device_name(0)
elif torch.backends.mps.is_available():
    device = "Apple GPU (MPS)"
else:
    device = "CPU"
print("torch", torch.__version__, "| device:", device)
```

    torch 2.11.0+cu130 | device: NVIDIA A100-SXM4-40GB



```python
MODE = "full"     # "quick": laptop check, ~25 min; "full": the GPU run behind the numbers in the text
RECOMPUTE = False  # results are cached in data/results/; True recomputes them

FULL = MODE == "full"
FAST = not FULL                      # quick mode uses the TabPFN-3.5-Fast checkpoint throughout
N_REPEATS = 10 if FULL else 2        # CV repeats for tasks with n >= 30
N_PERMUTATIONS = 100 if FULL else 0  # label shuffles per permutation test, 0 = skip
N_TOP_GENES = 200 if FULL else 25    # genes in the RNA-seq imputation check
N_DRAWS = 10 if FULL else 3          # TabPFN multiple-imputation draws
MI_CENTRAL = 0.95                    # draws come from the central 95% of each predictive distribution
N_FOLDS = 5 if FULL else 3           # cross-validation folds for the CVAE
N_SYNTHETIC_PER_GROUP = 200          # synthetic mice per group
OFFICIAL_IMPUTER = False             # add the tabpfn-extensions imputer (~1 h on a 3090)

TABPFN = "TabPFN-3.5-Fast" if FAST else "TabPFN-3.5"
```


```python
import time
from functools import partial

import numpy as np
import pandas as pd
from IPython.display import display
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import LeaveOneOut, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from tabular_models import plotting, report
from tabular_models.cvae import TabularCVAE
from tabular_models.imputation import (
    block_masking_benchmark,
    group_mean_impute,
    imputation_diagnostics,
    iterative_impute,
    knn_impute,
    mean_impute,
    nrmse_by_fold,
    rank_agreement,
    tabpfn_columnwise_impute,
    tabpfn_multiple_impute,
    tabpfn_unsupervised_impute,
)
from tabular_models.modeling import (
    baseline_classifiers,
    baseline_regressors,
    evaluate_classifiers,
    evaluate_regressors,
    oof_quantiles,
    permutation_test,
    tabpfn_classifier,
    tabpfn_regressor,
)
from tabular_models.rr9_retina import GROUP_DESCRIPTIONS, GROUPS, load_rr9_retina
from tabular_models.synthetic import mask_unmeasured, score_conditional_samples

plotting.style()
cache = partial(report.cached, recompute=RECOMPUTE)

data = load_rr9_retina()  # downloads once into data/raw/, then reads from the cache
groups = data.df["group"]
pheno = {assay: cols for assay, cols in data.phenotypes.items() if assay != "zo1"}  # ZO-1
pheno_cols = [c for cols in pheno.values() for c in cols]
TARGETS = {  # one representative readout per histology / imaging assay
    "TUNEL+ cell density": "Density_tunel",
    "4-HNE+ cell density": "dentotal_hne",
    "Retina thickness (microCT)": "Retina_microct",
    "PNA+ cone density": "density_pna",
    "PECAM-1 intensity": "Average_pecam",
}
print(f"{MODE} mode, {TABPFN} | {data.df.shape[0]} mice, {data.df.shape[1] - 2} feature columns")
```

    full mode, TabPFN-3.5 | 100 mice, 2036 feature columns


## Part 1 · The data

Rodent Research 9 (RR-9): male C57BL/6J mice, 20 per group, 35 days on the ISS for the flight group. Five OSDR studies measured the retinas of the same cohort.

| Assay | Study | Measurement |
|---|---|---|
| `rnaseq` | OSD-255 | RNA-seq, 1000 most variable genes (right eye) |
| `protein` | OSD-715 | Proteomics, log2 iBAQ, ComBat-corrected, top 1000 (left eye) |
| `zo1` `tunel` `pecam` | OSD-568 | Tight junctions, apoptosis, endothelium (left eye) |
| `microct` `pna` `hne` | OSD-557 | Layer thickness, cone photoreceptors, 4-HNE oxidative stress |
| `tonometry` | OSD-583 | Intra-ocular pressure (IOP), 3 reads per eye |

**Timing matters for every comparison.** Hurricane Irma (Sept 2017) postponed the GC and Viv ground experiments to May 2018, so flight and its habitat-matched ground control were dissected months apart. CC1 was added to match the flight timing, but it ate a different diet (standard chow instead of NuRFB food bars). No ground group is a clean control.


```python
pd.DataFrame({"description": pd.Series(GROUP_DESCRIPTIONS), "mice": groups.astype(str).value_counts()}).loc[GROUPS]
```





  <div id="df-40db5622-3ab7-4823-9835-999652e52369" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>description</th>
      <th>mice</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>F</th>
      <td>Flight: 35 days on the ISS</td>
      <td>20</td>
    </tr>
    <tr>
      <th>GC</th>
      <td>Ground control: flight-habitat hardware on Ear...</td>
      <td>20</td>
    </tr>
    <tr>
      <th>Viv</th>
      <td>Vivarium: standard vivarium cages on Earth, ma...</td>
      <td>20</td>
    </tr>
    <tr>
      <th>CC1</th>
      <td>Cohort control 1: added after Hurricane Irma d...</td>
      <td>20</td>
    </tr>
    <tr>
      <th>CC2</th>
      <td>Cohort control 2: ground cohort-matched control</td>
      <td>20</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-40db5622-3ab7-4823-9835-999652e52369')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-40db5622-3ab7-4823-9835-999652e52369 button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-40db5622-3ab7-4823-9835-999652e52369');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>




### Which mice have which measurements?

This decides what can be modelled. Tonometry is the only assay covering all 100 mice. Omics exist only for F and GC, and RNA-seq and proteomics were run on **different** animals, so they never share a row. CC1 has nothing but tonometry.


```python
report.availability_figure(data);
data.availability().groupby(groups, observed=True).sum()
```





  <div id="df-2186f31c-b345-4999-ae1f-725f432f85a9" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>rnaseq</th>
      <th>protein</th>
      <th>zo1</th>
      <th>tunel</th>
      <th>pecam</th>
      <th>microct</th>
      <th>pna</th>
      <th>hne</th>
      <th>tonometry</th>
    </tr>
    <tr>
      <th>group</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>F</th>
      <td>8</td>
      <td>6</td>
      <td>6</td>
      <td>6</td>
      <td>6</td>
      <td>4</td>
      <td>5</td>
      <td>6</td>
      <td>20</td>
    </tr>
    <tr>
      <th>GC</th>
      <td>8</td>
      <td>6</td>
      <td>6</td>
      <td>6</td>
      <td>5</td>
      <td>4</td>
      <td>5</td>
      <td>5</td>
      <td>20</td>
    </tr>
    <tr>
      <th>Viv</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>6</td>
      <td>0</td>
      <td>4</td>
      <td>0</td>
      <td>6</td>
      <td>20</td>
    </tr>
    <tr>
      <th>CC1</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>20</td>
    </tr>
    <tr>
      <th>CC2</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>5</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>6</td>
      <td>20</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-2186f31c-b345-4999-ae1f-725f432f85a9')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-2186f31c-b345-4999-ae1f-725f432f85a9 button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-2186f31c-b345-4999-ae1f-725f432f85a9');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>





    
![png](notebook_files/notebook_7_1.png)
    


### Data-quality flags

- **ZO-1 (OSD-568)** looks like a copy/paste artifact (below). It is excluded from modelling until the data submitters confirm it.
- **`hne` is 4-HNE** immunostaining (oxidative stress), not H&E as the reference notebook says.
- **Tonometry times are dropped**: CC1 was measured ~5 h later in the day than F, so time of day would give away the group.


```python
zo1 = data.df["Average_zo1"]
animals = range(15, 21)
pd.DataFrame(
    {"F": [zo1[f"F{i}"] for i in animals], "GC": [zo1[f"GC{i}"] for i in animals]},
    index=pd.Index(animals, name="animal #"),
).assign(**{"GC - F": lambda t: (t["GC"] - t["F"]).round(4)})
```





  <div id="df-acdb53a0-6eeb-424d-9031-78f80a2cdcc1" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>F</th>
      <th>GC</th>
      <th>GC - F</th>
    </tr>
    <tr>
      <th>animal #</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>15</th>
      <td>34.8614</td>
      <td>34.8614</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>16</th>
      <td>40.8302</td>
      <td>40.8302</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>17</th>
      <td>33.1048</td>
      <td>49.1048</td>
      <td>16.0</td>
    </tr>
    <tr>
      <th>18</th>
      <td>22.5834</td>
      <td>28.5834</td>
      <td>6.0</td>
    </tr>
    <tr>
      <th>19</th>
      <td>31.9374</td>
      <td>43.5374</td>
      <td>11.6</td>
    </tr>
    <tr>
      <th>20</th>
      <td>19.3126</td>
      <td>31.3126</td>
      <td>12.0</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-acdb53a0-6eeb-424d-9031-78f80a2cdcc1')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-acdb53a0-6eeb-424d-9031-78f80a2cdcc1 button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-acdb53a0-6eeb-424d-9031-78f80a2cdcc1');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>




GC15 and GC16 equal F15 and F16 exactly, and GC17, GC18 and GC20 differ from their F counterparts by whole numbers.

### Tonometry, the one assay every mouse has


```python
report.by_group_figure(
    data.df, {"Left eye": "Avg_Left_tonometry", "Right eye": "Avg_Right_tonometry"},
    "Intra-ocular pressure (mmHg)", "IOP by group: flight (blue) vs the four ground groups",
);
data.df.groupby("group", observed=True)[["Avg_Left_tonometry", "Avg_Right_tonometry"]].agg(["mean", "std"]).round(1)
```





  <div id="df-e2912f15-e144-43d0-8d7a-518e301ddf6a" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead tr th {
        text-align: left;
    }

    .dataframe thead tr:last-of-type th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr>
      <th></th>
      <th colspan="2" halign="left">Avg_Left_tonometry</th>
      <th colspan="2" halign="left">Avg_Right_tonometry</th>
    </tr>
    <tr>
      <th></th>
      <th>mean</th>
      <th>std</th>
      <th>mean</th>
      <th>std</th>
    </tr>
    <tr>
      <th>group</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>F</th>
      <td>17.7</td>
      <td>2.0</td>
      <td>16.3</td>
      <td>1.9</td>
    </tr>
    <tr>
      <th>GC</th>
      <td>20.0</td>
      <td>2.3</td>
      <td>20.0</td>
      <td>2.4</td>
    </tr>
    <tr>
      <th>Viv</th>
      <td>20.1</td>
      <td>2.0</td>
      <td>19.7</td>
      <td>2.1</td>
    </tr>
    <tr>
      <th>CC1</th>
      <td>16.3</td>
      <td>2.0</td>
      <td>14.3</td>
      <td>1.9</td>
    </tr>
    <tr>
      <th>CC2</th>
      <td>19.0</td>
      <td>2.2</td>
      <td>19.4</td>
      <td>1.9</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-e2912f15-e144-43d0-8d7a-518e301ddf6a')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-e2912f15-e144-43d0-8d7a-518e301ddf6a button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-e2912f15-e144-43d0-8d7a-518e301ddf6a');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>





    
![png](notebook_files/notebook_11_1.png)
    


### Takeaways

- **n is tiny.** 100 mice, but histology and imaging cover 10-23 and omics 12-16.
- **Missingness is by design**: whole groups lack whole assays. Any imputer must invent CC1's histology from nothing (Part 4).
- **The IOP "flight effect" depends on the control.** Flight IOP is lower than GC, Viv and CC2 but higher than the timing-matched CC1. Dissection timing and diet move IOP about as much as flight does.

## Part 2 · Can a model tell flight from ground?

The simplest test of whether a model finds the spaceflight signal. Each task is flight vs one or more ground groups, from one set of assays.

**How models are scored**
- ROC-AUC on pooled out-of-fold predictions (0.5 = chance). Tasks with n ≥ 30 use repeated stratified 5-fold; smaller ones use leave-one-out.
- Baselines impute and scale *inside* each fold. `knn-impute + logistic` is the reference notebook's preprocessing.
- **Leakage check.** The phenotype tasks are refit on *which* values are missing only. If that beats chance, the missingness pattern itself gives the label away.
- **Permutation tests** (full mode) compare each AUC with AUCs after shuffling the labels.


```python
ALL_GROUND = ["GC", "Viv", "CC1", "CC2"]
CLASSIFICATION_TASKS = {  # name: (ground groups, assays)
    "Tonometry: F vs GC": (["GC"], ["tonometry"]),
    "Tonometry: F vs CC1": (["CC1"], ["tonometry"]),
    "Tonometry: F vs all ground": (ALL_GROUND, ["tonometry"]),
    "RNA-seq: F vs GC": (["GC"], ["rnaseq"]),
    "Proteomics: F vs GC": (["GC"], ["protein"]),
    "Phenotypes: F vs GC": (["GC"], list(pheno)),
    "Phenotypes: F vs all ground": (ALL_GROUND, list(pheno)),
}


def flight_task(ground, assays):
    """X, y for flight vs `ground`, using mice that have any of `assays`."""
    sub = data.subset(["F", *ground], assays)
    return sub[[c for a in assays for c in data.assays[a]]], sub["spaceflight"]


def cv_for(y):
    if len(y) < 30:
        return LeaveOneOut()
    return RepeatedStratifiedKFold(n_splits=5, n_repeats=N_REPEATS, random_state=0)


def classifiers():
    models = {TABPFN: tabpfn_classifier(fast=FAST)}
    if FULL:
        models["TabPFN-3.5-Fast"] = tabpfn_classifier(fast=True)
    return models | baseline_classifiers()


def run_classification():
    results, missingness = {}, {}
    for name, (ground, assays) in CLASSIFICATION_TASKS.items():
        t0 = time.time()
        X, y = flight_task(ground, assays)
        results[name] = evaluate_classifiers(classifiers(), X, y, cv_for(y))
        if name.startswith("Phenotypes"):
            missingness[name] = evaluate_classifiers(
                {f"{TABPFN} on X.isna()": tabpfn_classifier(fast=FAST),
                 "logistic on X.isna()": baseline_classifiers()["logistic regression"]},
                X.isna().astype(float), y, cv_for(y),
            )
        print(f"  {name}: n={len(y)} ({int(y.sum())} flight), {X.shape[1]} features, "
              f"{report.fmt_seconds(time.time() - t0)}", flush=True)
    return results, missingness


clf_results, missingness = cache("part2_classification", run_classification,
                                 fast=FAST, full=FULL, n_repeats=N_REPEATS)
auc = pd.DataFrame({task: r.groupby("model", sort=False)["roc_auc"].mean() for task, r in clf_results.items()})
auc.T.round(2).rename_axis(index="ROC-AUC (mean over CV repeats)")
```


    tabpfn-v3.5-20260909.safetensors: reconstructing file:   0%|          |  0.00B /  876MB            



    tabpfn-v3.5-20260909.safetensors: downloading bytes:           |  0.00B            



    config.json:   0%|          | 0.00/36.0 [00:00<?, ?B/s]



    tabpfn-v3.5-fast-20260909.safetensors: reconstructing file:   0%|          |  0.00B /  334MB            



    tabpfn-v3.5-fast-20260909.safetensors: downloading bytes:           |  0.00B            



    config.json:   0%|          | 0.00/36.0 [00:00<?, ?B/s]


      Tonometry: F vs GC: n=40 (20 flight), 8 features, 78s
      Tonometry: F vs CC1: n=40 (20 flight), 8 features, 68s
      Tonometry: F vs all ground: n=100 (20 flight), 8 features, 71s
      RNA-seq: F vs GC: n=16 (8 flight), 1000 features, 28s
      Proteomics: F vs GC: n=12 (6 flight), 1000 features, 21s
      Phenotypes: F vs GC: n=40 (20 flight), 35 features, 1.6 min
      Phenotypes: F vs all ground: n=100 (20 flight), 35 features, 1.6 min
    part2_classification: computed in 7.6 min






  <div id="df-02163377-cff7-47da-8d04-7d662a67556f" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>model</th>
      <th>TabPFN-3.5</th>
      <th>TabPFN-3.5-Fast</th>
      <th>chance</th>
      <th>logistic regression</th>
      <th>random forest</th>
      <th>knn-impute + logistic</th>
    </tr>
    <tr>
      <th>ROC-AUC (mean over CV repeats)</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Tonometry: F vs GC</th>
      <td>0.89</td>
      <td>0.89</td>
      <td>0.5</td>
      <td>0.89</td>
      <td>0.86</td>
      <td>0.87</td>
    </tr>
    <tr>
      <th>Tonometry: F vs CC1</th>
      <td>0.81</td>
      <td>0.79</td>
      <td>0.5</td>
      <td>0.75</td>
      <td>0.83</td>
      <td>0.78</td>
    </tr>
    <tr>
      <th>Tonometry: F vs all ground</th>
      <td>0.75</td>
      <td>0.76</td>
      <td>0.5</td>
      <td>0.70</td>
      <td>0.72</td>
      <td>0.70</td>
    </tr>
    <tr>
      <th>RNA-seq: F vs GC</th>
      <td>1.00</td>
      <td>1.00</td>
      <td>0.5</td>
      <td>1.00</td>
      <td>1.00</td>
      <td>1.00</td>
    </tr>
    <tr>
      <th>Proteomics: F vs GC</th>
      <td>1.00</td>
      <td>1.00</td>
      <td>0.5</td>
      <td>1.00</td>
      <td>0.74</td>
      <td>1.00</td>
    </tr>
    <tr>
      <th>Phenotypes: F vs GC</th>
      <td>0.94</td>
      <td>0.95</td>
      <td>0.5</td>
      <td>0.97</td>
      <td>0.92</td>
      <td>0.99</td>
    </tr>
    <tr>
      <th>Phenotypes: F vs all ground</th>
      <td>0.90</td>
      <td>0.90</td>
      <td>0.5</td>
      <td>0.88</td>
      <td>0.89</td>
      <td>0.83</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-02163377-cff7-47da-8d04-7d662a67556f')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-02163377-cff7-47da-8d04-7d662a67556f button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-02163377-cff7-47da-8d04-7d662a67556f');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>





```python
plotting.plot_model_comparison(
    {k.removeprefix("Tonometry: "): v for k, v in clf_results.items() if k.startswith("Tonometry")},
    "roc_auc", reference=0.5, xlim=(0, 1), title="Tonometry only: ROC-AUC (mean ± SD over CV repeats)",
);
plotting.plot_model_comparison(
    {**{k.removeprefix("Phenotypes: "): v for k, v in clf_results.items() if k.startswith("Phenotypes")},
     **{f"{k.removeprefix('Phenotypes: ')}: missingness only": v for k, v in missingness.items()}},
    "roc_auc", reference=0.5, xlim=(0, 1),
    title="All phenotype assays with their gaps, and the missingness-only leakage check: ROC-AUC",
);
```


    
![png](notebook_files/notebook_15_0.png)
    



    
![png](notebook_files/notebook_15_1.png)
    


**Permutation tests.** p = 0.01 is the smallest value 100 shuffles can give, so read it as p ≤ 0.01. The shuffled-label AUCs centre near 0.4, not 0.5: a known small-sample artifact of pooled cross-validated AUC (holding out a fold tilts the training set towards the other class). The test stays valid because the null goes through the same procedure.


```python
PERMUTATION_TASKS = ["Tonometry: F vs GC", "Tonometry: F vs CC1", "RNA-seq: F vs GC", "Phenotypes: F vs GC"]


def run_permutations():
    rows, nulls = [], {}
    for name in PERMUTATION_TASKS:
        X, y = flight_task(*CLASSIFICATION_TASKS[name])
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        observed, null, p = permutation_test(tabpfn_classifier(fast=FAST), X, y, cv, n_permutations=N_PERMUTATIONS)
        nulls[name] = null
        rows.append({"task": name, "n": len(y), "AUC": observed, "null mean": null.mean(),
                     "null 95th pct": np.quantile(null, 0.95), "p": p})
    return pd.DataFrame(rows).set_index("task"), nulls


if N_PERMUTATIONS:
    perm, nulls = cache("part2_permutations", run_permutations, fast=FAST, n_permutations=N_PERMUTATIONS)
    display(perm.round(3))
    report.permutation_figure(perm, nulls, TABPFN);
else:
    print("Skipped in quick mode (N_PERMUTATIONS = 0). Full run: p ≤ 0.01 on all four tasks.")
```

    part2_permutations: computed in 16.8 min




  <div id="df-286d46f1-fc42-498e-a3d6-4d6a159a1ae2" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>n</th>
      <th>AUC</th>
      <th>null mean</th>
      <th>null 95th pct</th>
      <th>p</th>
    </tr>
    <tr>
      <th>task</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Tonometry: F vs GC</th>
      <td>40</td>
      <td>0.860</td>
      <td>0.417</td>
      <td>0.613</td>
      <td>0.01</td>
    </tr>
    <tr>
      <th>Tonometry: F vs CC1</th>
      <td>40</td>
      <td>0.838</td>
      <td>0.421</td>
      <td>0.633</td>
      <td>0.01</td>
    </tr>
    <tr>
      <th>RNA-seq: F vs GC</th>
      <td>16</td>
      <td>1.000</td>
      <td>0.367</td>
      <td>0.690</td>
      <td>0.01</td>
    </tr>
    <tr>
      <th>Phenotypes: F vs GC</th>
      <td>40</td>
      <td>0.925</td>
      <td>0.401</td>
      <td>0.630</td>
      <td>0.01</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-286d46f1-fc42-498e-a3d6-4d6a159a1ae2')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-286d46f1-fc42-498e-a3d6-4d6a159a1ae2 button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-286d46f1-fc42-498e-a3d6-4d6a159a1ae2');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>




    
![png](notebook_files/notebook_17_2.png)
    


### Takeaways (full run)

- **Every task beats chance** (permutation p ≤ 0.01).
- **TabPFN-3.5 is competitive, not dominant.** It ties logistic regression on tonometry F vs GC (AUC 0.89), is best on F vs all ground (0.75 vs 0.70-0.72) and trails random forest on F vs CC1 (0.81 vs 0.83). Most gaps are ≤ 0.05, about the CV noise at n = 40.
- **Omics can't rank models.** RNA-seq (n=16) and proteomics (n=12) separate F from GC perfectly for almost every model; OSD-255 reports ~600 differentially expressed genes.
- **Missingness:** no leakage for F vs GC. For F vs all ground, which assays exist alone gives AUC 0.61, so part of the 0.90 there comes from the gaps.
- **TabPFN-3.5-Fast** stayed within 0.02 AUC of the base model at 2-3× the speed.

## Part 3 · Can it predict an unmeasured phenotype?

This is the twin's job: given an animal's **condition** (`group`) and what was measured on it, predict the **distribution** of a phenotype that wasn't. Every mouse has tonometry, so the inputs are the group (one-hot) plus IOP, and the targets are one readout per histology or imaging assay.

1. **Accuracy.** Leave-one-out R² against a plain group-mean predictor and standard regressors. R² ≤ 0 means no better than predicting the overall mean.
2. **Calibration.** Do TabPFN's 80% predictive intervals contain ~80% of held-out mice?
3. **What-if.** Keep the animal, switch its condition from GC to F, see how the prediction moves. An illustration of the twin interface, not a causal estimate.


```python
GROUP_COLS = [f"group_{g}" for g in GROUPS]
IOP_COLS = data.assays["tonometry"]


def twin_features(df):
    """Condition (one-hot over all five groups) + intra-ocular pressure."""
    return pd.concat([pd.get_dummies(df["group"], prefix="group", dtype=float), df[IOP_COLS]], axis=1)


def target_data(col):
    sub = data.df[data.df[col].notna()]
    return twin_features(sub), sub[col]


def run_phenotypes():
    group_mean = make_pipeline(ColumnTransformer([("group", "passthrough", GROUP_COLS)]), LinearRegression())
    scores, intervals = {}, {}
    for name, col in TARGETS.items():
        X, y = target_data(col)
        # one leave-one-out pass gives TabPFN's point predictions (mean) and its 80% intervals
        q = oof_quantiles(tabpfn_regressor(fast=FAST), X, y, LeaveOneOut(), quantiles=(0.1, 0.5, 0.9))
        q["group"] = groups[q.index]
        q["inside"] = q["y"].between(q["q0.1"], q["q0.9"])
        intervals[name] = q
        tabpfn = pd.DataFrame([{"model": TABPFN, "repeat": 0, "r2": r2_score(y, q["mean"]),
                                "mae": mean_absolute_error(y, q["mean"])}])
        others = evaluate_regressors({"group mean": group_mean} | baseline_regressors(), X, y, LeaveOneOut())
        scores[name] = pd.concat([tabpfn, others], ignore_index=True)
        print(f"  {name}: n={len(y)}", flush=True)
    return scores, intervals


reg_scores, intervals = cache("part3_phenotypes", run_phenotypes, fast=FAST)
r2 = pd.DataFrame({t: s.set_index("model")["r2"] for t, s in reg_scores.items()})
r2.loc["n mice"] = [len(intervals[t]) for t in r2.columns]
r2.round(2).rename_axis(index="leave-one-out R²")
```

      TUNEL+ cell density: n=23
      4-HNE+ cell density: n=23
      Retina thickness (microCT): n=12
      PNA+ cone density: n=10
      PECAM-1 intensity: n=11
    part3_phenotypes: computed in 88s






  <div id="df-5b76db65-a7a2-4462-8239-2741a6bdda02" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>TUNEL+ cell density</th>
      <th>4-HNE+ cell density</th>
      <th>Retina thickness (microCT)</th>
      <th>PNA+ cone density</th>
      <th>PECAM-1 intensity</th>
    </tr>
    <tr>
      <th>leave-one-out R²</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>TabPFN-3.5</th>
      <td>0.73</td>
      <td>0.63</td>
      <td>-0.13</td>
      <td>0.04</td>
      <td>-0.39</td>
    </tr>
    <tr>
      <th>group mean</th>
      <td>0.84</td>
      <td>0.68</td>
      <td>0.22</td>
      <td>0.27</td>
      <td>0.19</td>
    </tr>
    <tr>
      <th>dummy (mean)</th>
      <td>-0.09</td>
      <td>-0.09</td>
      <td>-0.19</td>
      <td>-0.23</td>
      <td>-0.21</td>
    </tr>
    <tr>
      <th>ridge</th>
      <td>0.76</td>
      <td>0.62</td>
      <td>-0.22</td>
      <td>-1.77</td>
      <td>-0.22</td>
    </tr>
    <tr>
      <th>random forest</th>
      <td>0.77</td>
      <td>0.68</td>
      <td>-0.06</td>
      <td>-0.34</td>
      <td>-0.20</td>
    </tr>
    <tr>
      <th>n mice</th>
      <td>23.00</td>
      <td>23.00</td>
      <td>12.00</td>
      <td>10.00</td>
      <td>11.00</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-5b76db65-a7a2-4462-8239-2741a6bdda02')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-5b76db65-a7a2-4462-8239-2741a6bdda02 button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-5b76db65-a7a2-4462-8239-2741a6bdda02');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>





```python
plotting.plot_model_comparison(reg_scores, "r2", reference=0, xlim=(-1, 1),
                               title="Leave-one-out R² by target (◂ = below -1, labelled with the value)");
```


    
![png](notebook_files/notebook_21_0.png)
    



```python
coverage = pd.DataFrame({name: {"n": len(q), "inside 80% interval": q["inside"].mean()}
                         for name, q in intervals.items()}).T
print(f"Pooled coverage of the 80% intervals: {pd.concat(intervals.values())['inside'].mean():.2f} (target 0.80)")
report.interval_figure(intervals, TABPFN);
coverage.round(2)
```

    Pooled coverage of the 80% intervals: 0.76 (target 0.80)






  <div id="df-d58f082f-011a-46d3-ad7b-e5ac74676ee6" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>n</th>
      <th>inside 80% interval</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>TUNEL+ cell density</th>
      <td>23.0</td>
      <td>0.83</td>
    </tr>
    <tr>
      <th>4-HNE+ cell density</th>
      <td>23.0</td>
      <td>0.74</td>
    </tr>
    <tr>
      <th>Retina thickness (microCT)</th>
      <td>12.0</td>
      <td>0.67</td>
    </tr>
    <tr>
      <th>PNA+ cone density</th>
      <td>10.0</td>
      <td>0.80</td>
    </tr>
    <tr>
      <th>PECAM-1 intensity</th>
      <td>11.0</td>
      <td>0.73</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-d58f082f-011a-46d3-ad7b-e5ac74676ee6')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-d58f082f-011a-46d3-ad7b-e5ac74676ee6 button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-d58f082f-011a-46d3-ad7b-e5ac74676ee6');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>





    
![png](notebook_files/notebook_22_2.png)
    



```python
WHAT_IF_TARGET = "TUNEL+ cell density"
X_train, y_train = target_data(TARGETS[WHAT_IF_TARGET])
twin = tabpfn_regressor(fast=FAST).fit(X_train, y_train)


def predict_as(group):
    relabelled = data.df.assign(group=pd.Categorical([group] * len(data.df), categories=GROUPS))
    return pd.Series(twin.predict(twin_features(relabelled), output_type="median"), index=data.df.index)


shift = predict_as("F") - predict_as("GC")
train_groups = groups[y_train.index]
observed_gap = y_train[train_groups == "F"].mean() - y_train[train_groups == "GC"].mean()
print(f"Measured F - GC difference in {WHAT_IF_TARGET}: {observed_gap:.1f}; "
      f"twin's average predicted switch: {shift.mean():.1f}")
report.what_if_figure(shift, groups, observed_gap, WHAT_IF_TARGET);
```

    Measured F - GC difference in TUNEL+ cell density: 73.1; twin's average predicted switch: 53.9



    
![png](notebook_files/notebook_23_1.png)
    


**Control: RNA-seq → TUNEL on the 12 mice with both.** RNA-seq separates F from GC perfectly (Part 2), and TUNEL differs strongly between them, so a model could score well just by recognising the group from the genes. Genes add information only if a model clearly beats predicting TUNEL from the F/GC label alone.


```python
both = data.df[data.df[data.genes].notna().all(axis=1) & data.df["Density_tunel"].notna()]


def run_rnaseq_tunel():
    X, y = both[data.genes], both["Density_tunel"]
    genes = evaluate_regressors({TABPFN: tabpfn_regressor(fast=FAST)} | baseline_regressors(), X, y, LeaveOneOut())
    label = evaluate_regressors({"control: F/GC label only": LinearRegression()},
                                pd.get_dummies(both["group"].astype(str), dtype=float), y, LeaveOneOut())
    return pd.concat([genes, label], ignore_index=True)


rnaseq_tunel = cache("part3_rnaseq_tunel", run_rnaseq_tunel, fast=FAST)
print("n =", len(both), "|", both["group"].value_counts()[lambda s: s > 0].to_dict())
rnaseq_tunel.set_index("model")[["r2", "mae"]].round(2)
```

    part3_rnaseq_tunel: computed in 28s
    n = 12 | {'F': 6, 'GC': 6}






  <div id="df-3543fc36-a693-4425-a251-1bcc3c0c9973" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>r2</th>
      <th>mae</th>
    </tr>
    <tr>
      <th>model</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>TabPFN-3.5</th>
      <td>0.76</td>
      <td>18.11</td>
    </tr>
    <tr>
      <th>dummy (mean)</th>
      <td>-0.19</td>
      <td>39.85</td>
    </tr>
    <tr>
      <th>ridge</th>
      <td>0.21</td>
      <td>29.59</td>
    </tr>
    <tr>
      <th>random forest</th>
      <td>0.44</td>
      <td>26.49</td>
    </tr>
    <tr>
      <th>control: F/GC label only</th>
      <td>0.73</td>
      <td>19.02</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-3543fc36-a693-4425-a251-1bcc3c0c9973')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-3543fc36-a693-4425-a251-1bcc3c0c9973 button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-3543fc36-a693-4425-a251-1bcc3c0c9973');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>




### Takeaways (full run)

- **The group mean is the model to beat, and nothing beats it.** It has the best R² on every target (TUNEL 0.84, 4-HNE 0.68, microCT 0.22, PNA 0.27, PECAM 0.19). TabPFN is close on the two n=23 targets (0.73, 0.63) and below zero on the n=10-12 ones. IOP adds nothing beyond the group label.
- **The intervals are roughly calibrated**: pooled coverage 0.76 (target 0.80), slightly narrow on the smallest targets. Usable uncertainty from a few dozen animals is the most twin-relevant result here.
- **The what-if shrinks the effect**: switching GC → F raises predicted TUNEL density by about 54, less than the measured gap of 73. Expected with 12 training animals. The spread across mice comes only from IOP and is not biology.
- **RNA-seq → TUNEL is mostly group identity**: TabPFN reaches R² 0.76 (ridge 0.21, RF 0.44), but the F/GC label alone gives 0.73.

## Part 4 · Imputation: is the current step sound?

The reference pipeline imputes the sparse table with KNN, trains a generator (GAN, CVAE next) on it, then trains the twin. Imputation quality caps everything downstream.

- **4a** re-runs the reference notebook's own imputation check and finds a labelling bug.
- **4b** hides whole assays from held-out mice and scores how well each method recovers them.
- **4c** checks the *distribution* of imputed values against measured ones, the check to run before using any imputed table.
- **4d** imputes a whole RNA-seq profile from the group and phenotypes.

### 4a. The reference pipeline labels its KNN output with shifted columns

Cells 43-45 and 49 of the reference notebook build the KNN input as `[phenotypes, genes, proteins]` but label the output in `[genes, proteins, phenotypes]` order, so every label is shifted by 36 columns. Its check hides the RNA-seq of F11 and GC11, re-imputes it, and reports Spearman ρ = −0.032 and −0.010. Re-running it exactly:


```python
merged_order = data.genes + data.proteins + data.phenotype_columns  # the notebook's column order
scaled = pd.DataFrame(MinMaxScaler().fit_transform(data.df[merged_order]), index=data.df.index, columns=merged_order)
knn = KNNImputer(n_neighbors=2, weights="distance")
imp_phys = pd.DataFrame(knn.fit_transform(scaled[data.phenotype_columns]), index=scaled.index,
                        columns=data.phenotype_columns)
omics = scaled[data.genes + data.proteins].copy()
omics.loc[["F11", "GC11"]] = np.nan
arr = knn.fit_transform(pd.concat([imp_phys, omics], axis=1))  # columns: [phenotypes, genes, proteins]
as_notebook = pd.DataFrame(arr, index=scaled.index, columns=merged_order)
correct = pd.DataFrame(arr, index=scaled.index, columns=data.phenotype_columns + data.genes + data.proteins)
pd.DataFrame({
    "notebook's labels": [spearmanr(scaled.loc[m, data.genes], as_notebook.loc[m, data.genes])[0] for m in ["F11", "GC11"]],
    "correct labels": [spearmanr(scaled.loc[m, data.genes], correct.loc[m, data.genes])[0] for m in ["F11", "GC11"]],
}, index=["F11", "GC11"]).round(3).rename_axis(index="Spearman ρ, real vs imputed")
```





  <div id="df-aac240d7-c27d-4219-94ce-3cb2160d372c" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>notebook's labels</th>
      <th>correct labels</th>
    </tr>
    <tr>
      <th>Spearman ρ, real vs imputed</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>F11</th>
      <td>-0.032</td>
      <td>0.084</td>
    </tr>
    <tr>
      <th>GC11</th>
      <td>-0.010</td>
      <td>0.196</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-aac240d7-c27d-4219-94ce-3cb2160d372c')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-aac240d7-c27d-4219-94ce-3cb2160d372c button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-aac240d7-c27d-4219-94ce-3cb2160d372c');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>




The notebook's labels reproduce its −0.032 and −0.010 exactly; correct labels give +0.08 and +0.20. **The reported check measures the bug, not the imputer.** The same shift is in the imputed table written for the GAN (`imp_df_knn.csv`), where even *measured* values move:


```python
gene = data.genes[100]
pd.DataFrame({"measured (scaled)": scaled.loc[["F15", "GC15"], gene],
              "same cell, notebook-labelled table": as_notebook.loc[["F15", "GC15"], gene]}).round(4)
```





  <div id="df-1f79ae51-911e-440b-b105-63b2177c693e" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>measured (scaled)</th>
      <th>same cell, notebook-labelled table</th>
    </tr>
    <tr>
      <th>Source Name</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>F15</th>
      <td>0.6269</td>
      <td>0.7131</td>
    </tr>
    <tr>
      <th>GC15</th>
      <td>1.0000</td>
      <td>0.6165</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-1f79ae51-911e-440b-b105-63b2177c693e')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-1f79ae51-911e-440b-b105-63b2177c693e button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-1f79ae51-911e-440b-b105-63b2177c693e');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>




### 4b. Recovering hidden assays

RR-9 is missing by whole assays, so that is what is hidden: for each assay, the mice that have it are split into 5 folds and each fold's whole block is masked and re-imputed. The table is the group label plus every phenotype column.

- **NRMSE**: error in SDs of the column. About 1.0 = filling with the column mean.
- **Spearman ρ**: does the imputer put the hidden mice in the right order?

Methods: column mean, group mean, KNN as in the reference notebook (no group label), KNN with the group label, sklearn `IterativeImputer`, and TabPFN column-wise (one regressor per column, trained on the mice where it is measured, other columns' gaps left in).


```python
X_pheno = pd.concat([pd.get_dummies(groups, prefix="group", dtype=float), data.df[pheno_cols]], axis=1)
blocks = {a: pheno[a] for a in ["tunel", "hne", "microct", "pna", "pecam"]}
TABPFN_FILL = f"{TABPFN} column-wise"


def hidden_cols(masked, rows):
    return [c for c in pheno_cols if masked.loc[rows, c].isna().any()]


def run_block_masking():
    methods = {
        TABPFN_FILL: lambda M, rows: tabpfn_columnwise_impute(M, columns=hidden_cols(M, rows), fast=FAST),
        "column mean": lambda M, rows: mean_impute(M),
        "group mean": lambda M, rows: group_mean_impute(M, groups),
        "KNN (reference notebook)": lambda M, rows: M.assign(**knn_impute(M[pheno_cols])),
        "KNN + group label": lambda M, rows: knn_impute(M),
        "IterativeImputer": lambda M, rows: iterative_impute(M),
    }
    if OFFICIAL_IMPUTER:
        methods["TabPFN official imputer (1 perm)"] = lambda M, rows: tabpfn_unsupervised_impute(M, rows)
    return block_masking_benchmark(X_pheno, blocks, methods)


cells = cache("part4_block_masking", run_block_masking, fast=FAST, official=OFFICIAL_IMPUTER)
folds = nrmse_by_fold(cells, X_pheno)
nrmse = folds.groupby(["method", "block"], sort=False)["nrmse"].mean().unstack().round(2)
rho = rank_agreement(cells).pivot(index="method", columns="block", values="spearman").reindex(
    index=nrmse.index, columns=nrmse.columns).round(2)
display(nrmse.rename_axis(columns="NRMSE (lower is better)"))
rho.rename_axis(columns="Spearman ρ (higher is better)")
```

    part4_block_masking: computed in 4.9 min




  <div id="df-b3615266-848a-4328-a8fd-651e8cd74cea" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>NRMSE (lower is better)</th>
      <th>tunel</th>
      <th>hne</th>
      <th>microct</th>
      <th>pna</th>
      <th>pecam</th>
    </tr>
    <tr>
      <th>method</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>TabPFN-3.5 column-wise</th>
      <td>0.90</td>
      <td>0.87</td>
      <td>1.06</td>
      <td>1.06</td>
      <td>0.89</td>
    </tr>
    <tr>
      <th>column mean</th>
      <td>1.02</td>
      <td>0.97</td>
      <td>0.99</td>
      <td>1.07</td>
      <td>0.81</td>
    </tr>
    <tr>
      <th>group mean</th>
      <td>0.80</td>
      <td>0.76</td>
      <td>1.01</td>
      <td>0.92</td>
      <td>0.77</td>
    </tr>
    <tr>
      <th>KNN (reference notebook)</th>
      <td>1.06</td>
      <td>1.01</td>
      <td>1.30</td>
      <td>1.07</td>
      <td>0.76</td>
    </tr>
    <tr>
      <th>KNN + group label</th>
      <td>0.84</td>
      <td>0.88</td>
      <td>1.04</td>
      <td>1.04</td>
      <td>0.61</td>
    </tr>
    <tr>
      <th>IterativeImputer</th>
      <td>1.24</td>
      <td>1.10</td>
      <td>3.87</td>
      <td>1.07</td>
      <td>1.08</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-b3615266-848a-4328-a8fd-651e8cd74cea')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-b3615266-848a-4328-a8fd-651e8cd74cea button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-b3615266-848a-4328-a8fd-651e8cd74cea');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>







  <div id="df-bb03c8ee-62e4-45e0-bdcf-50cbc27f6934" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>Spearman ρ (higher is better)</th>
      <th>tunel</th>
      <th>hne</th>
      <th>microct</th>
      <th>pna</th>
      <th>pecam</th>
    </tr>
    <tr>
      <th>method</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>TabPFN-3.5 column-wise</th>
      <td>0.45</td>
      <td>0.37</td>
      <td>-0.08</td>
      <td>-0.00</td>
      <td>0.13</td>
    </tr>
    <tr>
      <th>column mean</th>
      <td>-0.41</td>
      <td>-0.30</td>
      <td>-0.35</td>
      <td>-0.64</td>
      <td>-0.38</td>
    </tr>
    <tr>
      <th>group mean</th>
      <td>0.47</td>
      <td>0.51</td>
      <td>0.12</td>
      <td>-0.04</td>
      <td>0.42</td>
    </tr>
    <tr>
      <th>KNN (reference notebook)</th>
      <td>0.09</td>
      <td>0.20</td>
      <td>-0.28</td>
      <td>0.09</td>
      <td>0.37</td>
    </tr>
    <tr>
      <th>KNN + group label</th>
      <td>0.47</td>
      <td>0.49</td>
      <td>0.25</td>
      <td>0.15</td>
      <td>0.54</td>
    </tr>
    <tr>
      <th>IterativeImputer</th>
      <td>-0.05</td>
      <td>0.32</td>
      <td>0.09</td>
      <td>0.15</td>
      <td>-0.25</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-bb03c8ee-62e4-45e0-bdcf-50cbc27f6934')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-bb03c8ee-62e4-45e0-bdcf-50cbc27f6934 button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-bb03c8ee-62e4-45e0-bdcf-50cbc27f6934');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>





```python
plotting.plot_model_comparison(
    {b: folds[folds["block"] == b].rename(columns={"method": "model", "fold": "repeat"}) for b in blocks},
    "nrmse", reference=1.0, xlim=(0, 2),
    title="Recovering hidden assays: NRMSE (mean ± SD over folds; dashed = column-mean level)",
);
report.true_vs_imputed_figure(cells, "Density_tunel", {
    "group mean": plotting.BASELINE, "KNN (reference notebook)": plotting.BASELINE, TABPFN_FILL: plotting.HIGHLIGHT,
});
```


    
![png](notebook_files/notebook_33_0.png)
    



    
![png](notebook_files/notebook_33_1.png)
    


### 4c. Do the imputed values look like real ones?

A good error score doesn't make an imputed table safe to train on. Before using one, check the **distribution** of the imputed values against the measured values. Here the whole 100-mouse phenotype table is filled four ways: the reference KNN, group means, TabPFN column-wise (each gap gets TabPFN's mean prediction) and **TabPFN multiple imputation** (each gap gets `N_DRAWS` random draws from TabPFN's predictive distribution). Multiple imputation is run twice: drawing from the whole predictive distribution, and from its central 95% (`MI_CENTRAL`), for the reason the check below shows.

RR-9 is missing by group, so imputed and measured values should match **within a group**, not overall. The checks, per column (all but the first use only groups that have measurements):

- **extrapolated**: share of the filled cells that sit in a group where that assay was never measured (e.g. any CC1 histology). Whatever the method, those values are invented.
- **shift**: imputed values minus their group's measured mean, in SDs. 0 = no bias.
- **spread**: how variable the imputed values are within a group, relative to measured mice. 1 = realistic; near 0 = the imputer treats a guess as a certainty, so anything trained on the table sees a falsely tight group.
- **outside range**: share of imputed values outside the measured min-max. A new real mouse lands outside the range of n measured mice 2/(n+1) of the time (8-18% here), so realistic draws should too; the **expected** column gives that rate.
- **furthest**: how far the most extreme imputed value lies beyond the measured range, in SDs. Large values are impossible mice.


```python
MI_FILL = f"{TABPFN} multiple imputation"
IMPUTER_COLORS = {
    "KNN (reference notebook)": plotting.BASELINE,
    "group mean": "#1baf7a",
    TABPFN_FILL: plotting.HIGHLIGHT,
    MI_FILL: plotting.SECONDARY,
}


MI_ALL_DRAWS = f"{MI_FILL}, whole distribution"


def run_full_imputation():
    raw = data.df[pheno_cols]

    def mi(central):
        return [d[pheno_cols] for d in tabpfn_multiple_impute(X_pheno, n_draws=N_DRAWS, fast=FAST, central=central)]

    return {  # method: list of completed tables (several for multiple imputation)
        "KNN (reference notebook)": [knn_impute(raw)],
        "group mean": [group_mean_impute(raw, groups)],
        TABPFN_FILL: [tabpfn_columnwise_impute(X_pheno, fast=FAST)[pheno_cols]],
        MI_FILL: mi(MI_CENTRAL),
        MI_ALL_DRAWS: mi(None),
    }


completed = cache("part4_full_imputation", run_full_imputation, fast=FAST, n_draws=N_DRAWS, central=MI_CENTRAL)
raw = data.df[pheno_cols]
diag = pd.concat({m: imputation_diagnostics(raw, tables, groups) for m, tables in completed.items()}, names=["method"])
weights = diag["n_imputed"] * (1 - diag["extrapolated"])  # cells in groups with measurements
by_method = diag.assign(w=weights).groupby("method", sort=False)
summary = pd.DataFrame({
    "median |shift| (SD)": by_method["shift"].apply(lambda v: v.abs().median()),
    "median spread": by_method["spread"].median(),
    "outside range": (diag["outside_range"] * weights).groupby("method", sort=False).sum() / by_method["w"].sum(),
    "expected": (diag["outside_expected"] * weights).groupby("method", sort=False).sum() / by_method["w"].sum(),
    "furthest (SD)": by_method["furthest"].max(),
})
extrapolated = (diag.loc[TABPFN_FILL, "extrapolated"] * diag.loc[TABPFN_FILL, "n_imputed"]).sum() / diag.loc[
    TABPFN_FILL, "n_imputed"].sum()
print(f"{diag.loc[TABPFN_FILL, 'n_imputed'].sum()} cells filled in {len(diag.loc[TABPFN_FILL])} columns; "
      f"{extrapolated:.0%} of them are in groups where that assay was never measured.")
summary.round(2)
```

    part4_full_imputation: computed in 5.3 min
    2275 cells filled in 27 columns; 43% of them are in groups where that assay was never measured.






  <div id="df-5c53fe08-4c57-4fd8-b5b5-cf04700601fa" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>median |shift| (SD)</th>
      <th>median spread</th>
      <th>outside range</th>
      <th>expected</th>
      <th>furthest (SD)</th>
    </tr>
    <tr>
      <th>method</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>KNN (reference notebook)</th>
      <td>0.13</td>
      <td>0.69</td>
      <td>0.00</td>
      <td>0.13</td>
      <td>0.00</td>
    </tr>
    <tr>
      <th>group mean</th>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.13</td>
      <td>0.00</td>
    </tr>
    <tr>
      <th>TabPFN-3.5 column-wise</th>
      <td>0.14</td>
      <td>0.23</td>
      <td>0.00</td>
      <td>0.13</td>
      <td>0.14</td>
    </tr>
    <tr>
      <th>TabPFN-3.5 multiple imputation</th>
      <td>0.05</td>
      <td>1.13</td>
      <td>0.07</td>
      <td>0.13</td>
      <td>3.70</td>
    </tr>
    <tr>
      <th>TabPFN-3.5 multiple imputation, whole distribution</th>
      <td>0.11</td>
      <td>1.99</td>
      <td>0.12</td>
      <td>0.13</td>
      <td>137.94</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-5c53fe08-4c57-4fd8-b5b5-cf04700601fa')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-5c53fe08-4c57-4fd8-b5b5-cf04700601fa button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-5c53fe08-4c57-4fd8-b5b5-cf04700601fa');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>





```python
report.imputed_values_figure(
    raw, {m: completed[m] for m in IMPUTER_COLORS}, groups,
    {name: TARGETS[name] for name in ["TUNEL+ cell density", "4-HNE+ cell density", "Retina thickness (microCT)"]},
    IMPUTER_COLORS,
);
for variant in [MI_ALL_DRAWS, MI_FILL]:
    report.draw_spread_figure(raw, completed[variant], completed[TABPFN_FILL][0], groups, "Density_tunel",
                              labels=(TABPFN_FILL, variant), colors=(plotting.HIGHLIGHT, plotting.SECONDARY));
```


    
![png](notebook_files/notebook_36_0.png)
    



    
![png](notebook_files/notebook_36_1.png)
    



    
![png](notebook_files/notebook_36_2.png)
    



```python
spread_by_target = diag["spread"].unstack("method").loc[list(TARGETS.values()), list(completed)]
display(spread_by_target.round(2).rename_axis(index="spread (1 = like measured mice)"))


def verdict(row):
    notes = []
    if row["median spread"] < 0.5:
        notes.append("far too narrow: guesses look like certainties")
    elif row["median spread"] < 0.8:
        notes.append("somewhat narrower than measured mice")
    elif row["median spread"] <= 1.25:
        notes.append("realistic spread")
    else:
        notes.append("wider than measured mice")
    if row["median |shift| (SD)"] > 0.25:
        notes.append(f"biased by ~{row['median |shift| (SD)']:.1f} SD")
    if row["outside range"] > 1.5 * row["expected"]:
        notes.append(f"{row['outside range']:.0%} of values outside the measured range (real mice: ~{row['expected']:.0%})")
    if row["furthest (SD)"] > 3:
        notes.append(f"some values {row['furthest (SD)']:.0f} SD beyond anything measured")
    return "; ".join(notes)


for method, row in summary.iterrows():
    print(f"{method:>58}: {verdict(row)}")
```



  <div id="df-a40489b2-658b-4fd2-bf14-c766db7eb3f8" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>method</th>
      <th>KNN (reference notebook)</th>
      <th>group mean</th>
      <th>TabPFN-3.5 column-wise</th>
      <th>TabPFN-3.5 multiple imputation</th>
      <th>TabPFN-3.5 multiple imputation, whole distribution</th>
    </tr>
    <tr>
      <th>spread (1 = like measured mice)</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Density_tunel</th>
      <td>1.73</td>
      <td>0.0</td>
      <td>0.49</td>
      <td>1.58</td>
      <td>1.94</td>
    </tr>
    <tr>
      <th>dentotal_hne</th>
      <td>1.37</td>
      <td>0.0</td>
      <td>0.90</td>
      <td>1.23</td>
      <td>10.38</td>
    </tr>
    <tr>
      <th>Retina_microct</th>
      <td>0.74</td>
      <td>0.0</td>
      <td>0.41</td>
      <td>1.23</td>
      <td>2.36</td>
    </tr>
    <tr>
      <th>density_pna</th>
      <td>0.72</td>
      <td>0.0</td>
      <td>0.17</td>
      <td>1.25</td>
      <td>1.99</td>
    </tr>
    <tr>
      <th>Average_pecam</th>
      <td>0.63</td>
      <td>0.0</td>
      <td>0.23</td>
      <td>1.21</td>
      <td>3.07</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-a40489b2-658b-4fd2-bf14-c766db7eb3f8')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-a40489b2-658b-4fd2-bf14-c766db7eb3f8 button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-a40489b2-658b-4fd2-bf14-c766db7eb3f8');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>



                                      KNN (reference notebook): somewhat narrower than measured mice
                                                    group mean: far too narrow: guesses look like certainties
                                        TabPFN-3.5 column-wise: far too narrow: guesses look like certainties
                                TabPFN-3.5 multiple imputation: realistic spread; some values 4 SD beyond anything measured
            TabPFN-3.5 multiple imputation, whole distribution: wider than measured mice; some values 138 SD beyond anything measured


### 4d. Imputing a whole RNA-seq profile

Each RNA-seq mouse's profile is hidden in turn and re-imputed from its group and its phenotypes, scored by Spearman ρ between real and imputed profiles over the top `N_TOP_GENES` most variable genes. RNA-seq and proteomics were never measured on the same mice, so no imputer can do better than what group and phenotypes reveal.


```python
top_genes = data.df[data.genes].var().nlargest(N_TOP_GENES).index.tolist()
rna_mice = data.df.index[data.df[data.genes].notna().all(axis=1)]
predictors = pd.concat([pd.get_dummies(groups, prefix="group", dtype=float), data.df[data.phenotype_columns]], axis=1)
gene_scale = MinMaxScaler().fit(data.df.loc[rna_mice, top_genes])


def profile_rho(mouse, imputed):
    true = gene_scale.transform(data.df.loc[[mouse], top_genes])[0]
    return spearmanr(true, gene_scale.transform(imputed.to_frame().T[top_genes])[0])[0]


def run_rnaseq_profiles():
    gene_min, gene_range = data.df[top_genes].min(), data.df[top_genes].max() - data.df[top_genes].min()
    rows = []
    for mouse in rna_mice:
        others = rna_mice.drop(mouse)
        same = others[groups[others] == groups[mouse]]
        rows.append({"mouse": mouse, "method": "group mean",
                     "rho": profile_rho(mouse, data.df.loc[same, top_genes].mean())})
        masked = scaled[data.genes + data.proteins].copy()
        masked.loc[mouse] = np.nan
        knn_out = pd.DataFrame(knn.fit_transform(pd.concat([imp_phys, masked], axis=1)), index=scaled.index,
                               columns=data.phenotype_columns + data.genes + data.proteins)
        rows.append({"mouse": mouse, "method": "KNN (reference notebook, correct labels)",
                     "rho": profile_rho(mouse, knn_out.loc[mouse, top_genes] * gene_range + gene_min)})
        tabpfn_genes = pd.Series({g: tabpfn_regressor(fast=True).fit(predictors.loc[others], data.df.loc[others, g])
                                  .predict(predictors.loc[[mouse]])[0] for g in top_genes})
        rows.append({"mouse": mouse, "method": "TabPFN-3.5-Fast gene-wise", "rho": profile_rho(mouse, tabpfn_genes)})
    return pd.DataFrame(rows)


lomo = cache("part4_rnaseq_profiles", run_rnaseq_profiles, n_top_genes=N_TOP_GENES)
report.profile_rho_figure(lomo, N_TOP_GENES);
lomo.groupby("method", sort=False)["rho"].describe()[["mean", "std", "min", "max"]].round(2)
```

    part4_rnaseq_profiles: computed in 12.1 min






  <div id="df-3f61cebc-0d0f-4fb2-b655-f52fae646c5b" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>mean</th>
      <th>std</th>
      <th>min</th>
      <th>max</th>
    </tr>
    <tr>
      <th>method</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>group mean</th>
      <td>0.55</td>
      <td>0.22</td>
      <td>0.04</td>
      <td>0.83</td>
    </tr>
    <tr>
      <th>KNN (reference notebook, correct labels)</th>
      <td>0.33</td>
      <td>0.27</td>
      <td>-0.25</td>
      <td>0.79</td>
    </tr>
    <tr>
      <th>TabPFN-3.5-Fast gene-wise</th>
      <td>0.54</td>
      <td>0.24</td>
      <td>-0.05</td>
      <td>0.83</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-3f61cebc-0d0f-4fb2-b655-f52fae646c5b')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-3f61cebc-0d0f-4fb2-b655-f52fae646c5b button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-3f61cebc-0d0f-4fb2-b655-f52fae646c5b');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>





    
![png](notebook_files/notebook_39_2.png)
    


### Takeaways

From the full run (4a, 4b, 4d) and the checks above (4c):

- **Fix the reference pipeline first.** Its KNN output is labelled with columns shifted by 36 positions, both in the validation and in the table handed to the GAN.
- **The group label is most of the signal.** Group mean recovers hidden TUNEL and 4-HNE best (NRMSE 0.80 and 0.76); KNN *with* the group label is close behind and best on PECAM. The reference KNN, which leaves the group out, is at or above the column-mean level on four of five assays. On TUNEL and 4-HNE, TabPFN column-wise (0.90, 0.87) sits between them.
- **IterativeImputer is unsafe here** (NRMSE 3.9 on microCT). The tabpfn-extensions imputer with the Fast checkpoint put flight TUNEL values ~10× outside the measured range.
- **Single fills shrink the data.** A group-mean fill has zero spread within a group by construction, and TabPFN's mean prediction is far narrower than real mice (spread ≈ 0.2 in the quick run). Anything trained on such a table sees falsely tight groups.
- **TabPFN multiple imputation needs its tails cut.** Drawing from the whole predictive distribution produced impossible mice: negative cell densities and TUNEL values ~9× the largest measurement (quick run, Fast checkpoint). Drawing from the central 95% keeps a realistic spread (≈ 1.1); its most extreme value in a measured group is 4 SD beyond the measured range, against 116 SD when drawing from the whole distribution. This is what the distribution check is for: the error scores in 4b could not have shown it.
- **Invented values are the biggest risk.** 43% of all filled cells sit in groups that never had that assay (any CC1 histology, for example). Whatever the method, those values come from nothing; mask them (as Part 5 does) rather than treat them as data.
- **RNA-seq profiles:** group mean (ρ = 0.55) ≈ TabPFN-Fast gene-wise (0.54) > correctly labelled KNN (0.34).

## Part 5 · Does synthetic data add information?

Steps 1-2 of the reference pipeline: impute, then train a generator on the filled table. Here the generator is a **conditional VAE**, `p(phenotypes | group)`, and the question is whether TabPFN imputation, especially multiple imputation, gives a better generator than the reference KNN fill.

```text
real mice ─┬─▶ training mice ─▶ impute ─▶ CVAE ─▶ synthetic mice ─┐
           └─▶ held-out mice (never seen by the imputer or the CVAE) ─▶ score
```

- **Mask-aware CVAE**: measured cells get full weight in the loss, imputed cells half, and early stopping uses a validation split of the training mice.
- **No invented cells**: synthetic values for group × feature pairs that were never measured (e.g. TUNEL in CC1) are blanked.

**Scoring, on held-out real mice only** (cross-validation over mice, stratified by group)
1. **Distribution fit**: how well do a group's synthetic mice predict a *new* real mouse? CRPS in SD units (lower is better) and 80% interval coverage. The bar to clear is **resampling the real training mice**: a generator that can't beat it adds nothing.
2. **Train on synthetic, test on real**: TabPFN learns phenotype ~ group + IOP from each training set and predicts the held-out mice. This is the twin use case.


```python
mice_table = data.df[pheno_cols]
mice_groups = groups.astype(str).rename("group")
onehot = pd.get_dummies(mice_groups, prefix="group", dtype=float)
col_assay = {c: a for a, cols in data.assays.items() for c in cols}
MI_ARM = f"{TABPFN} multiple imputation (M={N_DRAWS})"
GENERATOR_COLORS = {"KNN fill (reference notebook)": plotting.BASELINE, MI_ARM: plotting.SECONDARY}


def with_group(X):
    return pd.concat([onehot.loc[X.index], X], axis=1)


IMPUTERS = {  # (training table, training groups) -> list of completed tables
    "KNN fill (reference notebook)": lambda X, g: [knn_impute(X)],
    "group-mean fill": lambda X, g: [group_mean_impute(X, g)],
    f"{TABPFN} mean fill": lambda X, g: [tabpfn_columnwise_impute(with_group(X), fast=FAST)[X.columns]],
    MI_ARM: lambda X, g: [d[X.columns] for d in
                          tabpfn_multiple_impute(with_group(X), n_draws=N_DRAWS, fast=FAST, central=MI_CENTRAL)],
}


def tstr_features(df):
    dummies = pd.get_dummies(pd.Categorical(df["group"].astype(str), categories=GROUPS), prefix="group", dtype=float)
    return pd.concat([dummies.set_axis(df.index), df[IOP_COLS]], axis=1)


def run_cvae():
    scores, tstr_rows, stops = [], [], []
    splits = StratifiedKFold(N_FOLDS, shuffle=True, random_state=0).split(mice_table, mice_groups)
    for fold, (tr_i, te_i) in enumerate(splits):
        t0 = time.time()
        tr, te = mice_table.index[tr_i], mice_table.index[te_i]
        X_tr, g_tr = mice_table.loc[tr], mice_groups[tr]
        real_tr, real_te = X_tr.assign(group=g_tr), mice_table.loc[te].assign(group=mice_groups[te])
        synthetic = {}
        for name, impute in IMPUTERS.items():
            draws = impute(X_tr, g_tr)
            cvae = TabularCVAE(random_state=fold).fit(
                pd.concat(draws), pd.concat([g_tr] * len(draws)), pd.concat([X_tr.notna()] * len(draws)))
            stops.append({"fold": fold, "imputer": name, "early-stopped at step": cvae.best_n_steps_})
            sampled = cvae.sample([g for g in GROUPS for _ in range(N_SYNTHETIC_PER_GROUP)], random_state=fold)
            synthetic[name] = mask_unmeasured(sampled, real_tr)
        for name, pool in {"real training mice (resampled)": real_tr, **synthetic}.items():
            scores.append(score_conditional_samples(pool, real_te, pheno_cols, mice_table.std())
                          .assign(fold=fold, source=name))
        train_sets = {"real training mice": real_tr, **{f"synthetic: {k}": v for k, v in synthetic.items()},
                      f"real + synthetic ({MI_ARM})": pd.concat([real_tr, synthetic[MI_ARM]])}
        for target, col in TARGETS.items():
            test = real_te[real_te[col].notna()]
            for name, train in train_sets.items():
                train = train[train[col].notna()]
                if test.empty or train.empty:
                    continue
                pred = tabpfn_regressor(fast=FAST).fit(tstr_features(train), train[col]).predict(tstr_features(test))
                tstr_rows.append(pd.DataFrame({"fold": fold, "target": target, "train_set": name,
                                               "y": test[col].to_numpy(), "pred": pred}))
        print(f"  fold {fold + 1}/{N_FOLDS}: {len(tr)} training mice, {len(te)} held out, "
              f"{report.fmt_seconds(time.time() - t0)}", flush=True)
    return {"scores": pd.concat(scores, ignore_index=True), "tstr": pd.concat(tstr_rows, ignore_index=True),
            "stops": pd.DataFrame(stops), "synthetic": synthetic, "real_tr": real_tr}


cvae_run = cache("part5_cvae", run_cvae, fast=FAST, n_folds=N_FOLDS, n_draws=N_DRAWS, central=MI_CENTRAL,
                 n_synthetic=N_SYNTHETIC_PER_GROUP)
scores = cvae_run["scores"].assign(assay=lambda s: s["column"].map(col_assay))
# score every source on the same values: resampled real mice can't score a feature that a fold's
# training split never measured in that group, so those values are dropped for everyone
n_sources = scores["source"].nunique()
scores = scores[scores.groupby(["fold", "mouse", "column"])["source"].transform("nunique") == n_sources]
fit = scores.groupby("source", sort=False).agg(CRPS=("crps", "mean"), coverage_80=("inside_80", "mean"),
                                               values_scored=("crps", "size"))
fit.round(3)
```

      fold 1/5: 80 training mice, 20 held out, 4.1 min
      fold 2/5: 80 training mice, 20 held out, 4.0 min
      fold 3/5: 80 training mice, 20 held out, 4.0 min
      fold 4/5: 80 training mice, 20 held out, 3.9 min
      fold 5/5: 80 training mice, 20 held out, 4.0 min
    part5_cvae: computed in 19.9 min






  <div id="df-068216c6-5789-4570-bcb8-f25923e52661" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>CRPS</th>
      <th>coverage_80</th>
      <th>values_scored</th>
    </tr>
    <tr>
      <th>source</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>real training mice (resampled)</th>
      <td>0.486</td>
      <td>0.660</td>
      <td>1189</td>
    </tr>
    <tr>
      <th>KNN fill (reference notebook)</th>
      <td>0.503</td>
      <td>0.764</td>
      <td>1189</td>
    </tr>
    <tr>
      <th>group-mean fill</th>
      <td>0.474</td>
      <td>0.781</td>
      <td>1189</td>
    </tr>
    <tr>
      <th>TabPFN-3.5 mean fill</th>
      <td>0.487</td>
      <td>0.775</td>
      <td>1189</td>
    </tr>
    <tr>
      <th>TabPFN-3.5 multiple imputation (M=10)</th>
      <td>0.471</td>
      <td>0.794</td>
      <td>1189</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-068216c6-5789-4570-bcb8-f25923e52661')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-068216c6-5789-4570-bcb8-f25923e52661 button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-068216c6-5789-4570-bcb8-f25923e52661');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>





```python
scores.pivot_table(index="source", columns="assay", values="crps", aggfunc="mean", sort=False).round(3).rename_axis(
    columns="CRPS by assay")
```





  <div id="df-41191730-d289-426b-9f9d-1d0290b2eeba" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>CRPS by assay</th>
      <th>tonometry</th>
      <th>tunel</th>
      <th>hne</th>
      <th>pecam</th>
      <th>microct</th>
      <th>pna</th>
    </tr>
    <tr>
      <th>source</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>real training mice (resampled)</th>
      <td>0.469</td>
      <td>0.445</td>
      <td>0.494</td>
      <td>0.501</td>
      <td>0.588</td>
      <td>0.645</td>
    </tr>
    <tr>
      <th>KNN fill (reference notebook)</th>
      <td>0.489</td>
      <td>0.513</td>
      <td>0.518</td>
      <td>0.521</td>
      <td>0.561</td>
      <td>0.543</td>
    </tr>
    <tr>
      <th>group-mean fill</th>
      <td>0.471</td>
      <td>0.410</td>
      <td>0.477</td>
      <td>0.441</td>
      <td>0.525</td>
      <td>0.576</td>
    </tr>
    <tr>
      <th>TabPFN-3.5 mean fill</th>
      <td>0.479</td>
      <td>0.446</td>
      <td>0.490</td>
      <td>0.532</td>
      <td>0.545</td>
      <td>0.567</td>
    </tr>
    <tr>
      <th>TabPFN-3.5 multiple imputation (M=10)</th>
      <td>0.464</td>
      <td>0.437</td>
      <td>0.475</td>
      <td>0.496</td>
      <td>0.523</td>
      <td>0.555</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-41191730-d289-426b-9f9d-1d0290b2eeba')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-41191730-d289-426b-9f9d-1d0290b2eeba button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-41191730-d289-426b-9f9d-1d0290b2eeba');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>





```python
tstr = cvae_run["tstr"]
tstr_r2 = tstr.groupby(["train_set", "target"], sort=False)[["y", "pred"]].apply(lambda g: r2_score(g["y"], g["pred"]))
tstr_r2 = tstr_r2.unstack()
tstr_r2["mean"] = tstr_r2.mean(axis=1)
tstr_r2.round(2).rename_axis(index=f"R² on held-out real mice ({TABPFN} trained on ...)")
```





  <div id="df-71b1523f-1329-4a82-ba7c-1a5e33d6f94c" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>target</th>
      <th>TUNEL+ cell density</th>
      <th>4-HNE+ cell density</th>
      <th>Retina thickness (microCT)</th>
      <th>PNA+ cone density</th>
      <th>PECAM-1 intensity</th>
      <th>mean</th>
    </tr>
    <tr>
      <th>R² on held-out real mice (TabPFN-3.5 trained on ...)</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>real training mice</th>
      <td>0.71</td>
      <td>0.50</td>
      <td>-0.05</td>
      <td>-0.09</td>
      <td>-0.21</td>
      <td>0.17</td>
    </tr>
    <tr>
      <th>synthetic: KNN fill (reference notebook)</th>
      <td>0.33</td>
      <td>0.30</td>
      <td>0.06</td>
      <td>-0.09</td>
      <td>0.13</td>
      <td>0.15</td>
    </tr>
    <tr>
      <th>synthetic: group-mean fill</th>
      <td>0.83</td>
      <td>0.64</td>
      <td>0.43</td>
      <td>0.08</td>
      <td>0.39</td>
      <td>0.47</td>
    </tr>
    <tr>
      <th>synthetic: TabPFN-3.5 mean fill</th>
      <td>0.73</td>
      <td>0.56</td>
      <td>0.21</td>
      <td>0.02</td>
      <td>-0.04</td>
      <td>0.29</td>
    </tr>
    <tr>
      <th>synthetic: TabPFN-3.5 multiple imputation (M=10)</th>
      <td>0.69</td>
      <td>0.47</td>
      <td>0.26</td>
      <td>-0.01</td>
      <td>0.14</td>
      <td>0.31</td>
    </tr>
    <tr>
      <th>real + synthetic (TabPFN-3.5 multiple imputation (M=10))</th>
      <td>0.69</td>
      <td>0.47</td>
      <td>0.27</td>
      <td>0.01</td>
      <td>0.13</td>
      <td>0.32</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-71b1523f-1329-4a82-ba7c-1a5e33d6f94c')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-71b1523f-1329-4a82-ba7c-1a5e33d6f94c button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-71b1523f-1329-4a82-ba7c-1a5e33d6f94c');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>





```python
report.synthetic_figure(mice_table, mice_groups, {k: cvae_run["synthetic"][k] for k in GENERATOR_COLORS},
                        ["Density_tunel", "dentotal_hne", "Avg_Right_tonometry"], GENERATOR_COLORS);

real_corr = mice_table.corr(method="spearman", min_periods=8)
pairs = real_corr.where(np.triu(np.ones(real_corr.shape, dtype=bool), k=1)).stack()
corr_err = {}
for name, syn in {"real training mice (last fold)": cvae_run["real_tr"], **cvae_run["synthetic"]}.items():
    syn_corr = syn[pheno_cols].corr(method="spearman", min_periods=8).stack()
    common = pairs.index.intersection(syn_corr.index)
    corr_err[name] = {"mean |Δρ| vs real correlations": (pairs[common] - syn_corr[common]).abs().mean(),
                      "feature pairs": len(common)}
pd.DataFrame(corr_err).T.round(3)
```





  <div id="df-28b4e9ee-b6b8-40fe-9eeb-a501e9d04886" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>mean |Δρ| vs real correlations</th>
      <th>feature pairs</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>real training mice (last fold)</th>
      <td>0.089</td>
      <td>415.0</td>
    </tr>
    <tr>
      <th>KNN fill (reference notebook)</th>
      <td>0.188</td>
      <td>415.0</td>
    </tr>
    <tr>
      <th>group-mean fill</th>
      <td>0.178</td>
      <td>415.0</td>
    </tr>
    <tr>
      <th>TabPFN-3.5 mean fill</th>
      <td>0.176</td>
      <td>415.0</td>
    </tr>
    <tr>
      <th>TabPFN-3.5 multiple imputation (M=10)</th>
      <td>0.183</td>
      <td>415.0</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-28b4e9ee-b6b8-40fe-9eeb-a501e9d04886')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-28b4e9ee-b6b8-40fe-9eeb-a501e9d04886 button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-28b4e9ee-b6b8-40fe-9eeb-a501e9d04886');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>





    
![png](notebook_files/notebook_45_1.png)
    


**Correlation structure** (table above): does the synthetic data keep the relationships between features? Each source's Spearman correlation matrix is compared with the real one (pairs measured together in at least 8 mice); lower is better.


```python
bar = fit.loc["real training mice (resampled)", "CRPS"]
generators = fit.drop(index="real training mice (resampled)")
best = generators["CRPS"].idxmin()
print(f"Bar to clear (resampled real mice): CRPS {bar:.3f}")
for name, row in generators.iterrows():
    change = (row["CRPS"] - bar) / bar
    print(f"{name:>45}: CRPS {row['CRPS']:.3f} ({change:+.0%} vs real mice), "
          f"80% coverage {row['coverage_80']:.2f}")
print(f"\nBest generator: {best}. "
      + ("It beats resampling the real mice." if generators.loc[best, "CRPS"] < bar
         else "No generator beats resampling the real mice: the synthetic mice add no information here."))
real_r2, mixed_r2 = tstr_r2.loc["real training mice", "mean"], tstr_r2.loc[f"real + synthetic ({MI_ARM})", "mean"]
print(f"Twin trained on real mice: mean R² {real_r2:.2f}; on real + synthetic: {mixed_r2:.2f}")
```

    Bar to clear (resampled real mice): CRPS 0.486
                    KNN fill (reference notebook): CRPS 0.503 (+3% vs real mice), 80% coverage 0.76
                                  group-mean fill: CRPS 0.474 (-3% vs real mice), 80% coverage 0.78
                             TabPFN-3.5 mean fill: CRPS 0.487 (+0% vs real mice), 80% coverage 0.78
            TabPFN-3.5 multiple imputation (M=10): CRPS 0.471 (-3% vs real mice), 80% coverage 0.79
    
    Best generator: TabPFN-3.5 multiple imputation (M=10). It beats resampling the real mice.
    Twin trained on real mice: mean R² 0.17; on real + synthetic: 0.32


### How to read Part 5

- A generator is only worth its complexity if its synthetic mice predict **new** real mice better than the real training mice do (lower CRPS than the first row), or if adding them improves the twin trained on real mice (the last row of the R² table).
- Coverage well below 0.80 means the synthetic mice are too similar to each other: the generator has memorised the training mice or the imputer has shrunk them (Part 4c).
- The verdict lines above are computed from this run. In quick mode (3 folds, 3 draws, the Fast checkpoint) treat them as a smoke test, and quote the full run.

## Summary for the subgroup

**1. Which model for the twin?** On RR-9 at this n, no model beats a per-group mean on point accuracy, and TabPFN-3.5 ties simple models on classification. Its advantage is **calibrated predictive distributions with no tuning** (80% intervals cover ~76%), which is what a twin needs to report uncertainty. It is a reasonable default twin model; any claim that it beats the group mean needs the group-label control from Part 3.

**2. Generate synthetic data first?** Only if a generator beats resampling the real mice on held-out mice (Part 5). Before that comparison means anything:

- fix the column shift in the reference pipeline's KNN output (Part 4a);
- give the imputer the group label, or use TabPFN multiple imputation with draws from the central 95% of each predictive distribution, so the filled table keeps a realistic spread without impossible values (Part 4c);
- mask or drop values for groups that never had an assay, since no imputer has information there (Part 4c).

**Limits.** n is 10-23 per phenotype, every ground control is confounded with dissection date or diet, and the ZO-1 data needs confirming. These limit what any model can show.

**Next steps.** Run Part 5 with the RNA-seq genes added (F/GC mice; notebook 05, `FEATURE_SET = "phenotypes+genes"`), compare against the AI4LS GAN on the same held-out scoring, and add the raw images (OSD-568/557) and RR-9 environmental telemetry.


```python
import importlib.metadata as md

print(f"mode {MODE} | {TABPFN} | device {device}")
print(" | ".join(f"{p} {md.version(p)}" for p in ["tabpfn", "tabpfn-extensions", "torch", "scikit-learn", "pandas"]))
```

    mode full | TabPFN-3.5 | device NVIDIA A100-SXM4-40GB
    tabpfn 9.2.0 | tabpfn-extensions 0.6.3 | torch 2.11.0+cu130 | scikit-learn 1.6.1 | pandas 2.2.3



```python
from google.colab import _message, files
import json, shutil

# Get the current notebook, including outputs, straight from the browser tab
nb = _message.blocking_request('get_ipynb')['ipynb']
with open('/content/notebook.ipynb', 'w') as f:
    json.dump(nb, f)

# Convert to Markdown and extract the images
!jupyter nbconvert --to markdown /content/notebook.ipynb

# Zip the .md file and its image folder together, then download
!cd /content && zip -rq notebook_export.zip notebook.md notebook_files
files.download('/content/notebook_export.zip')
```
