# NRSC510: Optic flow and population dynamics of avian LM during flight

> *"We must perceive in order to move, but we must also move in order to perceive."*
>
> — James J. Gibson, *The Ecological Approach to Visual Perception* (1979)

A course project for NRSC 510 (neural data science). We recorded single units
with Neuropixels from the lentiformis mesencephali (LM) of a zebra finch while it
flew back and forth through a motion-capture arena, with optic-flow stimuli shown
around it. The analysis asks how the LM population's activity unfolds over the
course of a flight.

- **Data:** five datasets in one Dataverse collection,
  **https://demo.borealisdata.ca/dataverse/nrsc510a_2026_ziruihuang**
  (see [Getting the data](#getting-the-data)).
- **Code:** this repository, licensed under GPL-3.0-or-later.

## Contents

- [Quick start](#quick-start)
- [Getting the data](#getting-the-data)
- [Software and versions](#software-and-versions)
- [Repository layout](#repository-layout)
- [Checking your results](#checking-your-results)
- [Recording](#recording)
- [Pipeline](#pipeline)
- [Known issues](#known-issues)
- [Licence](#licence)

## Quick start

Each script runs in about 10 seconds and needs about 3 GB of RAM.
The project was developed and tested on Linux.
The commands below also work on macOS and in Windows PowerShell,
except where a separate version is given.

### Step 1 — Install uv

This project uses **[uv](https://docs.astral.sh/uv/)** to manage Python and
its dependencies. Install it by following the
[uv installation guide](https://docs.astral.sh/uv/getting-started/installation/),
then check that it works:

```bash
uv --version
```

### Step 2 — Get the code

```bash
git clone https://github.com/byte-me-hash/NRSC510.git
cd NRSC510
uv sync        # installs Python ≥3.13 and the pinned package versions from uv.lock
```

### Step 3 — Get the data and put it in the right place

The data are **not in this repository**. They are in four Dataverse datasets,
plus a README dataset (see [Dataverse datasets](#dataverse-datasets)).
**Only dataset 1, Curated Input Data, is needed to run the code.** Datasets 2
and 3 hold the published outputs, for comparison.

1. On each dataset's page, choose **Access Dataset → Download ZIP → Original
   Format**. The *original format* matters: otherwise Dataverse converts the
   `.csv` and `.tsv` files to `.tab`, and the code won't find them.
2. Unzip **Curated Input Data in the folder that contains `NRSC510/`**, not
   inside it. Its download already contains the `flightlab/data/...` folders.
   If your system unzips into a new folder (for example `dataverse_files/`),
   move `flightlab/` out so it sits next to `NRSC510/`.
3. *(Optional, for comparison.)* Intermediate and Figures have no folders
   inside them. Create `intermediate/` and `figures/` next to `NRSC510/` and
   unzip each dataset's files into its folder.

You should end up with this folder structure. The code relies on it, because
`src/setup.py` reads the data from `../flightlab/data/`:

```
your_folder/               ← any folder name works
├── NRSC510/               ← this repository (step 2)
├── flightlab/
│   └── data/              ← dataset 1, input data (read by the code, never written)
│       ├── neuropixel/
│       └── optitrack/
├── intermediate/          ← dataset 2 files (optional); re-created by step 5
├── figures/               ← dataset 3 files (optional); re-created by step 5
└── README.txt             ← the Dataverse README (optional, from the README dataset)
```

To check it, open `flightlab/data/` in your file manager (Finder, File
Explorer). It should contain exactly two folders, `neuropixel` and
`optitrack`. Or, from inside `NRSC510/` in a terminal, run `ls ../flightlab/data`
on macOS, Linux or PowerShell.

If you keep the data somewhere else, either copy it into place or link to it.
To link, run these from inside `NRSC510/`:

```bash
# macOS / Linux
mkdir -p ../flightlab
ln -s /path/to/your/data ../flightlab/data
```

```powershell
# Windows (PowerShell; needs Developer Mode or an administrator terminal)
New-Item -ItemType Directory -Force ..\flightlab
New-Item -ItemType SymbolicLink -Path ..\flightlab\data -Target C:\path\to\your\data
```

### Step 4 — Run an analysis

```bash
cd src
uv run ipython --matplotlib
In [1]: %run pca_avg.py          # or PCA.py, pca_2.py, pca_test.py, flight.py
```

Figures open in windows, and every variable stays available to inspect. Most
scripts don't call `plt.show()`, which is why they're run inside
`ipython --matplotlib`. On a machine without a display, set `MPLBACKEND` to
`Agg` so figures aren't opened:

```bash
MPLBACKEND=Agg uv run python pca_avg.py                # macOS / Linux
```

```powershell
$env:MPLBACKEND = "Agg"; uv run python pca_avg.py      # Windows PowerShell
```

### Step 5 — Reproduce the published outputs

From `src/`:

```bash
uv run python export_intermediate.py   # → ../../intermediate/
uv run python make_figures.py          # → ../../figures/
```

`export_intermediate.py` prints the check numbers listed in
[Checking your results](#checking-your-results). Both scripts write into the
`intermediate/` and `figures/` folders from step 3, replacing the downloaded
copies with identical ones. To keep the downloaded copies for comparison, give
another folder, for example `uv run python make_figures.py ../../figures_check`.

## Getting the data

Step 3 above covers downloading the data and arranging the folders. This
section describes the Dataverse datasets and lists exactly which files the
code reads.

### Dataverse datasets

The collection
https://demo.borealisdata.ca/dataverse/nrsc510a_2026_ziruihuang holds five
datasets: one called **README** holding the project's `README.txt`, and four
data datasets.

| Dataset | Contents |
|---|---|
| README | `README.txt` describing every dataset, replication steps and the licence |
| 1. Curated Input Data | spike-sorted, curated spikes, TTL sync and motion capture: the 5 files the code reads (`flightlab/data/`) |
| 2. Intermediate | preprocessed arrays (no folders) |
| 3. Figures | every figure, plus interactive 3-D versions (no folders) |
| 4. Course Submissions | proposal and presentations (no folders) |

### Data needed

The pipeline reads five files. They must sit at these paths inside
`flightlab/data/`, because the paths are hardcoded in `src/setup.py`.

```
neuropixel/2025.06.18.inflight.adjusted.TG894/
├── 2025.06.18_flight_g0_t0.exported.imec0.ap.csv     # TTL sync channel, 30 kHz
└── tg894_2025.06.18_flight_adj_2025.08.15_kilosort/
    ├── spike_times.npy                               # spike times, in 30 kHz samples
    ├── spike_clusters.npy                            # cluster ID of each spike
    └── cluster_info.tsv                              # Phy curation labels (good / mua / noise)
optitrack/tg894/
└── 2025.06.18_0ms_007.csv                            # bird position during the final TTL block
```

The OptiTrack CSV covers the **last TTL-delimited block**. The recording has
18 TTL edges marking the start and end of each of 9 blocks. This take runs from
the second-to-last edge (1912.2 s) to the last edge (2093.3 s), which is the
block `setup.py` selects with `slices[-1]`. The take and the block have the same
length: 181.16 s against 181.14 s.

### Not included

The data are **spike-sorted and curated**, not raw. The raw Neuropixels
voltage recording (`.ap.bin`, about 49 GB) that the spikes were sorted from is
not included. The analysis starts from the curated spikes, so the raw
recording isn't needed to reproduce it.

The full data folder also holds files that aren't used here:

- the rest of the Kilosort/Phy output;
- OptiTrack takes for the other 8 conditions;
- calibration recordings;
- stimulus logs;
- lab notes.

They're not included or required because the current analysis covers only the
0 m/s block. That analysis needs only the spike times, the curation labels, the
TTL edges that mark the block, and the bird's position during it. The other
OptiTrack takes come into play once other conditions are analysed.

## Software and versions

| Software | Version | Purpose | Link |
|---|---|---|---|
| Python | 3.13.15 | language | https://www.python.org |
| uv | 0.13.0 | environment and dependency management | https://docs.astral.sh/uv/ |
| NumPy | 2.5.4 | arrays, binning, tensors | https://numpy.org |
| SciPy | 1.18.1 | sparse matrices, subspace angles, peak finding | https://scipy.org |
| polars | 2.0.0 | reading the OptiTrack CSV and the Phy table | https://pola.rs |
| scikit-learn | 1.9.1 | Gaussian KDE, PCA | https://scikit-learn.org |
| Matplotlib | 3.11.2 | figures | https://matplotlib.org |
| IPython | 9.17.1 | interactive running of scripts | https://ipython.org |
| pandas | 3.1.0 | listed as a dependency, not currently imported | https://pandas.pydata.org |

`uv sync` installs exactly these versions, because they are pinned in
`uv.lock`. `pyproject.toml` gives only the minimum versions. The code was
developed and tested on Linux (aarch64).

Upstream tools produced the input data. They aren't needed to run this code:

- **SpikeGLX** recorded the Neuropixels data and exported the TTL channel.
- **Kilosort 4** did the spike sorting.
- **Phy** was used for manual curation.
- **OptiTrack Motive 1.23** recorded and exported the motion capture.

## Repository layout

```
NRSC510/
├── README.md         this file
├── LICENSE           GPL-3.0 licence text
├── TODO.org          working to-do list and open questions (Emacs org-mode)
├── pyproject.toml    project metadata and dependencies
├── uv.lock           exact pinned versions of every package
└── src/              all analysis code, described in "Pipeline" below
    ├── utils.py      loading, binning, edge detection, flight detection, KDE
    ├── plot.py       raster and matrix plotting helpers
    ├── setup.py      input data → flight-aligned spike tensor
    ├── preprocess.py smoothing and centring
    ├── PCA.py, pca_2.py, pca_avg.py, pca_test.py   PCA analyses
    ├── flight.py     OptiTrack z-position exploration
    ├── export_intermediate.py   saves the files in Dataverse dataset 2 (Intermediate)
    └── make_figures.py          saves the files in Dataverse dataset 3 (Figures)
```

The last two scripts write to `intermediate/` and `figures/` next to the
repository: the same folders that hold the downloaded comparison copies in
the folder structure of [step 3](#step-3--get-the-data-and-put-it-in-the-right-place).

**Why the outputs are kept outside `flightlab/`:** the separation protects
the input data. The code only ever **reads** from `flightlab/data/`, and only
ever **writes** to `intermediate/` and `figures/`. Re-running the analysis,
however many times, can therefore never overwrite or modify an original
recording. If an output looks wrong, delete `intermediate/` or `figures/` and
regenerate it from the untouched input data. The split also makes it clear which
files are original and which this project produced.


### Naming conventions in the code

Scripts are named after the stage they run. Variable names are built from
parts:

| Part | Meaning | Example |
|---|---|---|
| `st_` | spike times | `st_0ms_list` |
| `clu_` | cluster (unit) IDs | `clu_0ms_list` |
| `spk_` / `mat_` | spike matrix (neurons × time) | `mat_0ms` |
| `trj_` | flight trajectories, as start/stop times | `trj_0ms` |
| `periflight_` | aligned to flight start | `periflight_kde` |
| `_0ms` | from the 0 m/s condition | `spk_tensor_inflight_0ms` |
| `_ctr` / `_cct` / `_avg` | mean-centred / concatenated across flights / averaged across flights | `periflight_kde_ctr_cct` |
| `_tsr` / `_mat` / `_arr` / `_list` | 3-D tensor / 2-D matrix / 1-D array / Python list | `lod_tsr`, `var_mat` |

## Checking your results

A correct run reproduces these numbers. `export_intermediate.py` prints them,
and it also saves the arrays to `intermediate/` next to the repository.
Dataverse dataset 2 holds the same arrays as `.npy` files, so you can compare
them element by element. On the reference machine, both scripts reproduce
datasets 2 and 3 exactly, figures included, pixel for pixel.

| Check | Expected | Where |
|---|---|---|
| Good units | 80 | `len(cluinfo_g)` after `setup.py` |
| Flights detected | 28; the first runs 20.94–21.36 s | `trj_0ms` |
| Spike tensor | shape `(28, 80, 500)`, 41,261 spikes | `spk_tensor_inflight_0ms` |
| Smoothed tensor | shape `(28, 80, 400)`, sum ≈ 33172.88 | `periflight_kde` |
| Participation ratio | 12.80 | printed by `pca_2.py` |

For example, to check the spike tensor against the Dataverse copy:

```python
# in IPython, from src/
%run setup.py
import numpy as np
ref = np.load("../../intermediate/spk_tensor_inflight_0ms.npy")  # adjust the path
assert (spk_tensor_inflight_0ms == ref).all()
```

## Recording

- **Subject and session:** zebra finch TG894 (rigid body `tg900` in
  OptiTrack), 2025-06-18, free flight; one continuous Neuropixels recording of
  2112 s.
- **Units:** 542 Kilosort clusters, of which the 80 curated as `good` in Phy
  are used.
- **Neuropixels:** AP band at 30 kHz; `spike_times.npy` holds sample indices.
  The TTL channel (30 kHz) has 18 rising edges marking the start and end of 9
  stimulus blocks. Only block 9, the 0 m/s optic-flow condition (28 flights),
  is analysed.
- **OptiTrack:** 50 Hz, positions in metres; `z` is the arena's long axis,
  along which the bird flies.

Every file, its columns and its units are described in section 4 of the
Dataverse `README.txt`.

## Pipeline

All scripts are in `src/`. Each one imports the previous stage with
`from ... import *`, so running any analysis script reruns the whole pipeline
from the input files.

```
utils.py, plot.py         helpers (loading, binning, edge detection, KDE, plotting)
        │
setup.py                  input files → spk_tensor_inflight_0ms  (28 flights × 80 units × 500 ms)
        │
preprocess.py             Gaussian KDE smoothing, centring, trial averaging
        │
        ├── PCA.py        PCA per flight; participation ratio; subspace angles between flights
        ├── pca_2.py      PCA on concatenated flights; "trial overlaid" plot of every flight in the shared space
        ├── pca_avg.py    PCA on the flight-averaged population activity
        └── pca_test.py   2-D trajectory + cumulative scree plot on concatenated flights

flight.py                 explores the distribution of OptiTrack z positions (flight detection)

export_intermediate.py    runs setup.py + preprocess.py, saves the arrays in intermediate/
make_figures.py           runs every analysis script headless, saves every figure in figures/
```

Neither of the last two scripts changes the analysis scripts.
`make_figures.py` runs `pca_2.py` twice more, once with
`show_endpoints = False` and once with `show_trajectory = False`. Each time it
uses the camera angle that was chosen by hand for the published "Trial
overlaid" views.

### Aligning two clocks (`setup.py`)

The main difficulty is that the spikes and the bird's position are recorded on
different clocks, at 30 kHz and 50 Hz, and nothing marks when a flight happens.

1. **Spikes.** Load the Kilosort output, keep the 80 `good` units, and build a
   sparse neuron × sample matrix at 30 kHz.
2. **Blocks.** Find the 18 TTL rising edges and cut the matrix between
   consecutive edges. The last interval is block 9 (0 m/s). Within the block,
   4 samples where a unit fired twice in the same 30 kHz sample are clipped
   to 1.
3. **Flights.** In the OptiTrack trace, a flight is a complete pass of `z`
   through the middle of the arena (−0.4 m < z < 0.4 m). That gives **28
   flights**, each 0.40–0.58 s long (median 0.48 s).
4. **Shared time base.** The OptiTrack take and the TTL block are the same
   length, 181.16 s against 181.14 s. So the code assumes the take starts at the
   block's first TTL edge, and uses OptiTrack seconds directly as offsets into
   the spike train. Position is never resampled; only the flight start times
   are used.
5. **Windowing.** Spikes are aligned to each flight's start minus 50 ms. The
   window length is the shortest flight (0.40 s) plus 100 ms of padding. Each
   flight is binned at 1 ms and capped at 1 spike per bin, giving a
   **28 × 80 × 500** tensor.

### Smoothing (`preprocess.py`)

- Each single-trial spike train is smoothed with a Gaussian KDE (bandwidth
  20 ms), scaled so the result is in spikes.
- The padding is trimmed off (samples 50–450), leaving 400 ms that cover the
  middle of the arena on every flight.
- The script produces these variants:

| Variable | Shape | Description |
|---|---|---|
| `periflight_kde` | 28 × 80 × 400 | per flight |
| `periflight_kde_ctr` | 28 × 80 × 400 | each unit mean-centred within each flight |
| `periflight_kde_ctr_cct` | 80 × 11200 | centred, flights concatenated along time |
| `periflight_kde_avg` | 80 × 400 | averaged across flights |
| `pooled_kde` | 80 × 500 | KDE of the spike train pooled across flights |

### PCA analyses

- **Dimensionality:** cumulative explained variance, and the participation
  ratio `(Σλ)² / Σλ²`. On the concatenated, centred data the participation
  ratio is about 12.8 (out of 80 units).
- **Consistency across flights:** principal angles between each pair of
  flights' PC subspaces (`PCA.py`), and heatmaps of loadings across flights to
  see whether the same units dominate each PC.
- **Population trajectories:** 2-D and 3-D projections of activity over a
  flight, coloured by time.

The figures every script produces are in Dataverse dataset 3 (Figures),
one file per figure, named `<script>_<content>.png`. Regenerate them with
`make_figures.py` and compare. The two rotated "Trial overlaid" views are also
saved as `.pickle` files. These reopen as interactive 3-D figures that you can
rotate. Section 8 of the Dataverse `README.txt` explains how to load them.

## Known issues

- **Hardcoded to this session:** the data location, all file paths, and the
  choice of condition (`slices[-1]`, `0ms_007`) are hardcoded in `setup.py`.
  Analysing another condition means editing those lines.
- **`PCA.py`:** `pca_list` appends the same `PCA` object on every flight, so
  `pca_tsr` holds 28 references to the last fit. Use `trf_tsr`, `var_mat`,
  `lod_tsr` and `ptr_arr`, which are stored per flight.

## Licence

- **Code:** [GPL-3.0-or-later](LICENSE). `utils.make_time_neuron_matrix` is
  adapted from [Rastermap](https://github.com/MouseLand/rastermap) (Stringer &
  Pachitariu, MouseLand), which is also GPL-3.0.
- **Data:** distributed separately in the Dataverse datasets listed at
  the top, all under
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The
  justification is in the Dataverse `README.txt`. The GPL covers only the code
  in this repository.
