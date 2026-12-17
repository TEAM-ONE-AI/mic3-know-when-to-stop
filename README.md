# Know When to Stop

**Microscopy Hackathon 3 · Challenge 3.19 · Team One**

Estimate eutectic carbide area fraction from scanning electron microscopy (SEM) images and predict when an additional image is worth acquiring. The method combines statistical segmentation and frozen DINOv2 features with a learned, cost-aware acquisition rule.

[Read the two-page report](reports/report.pdf) · [Open the reproducibility notebook](notebooks/reproduce.ipynb)

## Main results

We evaluated 133 registered image groups across 12 physical regions of interest (ROIs) in three specimen states, holding out each state in turn. Every policy starts with a low-dwell backscattered-electron (BSE) image; the adaptive policy requests one additional view when its predicted error reduction exceeds the acquisition cost penalty.

| Policy | Relative acquisition cost | ROI-balanced MAE | Additional images |
|---|---:|---:|---:|
| Initial image only | 1.000× | 6.756 pp | 0 |
| Strict cost-matched random | 1.259× | 6.163 pp | 36 |
| **Adaptive acquisition** | **1.259×** | **5.717 pp** | **36** |

![Measurement accuracy, acquisition confusion matrix and magnitude of benefit](results/overview.png)

Adaptive acquisition lowers the ROI-balanced mean absolute error (MAE) by **15.4%** compared with the initial image, and **7.2%** compared with the strict cost-matched random control. All 36 acquired images were low-dwell secondary-electron (SE) views.

The model does not detect every beneficial acquisition, but the improvements it selects are larger:

| Decision | Number of cases | Mean potential error reduction |
|---|---:|---:|
| Acquired image improves accuracy | 21 | **+8.13 pp** |
| Acquired image worsens accuracy | 15 | −1.75 pp |
| Skipped image would improve accuracy | 44 | +2.65 pp |
| Skipped image would worsen accuracy | 53 | −2.45 pp |

When benefit must also exceed the acquisition cost penalty, 20 of the acquired images are beneficial enough, 16 are not, 30 skipped images would be beneficial enough and 67 would not. These are hindsight labels calculated after decisions are fixed.

The separate official-only statistical measurement obtains 3.41 pp MAE and 77.73% IoU on 12 regions. In the extended study, spatial disagreement and training-source support improve failure discrimination (AUC 0.661 → 0.794), but do not establish a reliable 5 pp stopping guarantee.

## Repository layout

```text
config/                  replay settings and environment requirements
data/                    dataset manifest, selection and frozen caches
docs/                    scientific methods and reproduction scope
notebooks/               interactive reproducibility notebook
reports/                 final two-page scientific report
results/                 archived scientific results and figures
scripts/                 reproduction, verification and plotting entry points
src/sem_acquisition/     measurement, acquisition, reliability and stopping code
tests/                   regression tests for results and replay comparisons
README.md                project overview and instructions
pyproject.toml           Python project dependencies and CLI entry points
```

The scientific inputs and archived results remain byte-for-byte identical to the earlier submission. Source imports and paths have been updated for the standard Python package layout.

## Start here: Jupyter notebook

The main entry point is [reproduce.ipynb](notebooks/reproduce.ipynb). The notebook explains the protocol, audits and visualises the archived results, and optionally runs the seven cached decision experiments.

After creating the Python environment below, install the notebook dependencies:

```bash
python -m pip install -e ".[notebook]"
python -m jupyterlab
```

Open `notebooks/reproduce.ipynb`. The default `MODE = "audit"` needs neither raw data nor a GPU. To rerun the cached decision studies, set `MODE = "reproduce"`, choose the prepared environment kernel, and use **Run All**. A new output directory is chosen for every run. The separate official segmentation experiment requires the organizer's image data.

## Quick audit (no dataset or GPU required)

```bash
python scripts/verify_results.py
```

This independently recomputes all 133 recorded case decisions from the frozen prediction and decision traces, checks both confusion matrices and signed gains, validates ROI-balanced errors and checks the matched-cost comparator from the archived strict-control audit. It also checks the official measurement summary. The quick audit requires only Python's standard library.

## Reproduce the experiments

See [reproduction scope and prerequisites](docs/reproduction.md) for the distinction between cached replay and raw-data refitting.

### 1. Environment

The original cached decision experiments were verified with Python 3.14.4 and NumPy 2.4.4. Set up an environment in the repository root:

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -e .
```

The cache replay uses CPU only. `config/environment-lock.txt` records the verified core versions rather than a complete transitive package freeze.

For uv users, run `uv sync` (or `uv sync --extra notebook` for Jupyter) from the root, and prefix commands with `uv run`. A generated `uv.lock` is not included because package-registry access was unavailable during packaging; run `uv lock` on an internet-connected machine to create it. The pinned NumPy version matches the original verified core environment.

### 2. Data

The frozen derived image predictions and uncertainty/support features are bundled for cached decision reproduction. Verify their hashes and the archived evidence before running:

```bash
python scripts/reproduce.py verify
```

The official-only measurement experiment uses the public HCCI SEM dataset. Its archive fingerprint and official 48-image selection are recorded in [the data guide](data/README.md), [source metadata](data/source.json) and [selection manifest](data/selection.csv). The raw images are not redistributed.

```bash
python scripts/reproduce.py data
```

This selectively downloads and prepares the official 12 reference regions. The optional official experiment validates the processed dataset against the stored SHA-256 manifest before fitting.

### 3. Run

```bash
python scripts/reproduce.py all
```

| Command | Experiment |
|---|---|
| `python scripts/reproduce.py acquisition` | Four cached stages: matched policy, direct benefit, continuous gain, strict control |
| `python scripts/reproduce.py reliability` | Three cached stages: spatial/perturbation, source support, decoupled stopping |
| `python scripts/reproduce.py official` | Refit the official statistical measurement and policy using downloaded raw data |
| `python scripts/verify_results.py` | Recompute the full acquisition confusion audit and headline results |
| `python scripts/plot_results.py` | Regenerate the main figure |

Outputs are written to `reproduced/` by default, leaving archived results unchanged. Use `--out another_directory` to repeat a run. Replayed JSON fields are compared with the bundled reference outputs using a relative and absolute tolerance of 2e-8 for cached decision stages, with timing excluded. The frozen acquisition-case CSV is checked exactly. The official raw-data route uses its original, separate numerical tolerances. The cached route does not regenerate the upstream DINO embeddings or segmentation fits.

## Run the regression tests

With the environment installed:

```bash
python -m unittest discover -s tests -v
```

The tests check the source manifest, the 133-case population, the two matrices, matched acquisition cost, error metrics and numerical comparison rules.

## Methods and limitations

See [docs/methods.md](docs/methods.md) for the model, held-specimen validation, matched controls, ROI balancing, metrics and scientific limitations. This is retrospective replay: no live instrument validation or calibrated 5 pp stopping guarantee is claimed.

**Data availability:** Bachmann, Stiefel, Müller and Mücklich, HCCI SEM dataset v1, [DOI 10.5281/zenodo.21931379](https://doi.org/10.5281/zenodo.21931379), CC BY 4.0. Selected crops and derived analyses are Team One modifications. DINOv2: Oquab et al., arXiv:2304.07193. The original starter license is preserved in [LICENSE](LICENSE); confirm licensing for new Team One contributions and branding before publication.
