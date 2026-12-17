# Reproduction scope

| Command (from the checkout root) | Input requirements |
|---|---|
| `python scripts/verify_results.py` | Python standard library and bundled evidence |
| `python scripts/reproduce.py verify` | Python standard library and bundled evidence |
| `python scripts/reproduce.py all` | NumPy and bundled frozen predictions and diagnostics |
| `python scripts/plot_results.py` | Matplotlib and bundled evidence |
| `python scripts/reproduce.py data` | Network or access to the original public archive |
| `python scripts/reproduce.py official` | Official processed data matching the pinned SHA-256 manifest |

A checkout or editable installation is required because the archived scientific data are intentionally kept outside the importable package. The optional official raw-image statistical refit is separate from cached replay. The full extended upstream DINO feature generation is not included. Replay settings are in `config/reproduction.toml`; the original known core environment is recorded in `config/environment-lock.txt`.

The core dependency was pinned to NumPy 2.4.4 for consistency with the original benchmark. A complete transitive dependency lock requires resolving the Python package registry. Registry requests timed out during packaging, so no unverified `uv.lock` is shipped; generate it with `uv lock` when online. The compatibility requirement files in `config/` mirror the project dependency groups.

## Layout-change validation

All seven cached stages passed their archived reference comparisons on Python 3.12.16 / NumPy 2.3.5. All seven evidence regression tests, default notebook cells and overview plotting also passed. The report and 35 original scientific input/result files were checked byte-for-byte against the previous submission. The optional official raw-image refit was not rerun because raw images are not bundled.
