# Whole-genome unitig-based MIC prediction in *Escherichia coli*

This repository contains the Python scripts used for the unitig-based MIC prediction (UMP) analysis of 9,058 isolates, 26 antibiotics and 50,460 observed MICs, using the frozen five-fold MC isolate-out partitions. The analysis compares MC, a zero-unitig control and UMP, with subsequent conditional mean calibration (CCM-MC and CCM-UMP).

## Data and code availability

Code is provided under the [MIT licence](LICENSE). The reference inputs and frozen analysis outputs are available in the Zenodo dataset:

Mikawa, Y. G. (2026). *Unitig-based MIC prediction in Escherichia coli: Reproducibility data* (Version 1.0.0) [Dataset]. Zenodo. [https://doi.org/10.5281/zenodo.25773550](https://doi.org/10.5281/zenodo.25773550).

The dataset is distributed under CC BY 4.0, subject to applicable terms of its underlying source data. Download `UMP_Reproducibility_Data.zip` (2.32 GiB) from the DOI landing page. It contains the assembly accession inventory, MC inputs, final unitig kernel, genomic embeddings, MIC predictions, conditional mean calibration results, statistical analyses, verification records, a file-level SHA-256 manifest and a data README. Raw genome assemblies are not redistributed; the accession inventory supports retrieval from NCBI.

This repository contains source code, not the dataset, raw genomes, model inputs, individual predictions or manuscript documents.

## Environment

Python 3.12.10 was used for the original local analysis on Intel macOS. Use a Unix-like environment (the scripts use POSIX file locking). Install Python dependencies in a dedicated environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The direct Python dependencies are pinned in `requirements.txt` to the versions reported by the original analysis environment: NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0 and Matplotlib 3.11.2. This is not a complete transitive dependency lockfile. Different numerical libraries or hardware may produce small numerical differences, especially in the MC LSQR reproduction checks. Times New Roman is used for figures if installed, with serif fallbacks.

Genome downloading requires the NCBI Datasets command-line tool (default: `~/ncbi_tools/datasets`, or use the downloader's `--datasets` option; the batch recovery helper uses the default). The unitig kernel requires Fulgor v4.2.0 compiled at `~/ump_tools/fulgor_src/build/fulgor`, with micromamba at `~/ump_tools/bin/micromamba` and its environment at `~/ump_tools/fulgor_env`. Fulgor construction uses k=31, m=19, two threads and a 6 GiB RAM setting. NB01 checks at least 100 GB free and requires an adequate file-descriptor limit. Raw genome extraction, indexing and dumping are disk-intensive.

## Required reference inputs

The Zenodo archive preserves the project-relative directory structure. Extract it in a separate working copy of this repository to access the deposited results and regenerate figures. The deposited `UMP_Data_Manifest.json` records the SHA-256 checksum and byte size of every data file. For a fresh analysis, use a separate project copy containing the reference inputs and, if starting at NB02, the released NB01 kernel files. Do not overwrite or mix the frozen NB02–NB04 results with new runs.

The following reference inputs are included in the dataset at these locations; retain the archive names and internal members:

| Directory | Required file |
| --- | --- |
| `02_Data/01_Reference_Data/Genome_Assemblies/` | `UMP_NB01_Assembly_Inventory.csv` (ordered BioSample and assembly accession inventory) |
| `02_Data/01_Reference_Data/MC/` | `25_model_c_pathogen_kernel_candidate_components.zip` |
| `02_Data/01_Reference_Data/MC/` | `26_model_c_nested_pathogen_out_and_reference_model_outputs.zip` |
| `02_Data/01_Reference_Data/MC/` | `UMP_NB03_MC_Selected_Embeddings.zip` (original MC selected candidate embedding checkpoints) |

The MC archives supply the previously constructed Model3B and sequence kernels, observed log2 MICs, antibiotic embedding, and original MC prediction and fold information. The selected MC embedding archive is required for NB03 numerical reproduction; it includes the original candidate files whose checksums are recorded in the NB26 catalogue.

To start at NB02 rather than redownloading genomes and rebuilding the graph, use the frozen unitig kernel and its matching strain order and completion marker in `02_Data/02_Analysis_Data/UMP_NB01_Local/`: `UMP_NB01_Unitig_Kernel.npy`, `UMP_NB01_Strain_Order.csv` and `UMP_NB01_Kernel_Complete.json`. The code verifies their identities and checksums.

## Execution order

Run from the repository root. Scripts remain in their original relative directories. By default, the analysis scripts locate the project relative to their own file; NB01 and the download scripts use the genome assembly directory as their root. Outputs in the original analysis directory structure are written automatically.

### NB01 — Unitig kernel

With the accession inventory and NCBI Datasets in place, run:

```bash
python 02_Data/01_Reference_Data/Genome_Assemblies/UMP_Download_Reference_Assemblies.py
python 01_Notebooks/UMP_NB01_Local_Unitig_Kernel.py --self-test
python 01_Notebooks/UMP_NB01_Local_Unitig_Kernel.py --stage prepare
python 01_Notebooks/UMP_NB01_Local_Unitig_Kernel.py --stage index
python 01_Notebooks/UMP_NB01_Local_Unitig_Kernel.py --stage kernel
```

The two additional genome-download scripts are recovery utilities, not obligatory steps: `UMP_Continue_Download_Small_Groups.py` uses smaller NCBI request groups while preserving the original archive boundaries; `UMP_Recover_Failed_Batch.py --batch NUMBER` recovers a particular batch. Do not run competing download processes. The original pre-retry backup script is omitted.

The binary unitig matrix is represented using Fulgor color sets with their multiplicity retained; invariant unitigs are excluded. The centered, diagonal-normalized unitig kernel is calculated without materializing the full binary matrix.

### NB02 — Combined genomic kernel, embeddings and MIC prediction

```bash
python 01_Notebooks/UMP_NB02_Local_Spectral_Components.py
python 01_Notebooks/UMP_NB02_Local_Embeddings.py
python 01_Notebooks/UMP_NB02_Local_MIC_Prediction.py
python 01_Notebooks/UMP_NB02_Local_Dimension_Embeddings.py
for p in 64 128 512 1024; do
    python 01_Notebooks/UMP_NB02_Local_Dimension_Prediction.py --dimension "$p"
done
python 01_Notebooks/UMP_NB02_Local_Dimension_Selection.py
```

Retain 512 positive spectral components per genomic kernel, combine component coordinates with the square roots of the mixing weights, and retain p genomic coordinates. The zero-unitig control is the same construction at lambda=0; it is not identical to the frozen MC model after dimension reduction and refitting. The original MC comparator retains its frozen held-out predictions. Model settings are selected from inner validation only. The genomic coordinates incorporate the reference cohort's genomic data without using held-out MIC outcomes; the resulting evaluation is not an external validation on unseen genomes.

The original scripts retain the planning value `MIN_RMSE_GAIN = 0.02` in metadata. It is not a model-selection criterion.

### NB03 — Conditional mean calibration

```bash
python 01_Notebooks/UMP_NB03_Local_Inner_Predictions_Auto_Resume.py
python 01_Notebooks/UMP_NB03_Local_Conditional_Mean_Calibration.py
```

The auto-resume script imports the original inner-prediction script and the documented fold-4 replay helper. The original run reproduced frozen MC predictions directly in folds 1–3. The fold-4 fixed-iteration replay check (87 iterations) and fold-5 automatic numerical replay (82 iterations in the original execution) are verification only, against frozen predicted MICs, not observed outer evaluation MICs. Inner solver settings and frozen held-out predictions remain unchanged. The diagnostic script is retained for investigation, not an additional fitting step.

The calibration uses cross-fitted outer-training prediction pairs, with Gaussian conditional-mean bandwidth selection within that training set. These tuning scores are training-only; the cross-fits share inner training observations. No outer evaluation MIC is used for selecting or fitting the calibration.

### NB04 — Statistical analyses and figures

```bash
python 01_Notebooks/UMP_NB04_Local_Dimension_Contrast.py
python 01_Notebooks/UMP_NB04_Local_Antibiotic_Heterogeneity.py
python 01_Notebooks/UMP_NB04_Local_Outer_Fold_Performance.py
python 01_Notebooks/UMP_Figure_1.py
python 01_Notebooks/UMP_Figure_2.py
```

The scripts perform the paired isolate bootstrap for the contribution of unitig information, antibiotic-specific comparisons, overall heterogeneity testing, and fold-specific performance summaries. Figures are generated from the verified NB02 results; the CCM comparisons are in the NB03 calibration and NB04 fold-performance outputs.

## Reproducibility and checkpoint integrity

The published NB26 MC archive is a sanitized copy of the original archive. Three absolute checkpoint paths in `26_component_spectral_summary.csv` were replaced with filenames and the corresponding internal manifest checksum was updated. All other archive members were verified byte-for-byte unchanged. The original and public archive checksums, CSV checksums and manifest checksums are documented in `02_Data/01_Reference_Data/MC/UMP_MC_NB26_Public_Copy_Provenance.json`. The sanitized path metadata is not used by UMP.

The frozen UMP outputs retain their original release checksums and the original MC archive checksum. The sanitized NB26 archive has a different checksum; consequently, **do not mix the frozen NB02–NB04 output directories with fresh computations based on the sanitized NB26 archive**. For a new run, start NB02 in a clean working copy with the reference inputs and the verified NB01 release, then run NB03 and NB04 in sequence. The deposited results can be reviewed and figures regenerated from the frozen NB02 and NB03–NB04 outputs as appropriate without editing their provenance. Never change the stored original checksums to make different releases appear identical.

The scripts contain built-in tests of the mathematical operations and validation of frozen inputs and recorded output checksums. Use `--self-test` on an analysis script to run its synthetic test where supported.

The public source copy changes only project path defaults and external-volume path checks; no numerical methods, hyperparameters, seeds, tolerance values, fold assignments or analysis settings have been changed. The source files retain their original filenames. As a consequence, script hashes differ where path strings were changed. Do not mix new NB03 checkpoints with old checkpoints bound to the original scripts or alter the frozen checksums to make them match. Reproduce in a separate clean project directory, or use the original verified outputs as immutable inputs where a downstream script explicitly supports them. For a new NB03 run use a fresh NB03 output directory. Other configuration and library version checks may also require fresh output directories. Keep the original local research release intact.

Source checks were performed on the supplied scripts (syntax checks and synthetic self-tests). The final data archive contains 260 data files verified against its file-level SHA-256 manifest, and the uploaded Zenodo archive's MD5 matched the original prepared upload. Text and NumPy-header audits found three checkpoint paths requiring sanitization; the corresponding public copy was prepared without modifying scientific data. The original full-cohort computation was performed locally. A fresh full-cohort rerun using the sanitized public code and data has not been independently verified.

### Source audit

All 21 supplied Python files parsed successfully. The 20 retained scripts also parsed after path sanitization. All 12 scripts that support `--self-test` passed before and after sanitization; the remaining eight retained scripts passed their `--help` invocation. The independent synthetic-test environment used NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 and Matplotlib 3.10.8. These versions describe this source audit, not the original full-cohort computation.
