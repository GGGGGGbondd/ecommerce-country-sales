# E-Commerce Group Project

The team's merged six-section report, annotated Python scripts, supplied data,
and analysis figures are organized in this repository. The repository name
`ecommerce-country-sales` reflects its original country-sales contribution; it
now contains the complete group package.

## Report and folders

- `report/GROUP_NO_GROUP_NAME.pdf`: the merged PDF supplied by the team, preserved unchanged.
- `report/GROUP_NO_GROUP_NAME.tex`: the master LaTeX file, with migrated file references.
- `report/sections/`: data preparation, customer distribution, country sales,
  products, time series, price/quantity analysis, and shared limitations.
- `code/`: analysis entry points; `code/cleaning/` contains cleaning and
  verification scripts, `code/customer/` contains the four customer
  scripts, and `code/product_modules/` contains product helper modules.
- `data/raw/`: original source files from the group package.
- `data/cleaned/`: `08ecomm_cleaned.csv` and `Global_Superstore_cleaned.csv`.
- `data/cleaning_artifacts/`: supplied cleaning summaries, audits, verification
  records, and the existing Global Superstore returns extract.
- `outputs/customer/`, `outputs/country_sales/`, `outputs/product/`,
  `outputs/time/`, and `outputs/price_quantity/`: the corresponding results.
- `presentation/`: reserved for the team's final slides.

The raw file `data/raw/Global Superstore.csv` has a CSV extension but contains an
Excel XLS workbook. The Superstore cleaning and verification scripts use `xlrd`
to read it. Do not load this raw file with `pd.read_csv`.

## Python setup and analysis

Python 3.12 is recommended. From the repository root, install dependencies:

```text
python -m pip install -r requirements.txt
```

Run each contribution from the repository root:

```text
python "code/customer/dataProcessing(1).py"
python "code/customer/dataProcessing(2).py"
python "code/customer/chartVisualization(1).py"
python "code/customer/chartVisualization(2).py"
python code/country_sales_analysis.py
python -m unittest discover -s code -p "test_*.py" -v
python code/product_analysis.py
python code/time_analysis.py
python code/price_quantity.py
```

The customer processing scripts write `outputs/customer/tables/data1.csv` and
`data2.csv`. Their visualization scripts display plots interactively; the
team-supplied chart exports are stored in `outputs/customer/figures/`.
Close each displayed plot to continue to the next one.
Other analysis scripts save figures and tables under their own `outputs/` folder.
Re-running analyses can overwrite their corresponding output files. The figures
initially committed here are the team's supplied exports, not substituted reruns.

## Reproduce cleaning

Use separate output folders to prevent similarly named audit files from
 overwriting each other:

```text
python code/cleaning/clean_ecomm.py --input data/raw/08ecomm.csv --output outputs/cleaning/08ecomm
python code/cleaning/verify_ecomm.py --input data/raw/08ecomm.csv --output outputs/cleaning/08ecomm
python code/cleaning/clean_superstore.py --input "data/raw/Global Superstore.csv" --output outputs/cleaning/global_superstore
python code/cleaning/verify_superstore.py --input "data/raw/Global Superstore.csv" --output outputs/cleaning/global_superstore
```

Cleaning outputs are not automatically copied into the shared cleaned-data
folder. Review them before replacing analysis inputs.

## Build the report

Use XeLaTeX with a TeX distribution containing `fontspec` and `xeCJK`.
Run twice from the `report/` directory:

```text
xelatex GROUP_NO_GROUP_NAME.tex
xelatex GROUP_NO_GROUP_NAME.tex
```

Keep `report/sections/` and `outputs/` with the master source: they contain its
chapter files and figure dependencies. The supplied report PDF is preserved
byte for byte; only file references in its editable sources were adapted.

## Migration notes and review items

- The two cleaned CSVs are byte-identical to the original country-sales inputs;
  filenames were unified with the merged group package. No duplicate copies
  are kept under the old `dataset_a_...` or `dataset_b_...` names.
- Python input/output paths and LaTeX references were adapted to this layout.
  The team's calculations, chart contents, and report wording were retained.
- Known source issue, retained for team review: `code/customer/dataProcessing(1).py`
  uses `.str.upper` rather than `.str.upper()` for `CountryUnspecified`. Its
  supplied summary includes `Unspecified` with 4 country/customer memberships.
  Correcting that call removes this row (37 labels become 36); the team should
  reconcile its code, table, figure, and narrative together before final submission.
- The Global Superstore customer pie code constructs `top_10_others`, but plots
  `top_10`. Its Pareto curve is normalized over the displayed top 40. These
  source behaviors have not been changed during file migration and should be
  considered when reviewing that section's titles and interpretation.
- Successful execution and file reconciliation do not establish the correctness
  of every analytical statement in the combined report.

`FINAL_MANIFEST.txt` lists SHA-256 hashes of the committed deliverables. Caches,
temporary logs, ZIP archives, and LaTeX build files are excluded by `.gitignore`.
