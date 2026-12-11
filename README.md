# E-Commerce Data Analytics

Group 10 uses 08ecomm and Global Superstore to study customers, sales by country, best-selling products, sales over time, and the relationship between prices and quantities.

The [compiled report](report/GROUP_NO_GROUP_NAME.pdf) and its [LaTeX source](report/GROUP_NO_GROUP_NAME.tex) are in `report/`. The commands below use this repository's directory layout.

## Set up Python

Use Python 3.12. Open a terminal in the repository root, where `requirements.txt` is located, and run:

```text
python -m pip install -r requirements.txt
```

The analysis scripts use the two CSV files in `data/cleaned/`. The original files are in `data/raw/`, and cleaning summaries and verification results are in `data/cleaning_artifacts/`.

## Run the analyses

### Customer distribution

```text
python "code/customer/dataProcessing(1).py"
python "code/customer/dataProcessing(2).py"
python "code/customer/chartVisualization(1).py"
python "code/customer/chartVisualization(2).py"
```

The processing scripts write the tables to `outputs/customer/tables/`. Close each chart window to advance to the next chart. The supplied chart images are in `outputs/customer/figures/`.

### Country sales, products, time series, and pricing

```text
python code/country_sales_analysis.py
python code/product_analysis.py
python code/time_analysis.py
python code/price_quantity.py
```

Results are written to `outputs/country_sales/`, `outputs/product/`, `outputs/time/`, and `outputs/price_quantity/`, respectively.

## Reproduce data cleaning

`data/raw/Global Superstore.csv` is an Excel XLS workbook with a `.csv` extension. The cleaning and verification scripts read it with `xlrd`.

```text
python code/cleaning/clean_ecomm.py --input data/raw/08ecomm.csv --output outputs/cleaning/08ecomm
python code/cleaning/verify_ecomm.py --input data/raw/08ecomm.csv --output outputs/cleaning/08ecomm
python code/cleaning/clean_superstore.py --input "data/raw/Global Superstore.csv" --output outputs/cleaning/global_superstore
python code/cleaning/verify_superstore.py --input "data/raw/Global Superstore.csv" --output outputs/cleaning/global_superstore
```

These commands write to separate folders. The analysis scripts continue to use the packaged CSVs in `data/cleaned/`.

## Run the country-sales tests

```text
python -m unittest discover -s code -p "test_*.py" -v
```

## Rebuild the report

From `report/`, run `xelatex GROUP_NO_GROUP_NAME.tex` twice. Use a TeX installation with `fontspec` and `xeCJK`. The source refers to chapter files in `report/sections/` and graphics in `outputs/`.

## Notes on the archived results

- The 08ecomm customer script in this repository uses `.str.upper` without calling it when checking `CountryUnspecified`. The supplied customer table therefore includes `Unspecified` with four memberships.
- The Global Superstore customer pie chart uses the ten leading labels. Its cumulative curve uses the displayed 40 labels as its denominator.
- `FINAL_MANIFEST.txt` records SHA-256 checksums for the repository files.
