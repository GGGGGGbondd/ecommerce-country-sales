Group 10 - E-Commerce Data Analytics

Report: 10_Group10.pdf

Running the analysis
--------------------
Extract the ZIP and open a terminal in Group10, the folder containing
this README. Use Python 3.12 and install the dependencies:

    python -m pip install -r requirements.txt

The original 08ecomm CSV and Global Superstore workbook are in data/raw/.
The scripts below use the prepared tables in data/cleaned/. To recreate
those tables and their verification records from the original files, run:

    python parts/1/rebuild_data.py

Run the commands for the analysis you want to reproduce from the same
Group10 folder.

Customer distribution
    python "parts/3/dataProcessing(1).py"
    python "parts/3/dataProcessing(2).py"
    python "parts/3/chartVisualization(1).py"
    python "parts/3/chartVisualization(2).py"

Total sales by country
    python parts/2/country_sales_analysis.py
    Figures are in parts/2/figures/. Tables and validation results
    are in parts/2/outputs/.

Best-selling products
    python parts/4/code/product_analysis.py
    Figures are in parts/4/figures/.

Daily, weekly, and monthly sales
    python parts/5/Ecommerce_Group_Project/code/time_analysis.py
    Generated tables and figures are in
    parts/5/Ecommerce_Group_Project/outputs/time/.

Pricing, margins, and order baskets
    python parts/6/section6_analysis.py
    Tables are in parts/6/tables/. Figures are in parts/6/figures/.

Tests and report source
-----------------------
Run the country-sales tests with:

    python -m unittest discover -s parts/2 -p test_country_sales_analysis.py -v

To rebuild the included PDF, run this command twice with XeLaTeX:

    xelatex -jobname=10_Group10 report.tex
