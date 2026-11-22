from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "cleaned"
#read the data
df = pd.read_csv(DATA_DIR / 'Global_Superstore_cleaned.csv', encoding = 'utf-8')

#remove unnecessary variables
#convert the tags to Boolean values
df['CustomerIDMissing'] = df['CustomerIDMissing'].astype(str).str.upper()=='TRUE'
df['CountryUnspecified'] = df['CountryUnspecified'].astype(str).str.upper()=='TRUE'
#filter:keep rows where both the customer ID and country are present
df_clean = df[~df['CustomerIDMissing'] & ~df['CountryUnspecified']]
df_clean = df_clean.dropna(subset=['CustomerID','Country'])

#count the number of the countries
num_countries = df_clean['Country'].nunique()

#group customers by country and count the number of unique customers
customer_country_df = df_clean.groupby('Country')['CustomerID'].nunique().reset_index()
#name a new table
customer_country_df.columns =  ['Country','CustomerCount']
#sort
customer_country_df = customer_country_df.sort_values(by='CustomerCount',ascending=False)
OUTPUT_DIR = Path(__file__).resolve().parents[2] / 'outputs' / 'customer' / 'tables'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
output_file = OUTPUT_DIR / 'data2.csv'
customer_country_df.to_csv(output_file,index=False,encoding='utf-8')
