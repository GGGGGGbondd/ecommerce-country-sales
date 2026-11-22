from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

#read the data
df_cust_country =  pd.read_csv(Path(__file__).resolve().parents[2] / 'outputs' / 'customer' / 'tables' / 'data2.csv', encoding='utf-8')
#set chart style
sns.set_theme(style='whitegrid')
#chart 1: full_range bar chart
df_top30 = df_cust_country.head(30)
plt.figure(figsize=(16,6))
ax = sns.barplot(x='Country',y='CustomerCount',data=df_top30, color='#2E5E8C', saturation=1)
plt.yscale('log')
plt.yticks([1,10,100,1000],['1','10','100','1000'])
for p in ax.patches:
    height = p.get_height()
    if height>0:
        ax.annotate(f'{int(height)}',(p.get_x()+p.get_width()/2.,height),
                    ha='center',va='bottom',fontsize=10,color='black',
                    xytext=(0,3),textcoords='offset points')
plt.title('Customer Count by country(top30)',fontsize=16,fontweight='bold')
plt.xlabel('Country',fontsize=12)
plt.ylabel('Number of Customers',fontsize=12)
plt.xticks(rotation=45,ha='right',fontsize=11)
plt.tight_layout()
plt.show()

#chart 2: pie chart
top_10 = df_cust_country.head(10).copy()
others_count = df_cust_country['CustomerCount'].iloc[10:].sum()
top_10_others = top_10.copy()
top_10_others.loc['Others']=['Others',others_count]
plt.figure(figsize=(12,8))
colors=['#6E9AB3', '#E2BD79', '#59968E', '#A485AE', '#D39965', '#819B73', '#2E5E8C', '#999999', '#CCD5A1', '#BF7D78']
colors.append('#cccccc')
plt.pie(top_10['CustomerCount'], labels=None,autopct='%1.1f%%',
        startangle=140,colors=colors,
        pctdistance=0.85,
        wedgeprops={'edgecolor':'white','linewidth':1.5})
legend_labels=[f"{row['Country']}({row['CustomerCount']})"for _,row in top_10.iterrows()]
plt.legend(legend_labels,
           title="Countries(Costomer Count)",
           loc="center left",
           bbox_to_anchor=(1,0.5),
           fontsize=11)
plt.title('Top 10 Countries VS others',fontsize=16,fontweight='bold',pad=20)
plt.tight_layout()
plt.show()

#chart 3: Pareto Chart
df_pareto = df_cust_country.head(40).copy()
fig, ax1 = plt.subplots(figsize=(16,6))
sns.barplot(x='Country',y='CustomerCount',data=df_pareto, color='#2E5E8C',saturation=1,ax=ax1)
ax1.set_ylabel('Number of Customers',color='#2E5E8C',fontsize=12)
ax1.tick_params(axis='y',labelcolor='#2E5E8C')
ax1.tick_params(axis='x',rotation=45)
df_pareto['Cumulative_Percentage']=df_pareto['CustomerCount'].cumsum()/df_pareto['CustomerCount'].sum()*100
ax2=ax1.twinx()
ax2.plot(df_pareto['Country'],df_pareto['Cumulative_Percentage'],color='#C8553D',marker='o',ms=4,linestyle='-')
ax2.set_ylabel('Cumulative Percentage(%)',color='#C8553D',fontsize=12)
ax2.tick_params(axis='y',labelcolor='#C8553D')
ax2.set_ylim(0,110)
plt.title('Pareto Chart of Customers by Top 40 Countries',fontsize=16,fontweight='bold',pad=15)
plt.tight_layout()
plt.show()
