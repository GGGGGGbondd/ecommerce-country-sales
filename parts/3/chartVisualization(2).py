from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

#read the data
df_cust_country = pd.read_csv(Path(__file__).with_name("data2.csv"), encoding="utf-8")
#set chart style
figure_dir = Path(__file__).with_name("figures")
figure_dir.mkdir(exist_ok=True)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
#chart 1: full_range bar chart
df_top30 = df_cust_country.head(30)
plt.figure(figsize=(16,6))
ax = plt.gca()
ax.bar(df_top30["Country"], df_top30["CustomerCount"], color="#2E5E8C")
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)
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
plt.savefig(figure_dir / "BarChart_2.png", dpi=180, bbox_inches="tight")
plt.close()

#chart 2: pie chart
top_10 = df_cust_country.head(10).copy()
others_count = df_cust_country['CustomerCount'].iloc[10:].sum()
top_10_others = top_10.copy()
top_10_others.loc['Others']=['Others',others_count]
plt.figure(figsize=(12,8))
colors=['#6E9AB3', '#E2BD79', '#59968E', '#A485AE', '#D39965', '#819B73', '#2E5E8C', '#999999', '#CCD5A1', '#BF7D78']
colors.append('#cccccc')
plt.pie(top_10_others['CustomerCount'], labels=None,autopct='%1.1f%%',
        startangle=140,colors=colors,
        pctdistance=0.85,
        wedgeprops={'edgecolor':'white','linewidth':1.5})
legend_labels=[f"{row['Country']}({row['CustomerCount']})"for _,row in top_10_others.iterrows()]
plt.legend(legend_labels,
           title="Geographic label (customer count)",
           loc="center left",
           bbox_to_anchor=(1,0.5),
           fontsize=11)
plt.title('Top 10 Geographic Labels and Others',fontsize=16,fontweight='bold',pad=20)
plt.tight_layout()
plt.savefig(figure_dir / "PieChart_2.png", dpi=180, bbox_inches="tight")
plt.close()

#chart 3: Pareto Chart
df_pareto = df_cust_country.head(40).copy()
fig, ax1 = plt.subplots(figsize=(16,6))
ax1.bar(df_pareto["Country"], df_pareto["CustomerCount"], color="#2E5E8C")
ax1.grid(axis="y", alpha=0.25)
ax1.set_axisbelow(True)
ax1.set_ylabel('Number of Customers',color='#2E5E8C',fontsize=12)
ax1.tick_params(axis='y',labelcolor='#2E5E8C')
plt.setp(ax1.get_xticklabels(), rotation=45, ha="right", fontsize=9)
df_pareto['Cumulative_Percentage']=df_pareto['CustomerCount'].cumsum()/df_cust_country['CustomerCount'].sum()*100
ax2=ax1.twinx()
ax2.plot(df_pareto['Country'],df_pareto['Cumulative_Percentage'],color='#C8553D',marker='o',ms=4,linestyle='-')
ax2.set_ylabel('Cumulative Percentage(%)',color='#C8553D',fontsize=12)
ax2.tick_params(axis='y',labelcolor='#C8553D')
ax2.set_ylim(0,110)
plt.title('Top 40 Geographic Labels: Cumulative Share of All Customer Counts',fontsize=16,fontweight='bold',pad=15)
plt.tight_layout()
plt.savefig(figure_dir / "ParetoChart_2.png", dpi=180, bbox_inches="tight")
plt.close()
