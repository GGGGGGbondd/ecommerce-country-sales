from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

#read the data
df_cust_country = pd.read_csv(Path(__file__).with_name("data1.csv"), encoding="utf-8")
#set chart style
figure_dir = Path(__file__).with_name("figures")
figure_dir.mkdir(exist_ok=True)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
#chart 1: full_range bar chart
plt.figure(figsize=(16,6))
ax = plt.gca()
ax.bar(df_cust_country["Country"], df_cust_country["CustomerCount"], color="#2E5E8C")
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)
plt.yscale('log')
plt.yticks([1,10,100,1000,10000],['1','10','100','1000','10000'])
for p in ax.patches:
    height = p.get_height()
    if height>0:
        ax.annotate(f'{int(height)}',(p.get_x()+p.get_width()/2.,height),
                    ha='center',va='bottom',fontsize=9,color='black',
                    xytext=(0,2),textcoords='offset points')
plt.title('Customer Count by Country',fontsize=16,fontweight='bold')
plt.xlabel('Country',fontsize=12)
plt.ylabel('Number of Customers',fontsize=12)
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig(figure_dir / "BarChart_1.png", dpi=180, bbox_inches="tight")
plt.close()

#chart 2: pie chart
top_2 = df_cust_country.head(2).copy()
others_count = df_cust_country['CustomerCount'].iloc[2:].sum()
top_2.loc['Others']=['Others',others_count]
plt.figure(figsize=(8,8))
plt.pie(top_2['CustomerCount'], labels=top_2['Country'],autopct='%1.1f%%',
        startangle=140,colors=['#2E5E8C','#D39965','#cccccc'],
        explode=(0.1,0,0),
        wedgeprops={'edgecolor':'white','linewidth':2})
plt.title('Customers Share',fontsize=16,fontweight='bold')
plt.savefig(figure_dir / "PieChart_1.png", dpi=180, bbox_inches="tight")
plt.close()

#chart 3: Pareto Chart
fig, ax1 = plt.subplots(figsize=(16,6))
ax1.bar(df_cust_country["Country"], df_cust_country["CustomerCount"], color="#2E5E8C")
ax1.grid(axis="y", alpha=0.25)
ax1.set_axisbelow(True)
ax1.set_ylabel('Number of Customers',color='#2E5E8C',fontsize=12)
ax1.tick_params(axis='y',labelcolor='#2E5E8C')
ax1.tick_params(axis="x", labelrotation=90)
df_cust_country['Cumulative_Percentage']=df_cust_country['CustomerCount'].cumsum()/df_cust_country['CustomerCount'].sum()*100
ax2=ax1.twinx()
ax2.plot(df_cust_country['Country'],df_cust_country['Cumulative_Percentage'],color='#C8553D',marker='o',ms=4,linestyle='-')
ax2.set_ylabel('Cumulative Percentage(%)',color='#C8553D',fontsize=12)
ax2.tick_params(axis='y',labelcolor='#C8553D')
ax2.set_ylim(0,110)
plt.title('Pareto Chart of Customers by Country',fontsize=16,fontweight='bold',pad=15)
plt.tight_layout()
plt.savefig(figure_dir / "ParetoChart_1.png", dpi=180, bbox_inches="tight")
plt.close()
