"""Draw each matched shot once. Requires matplotlib."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

here = Path(__file__).parent
with (here/'pairs.csv').open() as f:
    rows = list(csv.DictReader(f))
colors = {'force':'#00786b','double couple':'#385aa2','radial':'#bf480d'}
fig, ax = plt.subplots(figsize=(8.4,6.4))
fig.subplots_adjust(left=.11,bottom=.12,right=.95,top=.78)
fig.text(.06,.925,'Reconstruction error for 49 matched shots',fontsize=19,
         weight='bold',color='#142e43')
fig.text(.06,.87,'Points above the diagonal have greater error in the isotropic model.',
         fontsize=11,color='#345269')
ax.plot([0,5.5],[0,5.5],ls='--',lw=1.1,color='#818d97')
for name,color in colors.items():
    group=[r for r in rows if r['source']==name]
    ax.scatter([float(r['VTI_volume']) for r in group],
               [float(r['ISO_volume']) for r in group],s=45,color=color,
               label=f'{name.capitalize()} ({len(group)})',edgecolor='white',lw=.7,alpha=.88,zorder=3)
ax.set(xlim=(0,5.5),ylim=(0,5.5),xlabel='VTI relative error',ylabel='Isotropic relative error')
for axis in (ax.xaxis,ax.yaxis):
    axis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
    axis.set_ticks(np.arange(6))
ax.set_axisbelow(True)
ax.grid(color='#dfe6eb',lw=.6)
ax.spines[['right','top']].set_visible(False)
ax.legend(loc='upper left',frameon=False,ncol=3,bbox_to_anchor=(-.025,1.115))
ax.text(5.27,.4,'46 of 49 pairs above the diagonal\nMedian paired gap   +0.16 percentage points',
        ha='right',fontsize=10,color='#142e43')
fig.savefig(here/'paired.png',dpi=180)
