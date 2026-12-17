import csv,numpy as np,matplotlib.pyplot as plt
r=list(csv.DictReader(open('stability.csv')))
fig,ax=plt.subplots(figsize=(8.4,4.55))
fig.subplots_adjust(left=.26,right=.96,top=.745,bottom=.16)
fig.text(.046,.912,'How much can one missing model change coverage?',size=15,weight='bold',color='#16364d')
fig.text(.046,.836,'Largest absolute change across five deletions, in percentage points   •   Smaller is better',color='#496271')
y=np.arange(7)
for code,offset,col,title in [('A',-.185,'#62758b','Baseline'),('D',.185,'#008373','Candidate')]:
 vals=[100*float(a['max_abs_change']) for a in r if a['first_seed']=='41' and a['method']==code]
 ax.barh(y+offset,vals,height=.32,color=col,label=title)
 for i,v in enumerate(vals):ax.text(v+.45,i+offset,f'{v:.1f}',va='center',size=8.5,color=col)
ax.set_xlim(0,45)
ax.set_yticks(y,['Buckley–Leverett','Burgers','Water depth','Water velocity','Euler density','Euler velocity','Euler pressure'])
ax.invert_yaxis()
ax.spines[['right','top','left']].set_visible(False)
ax.legend(loc='lower right',frameon=False)
ax.tick_params(axis='y',length=0)
ax.set_xlabel('Maximum change in shock-region coverage (percentage points)')
plt.savefig('Stability.png',dpi=170)
