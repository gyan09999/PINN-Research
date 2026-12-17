import csv,numpy as np,matplotlib.pyplot as plt
data=list(csv.DictReader(open('summary.csv')))
def read(win,key,arm):
 return np.array([float(r[arm]) for r in data if r['radius']==win and r['members']=='5' and r['metric']==key])
fig,ax=plt.subplots(figsize=(8,4.6))
fig.subplots_adjust(top=.72,bottom=.14,left=.25,right=.91)
fig.text(.04,.91,'Where the 95% bands miss',size=17,weight='bold',color='#123048')
fig.text(.04,.837,'Entropy penalty on    /    100 held-out problems per equation    /    t = 0.20',color='#44576a')
y=np.arange(7)
a,b=read('1.0','coverage','on')*100,read('0.02','coverage','on')*100
ax.hlines(y,a,b,color='#b9cccc',lw=3)
ax.axvline(95,color='#61717a',lw=1,ls=':')
for arr,lab,col in [(a,'Full grid','#165476'),(b,'Shock window','#b5461d')]:
 ax.scatter(arr,y,color=col,s=46,label=lab,zorder=3)
for i,v in enumerate(b):
 ax.text(v-2 if i else v+2.4,i,f'{v:.1f}%',va='center',ha='right' if i else 'left',color='#9d3919',fontsize=9)
ax.set_yticks(y,['Buckley–Leverett','Burgers','Water depth','Water velocity','Euler density','Euler velocity','Euler pressure'])
ax.set_xlim(12,107);ax.invert_yaxis();ax.set_xlabel('Mean coverage (%)')
ax.spines[['top','right','left']].set_visible(False)
ax.tick_params(axis='y',length=0)
fig.legend(loc='upper left',bbox_to_anchor=(.025,.815),ncol=2,frameon=False)
plt.savefig('Coverage.png',dpi=160)
