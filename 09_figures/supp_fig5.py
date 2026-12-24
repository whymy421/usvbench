# Docking of the seed-43 policy from the original start and from 6 m closer (Supplementary Fig. 3). Read only.
import pickle,csv,os,collections
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
Q='<LOCAL>/wamv_scale_20261221/truncated_tables_20261222/dock_variants_20261222/'
S=pickle.load(open(Q+'work/tr.pkl','rb')); R=list(csv.DictReader(open(Q+'dock_variants_episodes.csv',encoding='utf-8-sig')))
plt.rcParams.update({'font.family':'Arial','font.size':7,'pdf.fonttype':42,'svg.fonttype':'none','text.color':'#0D0C1D','axes.labelcolor':'#0D0C1D','axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6})
C={'on_time':'#00BED5','collision':'#AC145A','timeout':'#8C9096'}
fig,ax=plt.subplots(2,1,figsize=(6.1,4.5),sharex=True)
for a,v,t in((ax[0],'base','Original start, 12 m from the berth mouth'),(ax[1],'var_near','Start 6 m closer')):
    X=[r for r in R if r['controller']=='ppo' and r['variant']==v]; assert len(X)==64; print(v,collections.Counter(r['class'] for r in X))
    for r in sorted(X,key=lambda r:['on_time','timeout','collision'].index(r['class'])):
        T=S['ppo',v,int(r['env'])]; k=r['class']; hit=k=='collision'; i=min(T['ev'])[0]+1 if hit else T['n']
        a.plot(T['s'][:i]+7,T['l'][:i],color=C[k],lw=.6 if k=='on_time' else 1.,alpha=.5 if k=='on_time' else 1,zorder=4 if hit else 3)
        a.plot(T['s'][0]+7,T['l'][0],'o',ms=1.8,color=C[k],zorder=5)
        if hit: a.plot(T['s'][i-1]+7,T['l'][i-1],'x',ms=4,mew=1.1,color=C[k],zorder=6)
    for _,s,l,q in S['ppo',v,0]['w']: a.add_patch(plt.Circle((s+7,l),q,color='#4A5058',lw=0,zorder=2))
    a.axvline(0,color='#999',lw=.6,ls=':',zorder=0); a.set_aspect('equal'); a.set_xlim(-12.7,9.2); a.set_ylim(-3.5,3.5)
    a.set_title(t,fontsize=7.5,loc='left',pad=3); a.set_ylabel('Distance from berth axis (m)')
ax[0].text(-.15,3.0,'Berth mouth',ha='right'); ax[0].text(4,2.75,'Berth',ha='center')
ax[1].set_xlabel('Distance past the berth mouth (m)')
L=plt.Line2D; fig.legend(handles=[L([],[],color=C['on_time'],lw=1.4,label='On time'),L([],[],color=C['collision'],lw=1.4,marker='x',ms=4,label='Dangerous'),L([],[],color=C['timeout'],lw=1.4,label='Safely stopped')],loc='upper right',ncol=3,frameon=False,fontsize=7,bbox_to_anchor=(.985,1.0))
fig.tight_layout(rect=(0,0,1,.985)); out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'new/figB_dock_near_r17e')
fig.savefig(out+'.pdf'); fig.savefig(out+'.svg'); fig.savefig(out+'.png',dpi=170)
