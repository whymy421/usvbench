"""Count what happened AFTER the time limit in every episode that had neither arrived nor been in danger at the limit. Reads tables only; judges nothing again.
usage: python -I -B -X utf8 after_limit.py <out dir> <folder with verdicts.csv of harbour 42>      (files are created, never overwritten)"""
import csv,collections,gzip,os,sys,re,json
import numpy as np
if len(sys.argv)!=3: raise SystemExit(__doc__)
C=collections.Counter; DD=collections.defaultdict; OUT=sys.argv[1]
X='E:/Storage/Projects/USVBench/'; Q=X+'迁回_20261215/第二批_论文和重判/解开/rejudge_bing_20261215/pidmppi_d01/'; W=X+'wamv_scale_20261221/'
FM='E:/Storage/Projects/D_Consolidated_20260929/claude code/codex_tasks/20261106_g77_ppo_step1/work/reward_audit_20261112/KREFIT_20261209/full_run/fm_new/'
M={'re':'reach','pf':'path_following','sk':'station_keeping','dk':'docking','ph':'path_hazard','sc':'scatter','ice':'iceberg','ring':'ring','fort':'fortress','fc':'forced_crossing','mb':'moving_basin','harb':'harbour_mission'}; INV={v:k for k,v in M.items()}
VN={'dk':'docking'}
rd=lambda p:csv.DictReader(open(p,encoding='utf-8-sig',newline='')); STEP=1/60+1e-6
CLS=('撞','出界','后来到了','跑到结束没事','看不出')
E=[]                                # boat,ctrl(or ppo model),task,cond,env,ep,verdict(ok/danger/stop),kind,limit,end,termination
def kind(term,arrived,end,lim):
    if end is None: return '看不出'
    if term=='collision': assert end>lim-STEP,(term,end,lim); return '撞'
    if term in('out_of_bounds','airborne','sinking'): assert end>lim-STEP; return '出界'
    if arrived: return '后来到了'
    return '跑到结束没事' if end>lim+STEP else '看不出'
tr={}; PP=[]
for r in csv.DictReader(gzip.open(W+'truncated_tables_20261222/episodes.csv.gz','rt',encoding='utf-8-sig',newline='')):
    if r['status']!='counted': continue
    if r['method']=='ppo': PP.append(r)
    else: tr[{'blueboat':'bb'}.get(r['vessel'],r['vessel']),r['method'],r['task'],r['condition']+('_'+r['level'] if r['level'] else ''),r['env'],r['ep']]=r
tm={}; ct={}
for f in os.listdir(FM):
    if f.endswith('.csv'):
        for r in rd(FM+f): ct[f[:-4],r['env'],r['episode']]=(r['contact_events'],r['contact_voided'],r['impact_t_s']); tm[f[:-4],r['env'],r['episode']]=(r['termination_reason'],float(r['episode_elapsed_s']) if r['episode_elapsed_s'] else None)
notr=C(); hid=C()
def add(boat,ctrl,t,cond,env,ep,v,lim,cell):
    if v!='stop': E.append((boat,ctrl,t,cond,env,ep,v,'',lim,None,'')); return
    term,end=tm[cell,env,ep]; arrived=term=='success'
    if term not in('collision','out_of_bounds'): hid[boat,ctrl,'contact in the record' if ct[cell,env,ep][0] not in('','0') or ct[cell,env,ep][1]=='True' else 'no contact']+=1
    q=tr.get((boat,ctrl,t,cond,env,ep))
    if q is None: notr[boat,t]+=1
    if t=='station_keeping': arrived=q is not None and q['class']=='reached_after_limit'
    E.append((boat,ctrl,t,cond,env,ep,v,kind(term,arrived,end,lim),lim,end,term))
UN=C()
STOP=('safe_failure','abnormal_manoeuvre_timeout','failure_unsplit')
for r in rd(Q+'out_bing_c5/per_episode_rejudge.csv'):
    if r['boat']=='bb': add('bb',r['ctrl'],M[r['task']],r['suite'],r['env'],r['ep'],'ok' if r['C5_verdict'] in('on_time','late') else 'danger' if r['C5_verdict']=='dangerous_terminal' else 'stop',float(r['C5_extreme_s']),r['cell']); UN.update([(r['ctrl'],E[-1][7])] if r['C5_verdict']=='failure_unsplit' else []); assert r['C5_verdict'] in STOP+('on_time','late','dangerous_terminal')
ev=C()
for r in rd(W+'classical_episodes_20261224/from_4080/tables_v3/episodes.csv'):
    if r['counted']!='1' or r['in_paper_totals']!='1': continue
    v={'on_time':'ok','late':'ok','dangerous':'danger'}.get(r['ending'],'stop'); add('wamv',r['controller'],r['task'],r['condition'],r['env'],r['ep'],v,float(r['limit_s']),'d01_%s_wamv_%s_%s'%(INV[r['task']],r['controller'],r['condition']))
    if v=='stop': ev[r['event_after_limit'],E[-1][7]]+=1
print('large boat: event_after_limit in the paper table vs my class',dict(ev)); print('no row in the 12-22 table (fortress, harbour: expected)',dict(notr))
# PPO rows of the paper (supplement table 5 of r17j) + harbour 42 (judged, not in the paper yet)
PM={'RE42M2_exam':'42','RE43M2_exam':'43','RE44M2_exam':'44','PF42M2':'42','PF43M2_exam':'43','PF44M2_exam':'44','SK42M2':'42','SK43M2':'43','SK44M2':'44','DK42V2C':'42','DK43V2C':'43','SC42M2':'42','SC43M2':'43','SC44M2':'44','IB42M2':'42','IB43M2':'43','IB44M2':'44','FCB42M2':'42','FCB43M2':'43','FCB44M2':'44','RIL43M2':'43','RIL44M2':'44','MW43M2':'43','PHT43M2_full':'43','PHT44M2_full':'44'}
PAPER={('reach','42'):(2942,2927,4),('reach','43'):(2942,2823,12),('reach','44'):(2942,2918,16),('path_following','42'):(2942,2895,18),('path_following','43'):(2942,2733,16),('path_following','44'):(2942,2903,26),('station_keeping','42'):(2942,2645,0),('station_keeping','43'):(2942,2378,36),('station_keeping','44'):(2942,2274,126),('docking','42'):(2943,2047,618),('docking','43'):(2943,2102,540),('scatter','42'):(3070,2689,201),('scatter','43'):(3070,2648,376),('scatter','44'):(3070,2725,201),('iceberg','42'):(2942,2609,234),('iceberg','43'):(2942,2893,45),('iceberg','44'):(2942,2684,171),('forced_crossing','42'):(3070,2847,186),('forced_crossing','43'):(3070,2806,251),('forced_crossing','44'):(3070,2617,416),('ring','43'):(3070,2563,215),('ring','44'):(3070,2448,229),('moving_basin','43'):(2942,2444,450),('path_hazard','43'):(2942,2290,552),('path_hazard','44'):(2942,2044,850)}
hz=lambda c:c.startswith(('dyn','app','ladder','geo'))
for r in PP:
    c=r['condition']+('_'+r['level'] if r['level'] else '')
    if r['model'] not in PM or hz(c) or (r['task'] in('moving_basin','path_hazard') and c=='cur_actcap_D2'): continue     # the paper's 46 cells of these two tasks have no cur_actcap_D2
    if r['class'] in('timeout','reached_after_limit','line_rule_fail') and r['termination_reason'] not in('collision','out_of_bounds'): hid['ppo',r['class'],'contact in the record' if r['cert_collision'] not in('','0') or r['first_contact_s'] else 'no contact']+=1
    v='ok' if r['class'] in('on_time','late') else 'stop' if r['class'] in('timeout','reached_after_limit','line_rule_fail') else 'danger'; lim=float(r['limit_s']); end=float(r['elapsed_s'])
    k='' if v!='stop' else kind(r['termination_reason'],r['class']=='reached_after_limit',end,lim)
    E.append(('bb','ppo'+PM[r['model']],r['task'],c,r['env'],r['ep'],v,k,lim,end if v=='stop' else None,r['termination_reason']))
vd={k:'ok' for k in('on_time','late')}|{'dangerous_terminal':'danger'}
for r in rd(os.path.join(sys.argv[2],'verdicts.csv')):
    if r['cell']=='waves_D4' and r['env'] in('22','55'): continue     # broken starts, left out for all three controllers
    v=vd.get(r['class'],'stop'); assert r['class'] in('on_time','late','safe_failure','abnormal_manoeuvre_timeout','dangerous_terminal'); lim=int(r['krefit_limit_step'])/60; end=(int(r['krefit_last_step'])+1)/60
    E.append(('bb','ppo42','harbour_mission',r['cell'],r['env'],r['episode'],v,'' if v!='stop' else kind(r['termination_reason'],r['termination_reason']=='success',end,lim),lim,end if v=='stop' else None,r['termination_reason']))
print('small boat, unsplit rows of the old table',dict(UN),sum(UN.values()))
print('stopped episodes that did not end in danger: any contact recorded?',dict(hid))
# ---------- per cell
N=DD(C)
for e in E:
    a=N[e[0],e[1],e[2],e[3]]; a['n']+=1; a[e[6]]+=1
    if e[6]=='stop': a[e[7]]+=1
for (t,s),(n,su,d) in PAPER.items():
    g=C()
    for k,a in N.items():
        if k[:3]==('bb','ppo'+s,t): g.update(a)
    if (g['n'],g['ok'],g['danger'])!=(n,su,d): print('PPO ROW DIFFERS FROM THE PAPER',t,s,'here',(g['n'],g['ok'],g['danger']),'paper',(n,su,d))
# ---------- run length for the episodes that ran to the end of the exam
R=DD(list); RT=DD(list)
for e in E:
    if e[6]=='stop':
        if e[7]=='跑到结束没事': R[e[0],e[1][:4],e[2]].append(e[9]/e[8])
        if e[7] in('撞','出界'): RT[e[0],e[1][:4]].append(e[9]/e[8])
md=lambda v:sorted(v)[len(v)//2]
hdr=['船','控制器','题','条件','总局数','成功','危险','安全停下','线后撞','线后出界','线后到了','跑到结束没事','看不出','跑到结束时是时限的几倍_最小','中位','最大']
rc=DD(list)
# the exam's own run length, same start: does every controller get the same?
END=DD(dict)
for e in E:
    if e[7]=='跑到结束没事': END[e[0],e[2],e[3],e[4],e[5]][e[1]]=e[9]
same=DD(C)
for k,v in END.items():
    ws=sorted(v)
    for i,a in enumerate(ws):
        for b in ws[i+1:]: same[(k[0],a[:3],b[:3]) if a[:3]!=b[:3] else (k[0],'ppo','ppo')]['same' if abs(v[a]-v[b])<.03 else 'PPO longer' if v[a if a[:3]=='ppo' else b]>v[b if a[:3]=='ppo' else a] else 'PPO shorter']+=1; k[1:2] and same[(k[0],k[1],a[:3],b[:3])].update(['same' if abs(v[a]-v[b])<.03 else 'differs'])
print('run length for the same start, pairs of controllers that both ran to the end');  [print('  ',k,dict(v)) for k,v in sorted(same.items(),key=str)]
for e in E:
    if e[7]=='跑到结束没事': rc[e[:4]].append(e[9]/e[8])
with open(os.path.join(OUT,'逐格.csv'),'x',newline='',encoding='utf-8-sig') as fh:
    w=csv.writer(fh); w.writerow(hdr)
    for k in sorted(N):
        a=N[k]; q=rc.get(k); assert a['stop']==sum(a[x] for x in CLS) and a['n']==a['ok']+a['danger']+a['stop']; w.writerow([*k,a['n'],a['ok'],a['danger'],a['stop'],*(a[x] for x in CLS),*((round(min(q),3),round(md(q),3),round(max(q),3)) if q else ('','',''))])
with open(os.path.join(OUT,'安全停下逐局.csv'),'x',newline='',encoding='utf-8-sig') as fh:
    w=csv.writer(fh); w.writerow(['船','控制器','题','条件','env','ep','时限以后','时限_s','录像结束_s','结束是时限的几倍','考试结束原因'])
    for e in sorted(x for x in E if x[6]=='stop'): w.writerow([*e[:6],e[7],round(e[8],3),round(e[9],3) if e[9] else '',round(e[9]/e[8],4) if e[9] else '',e[10]])
def tot(f):
    g=C()
    for k,a in N.items():
        if f(k): g.update(a)
    return g
print('\n== A. totals, paper cells'); PC={b:{(t,c) for (bb,w,t,c) in N if bb==b and w=='pid' and (b,'mppi',t,c) in N} for b in('bb','wamv')}
for b in PC:
    for w in('pid','mppi'):
        g=tot(lambda k:k[0]==b and k[1]==w and k[2:] in PC[b]); print(b,w,len(PC[b]),{x:g[x] for x in('n','ok','danger','stop')+CLS})
print('\n== B. per task'); T=list(M.values())
for b in PC:
    for t in T:
        for w in('pid','mppi','ppo42','ppo43','ppo44'):
            g=tot(lambda k:k[:3]==(b,w,t));
            if g['n']: print(b,t,w,g['n'],'ok',g['ok'],'danger',g['danger'],'stop',g['stop'],[g[x] for x in CLS])
print('\n== C. length of the runs that reached the end of the exam, times the limit (min, median, max)')
for k in sorted(R): print(k,len(R[k]),'%.3f %.3f %.3f'%(min(R[k]),md(R[k]),max(R[k])))
print('time of the later danger, times the limit (min, median, max)',{k:(len(v),round(min(v),3),round(md(v),3),round(max(v),3)) for k,v in RT.items()})
# ---------- PID against MPPI
DEF={'原口径':(),'加线后撞':('撞',),'加线后撞或出界':('撞','出界'),'再把看不出全算危险':('撞','出界','看不出')}
def pick(b,tol):
    o=[]
    for t,c in PC[b]:
        p,m=N[b,'pid',t,c],N[b,'mppi',t,c]
        if tol is not None and (abs(100*p['ok']/p['n']-100*m['ok']/m['n'])>tol+1e-9 or(p['ok']==p['n'] and m['ok']==m['n'])): continue
        o.append((t,c))
    return sorted(o)
def cmpr(b,S,add,by=None):
    d=lambda a:a['danger']+sum(a[x] for x in add); G=DD(lambda:np.zeros(4))
    for t,c in S: p,m=N[b,'pid',t,c],N[b,'mppi',t,c]; G[(INV[t],re.sub(r'_D[1-4]$','',c)) if by is None else INV[t]]+=np.array([d(p),p['n'],d(m),m['n']],float)
    B=np.array([G[k] for k in sorted(G)]); s=B.sum(0); i=np.random.default_rng(0).integers(0,len(B),(10000,len(B))); U=B[i].sum(1); q=np.percentile(100*(U[:,0]/U[:,1]-U[:,2]/U[:,3]),[2.5,97.5])
    return s,float(100*s[0]/s[1]),float(100*s[2]/s[3]),float(100*(s[0]/s[1]-s[2]/s[3])),q
ALLR=[]
for b,want in(('bb',5.7),('wamv',3.7)):
    for nm,tol in(('5',5.),('3',3.),('10',10.),('全部',None)):
        S=pick(b,tol)
        for q,ad in DEF.items():
            s,p,m,d,ci=cmpr(b,S,ad); ct=cmpr(b,S,ad,1)[4]; ALLR.append((b,nm,len(S),q,int(s[0]),int(s[1]),round(p,2),int(s[2]),int(s[3]),round(m,2),round(d,2),*(round(float(x),2) for x in(*ci,*ct))))
            if nm=='5' and not ad and round(d+1e-9,1)!=want: raise SystemExit('STOP cannot reproduce %s %s'%(b,d))
        g={w:tot(lambda k:k[0]==b and k[1]==w and k[2:] in set(S)) for w in('pid','mppi')}; print('\n',b,'success within',nm,len(S),'cells; stops',{w:{x:g[w][x] for x in('stop',)+CLS} for w in g})
        for r in ALLR[-4:]: print('  ',r)
        # d class, worst pairs
        d=lambda w,ad:100*(g[w]['danger']+sum(g[w][x] for x in ad))/g[w]['n']; a=('撞','出界'); u=a+('看不出',)
        print('   bounds of the difference: lowest %.3f highest %.3f'%(d('pid',a)-d('mppi',u),d('pid',u)-d('mppi',a)),'| quiet runs counted as danger too: both %.2f, MPPI only %.2f, PID only %.2f'%(d('pid',u+('跑到结束没事',))-d('mppi',u+('跑到结束没事',)),d('pid',a)-d('mppi',u+('跑到结束没事',)),d('pid',a+('跑到结束没事',))-d('mppi',a)))
        z=C((e[2],e[3],e[7]) for e in E if e[0]==b and e[1]=='mppi' and e[2:4] in set(S) and e[7] in('撞','出界')); nm=='5' and print('   where MPPI came to grief later',z.most_common(12)); z=C((e[2],e[3],e[7]) for e in E if e[0]==b and e[1]=='pid' and e[2:4] in set(S) and e[7] in('撞','出界')); nm=='5' and print('   where PID came to grief later',z.most_common(12))
with open(os.path.join(OUT,'PID对MPPI.csv'),'x',newline='',encoding='utf-8-sig') as fh:
    w=csv.writer(fh); w.writerow('船 成功率差几点以内 条件数 口径 PID危险局 PID总局 PID危险% MPPI危险局 MPPI总局 MPPI危险% 差 按题和干扰重抽_低 高 按整题重抽_低 高'.split()); w.writerows(ALLR)
# ---------- three controllers, only the cells each PPO seed was examined on
print('\n== D. three controllers on the same cells'); Z=[]; PR=sorted({(k[2],k[1]) for k in N if k[1].startswith('ppo')},key=lambda z:(T.index(z[0]),z[1])); pool={w:C() for w in('ppo','pid','mppi')}; po2={w:C() for w in('ppo','pid','mppi')}
for t,s in PR:
    cs={k[3] for k in N if k[1]==s and k[2]==t}; row={}
    for w in(s,'pid','mppi'):
        miss=[c for c in cs if ('bb',w,t,c) not in N]; assert not miss,(t,s,w,miss)
        g=tot(lambda k:k[0]=='bb' and k[1]==w and k[2]==t and k[3] in cs); row[w]=g; (pool if t!='harbour_mission' else po2)['ppo' if w==s else w].update(g)
        Z.append([t,s,w,len(cs),g['n'],g['ok'],g['stop'],*(g[x] for x in CLS),*(round(100*(g['danger']+sum(g[x] for x in ad))/g['n'],2) for ad in DEF.values())]); print(Z[-1])
for nm,p in(('25 paper rows',pool),('harbour 42',po2)):
    for w,g in p.items(): print(nm,w,g['n'],'ok %.2f'%(100*g['ok']/g['n']),{x:g[x] for x in('danger','stop')+CLS},[round(100*(g['danger']+sum(g[x] for x in ad))/g['n'],2) for ad in DEF.values()])
print('order of the danger rates, PPO against the other two, per row: old rule -> with the later danger -> unclear counted')
for q in range(0,len(Z),3):
    a,p,m=Z[q:q+3]
    for w,o in(('PID',p),('MPPI',m)):
        sg=[(a[j]>o[j])-(a[j]<o[j]) for j in(12,14,15)]
        if len(set(sg))>1: print('   changes:',a[0],a[1],'against',w,[(a[j],o[j]) for j in(12,14,15)])
with open(os.path.join(OUT,'三家同格.csv'),'x',newline='',encoding='utf-8-sig') as fh:
    w=csv.writer(fh); w.writerow('题 PPO种子 控制器 格数 总局数 成功 安全停下 线后撞 线后出界 线后到了 跑到结束没事 看不出 原口径危险% 加撞% 加撞或出界% 看不出全算危险%'.split()); w.writerows(Z)
# ---------- same window after the limit for everybody
print('\n== E. later danger counted only up to x times the limit')
low={}
for e in E:
    if e[7]=='跑到结束没事': low[e[0],e[1][:3]]=min(low.get((e[0],e[1][:3]),9),e[9]/e[8])
print('shortest full run, times the limit',{k:round(v,3) for k,v in low.items()})
for x in(1.05,1.1,1.18,1.2,1.5,2.,9.):
    o=[]
    for b in('bb','wamv'):
        S=set(pick(b,5.)); g={w:sum(1 for e in E if e[0]==b and e[1]==w and e[2:4] in S and e[7] in('撞','出界') and e[9]<=x*e[8]) for w in('pid','mppi')}; f=lambda w:100*(tot(lambda k:k[0]==b and k[1]==w and k[2:] in S)['danger']+g[w])/tot(lambda k:k[0]==b and k[1]==w and k[2:] in S)['n']; o.append((b,g,'diff %.2f'%(f('pid')-f('mppi'))))
    pc={(t,s):{k[3] for k in N if k[1]==s and k[2]==t} for t,s in PR if t!='harbour_mission'}; h={'ppo':0,'pid':0,'mppi':0}
    for e in E:
        if e[0]=='bb' and e[7] in('撞','出界') and e[9]<=x*e[8]:
            if e[1].startswith('ppo'): h['ppo']+=e[2]!='harbour_mission'
            else: h[e[1]]+=sum(e[3] in cs for (t,s),cs in pc.items() if t==e[2])
    print('up to',x,o,'three controllers, 25 rows:',{w:(h[w],round(100*(pool[w]['danger']+h[w])/pool[w]['n'],2)) for w in h})
print('\nstops whose record ended at or before the limit',C((e[0],e[1],e[2],e[3],e[10]) for e in E if e[7]=='看不出').most_common(60))
