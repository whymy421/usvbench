# -*- coding: utf-8 -*-
"""Fill the open PPO rows of Table 1 and Supplementary Tables 5, 6 and 19 from the merged cell table.
usage: fill_tables.py <body.tex> <cells.csv> [<out.tex>]      without an output file it only reports
First it recomputes every PPO row that is already in the draft and stops if one differs.
A row is filled only if all its conditions are there, judged with the paper's own time table and with complete records. Otherwise it stays open."""
import sys,csv,re,collections
D=['actcap','actgain','actlag','actres','cur','pbias','pdrop','plat','pnoise','waves','wind']
NAME={'Reaching a point':'reach','Path following':'path_following','Station keeping':'station_keeping','Docking':'docking','Scatter':'scatter','Iceberg avoidance':'iceberg','Forced crossing':'forced_crossing','Ring':'ring','Moving basin':'moving_basin','Path with hazards':'path_hazard','Fortress':'fortress','Harbour mission':'harbour'}
EXTRA={'scatter','ring','forced_crossing'}; TABLE={'blueboat':'2397dd92','wamv':'65e58fe1'}      # each vessel has its own time limits
def want(task):
    w={('calm',''),('allsuites_no_intruder','')}|{(d,f'D{k}') for d in D for k in(1,2,3,4)}
    return w|{('calm_t3',''),('cur_actcap','D2')} if task in EXTRA else w
def load(p):
    M=collections.defaultdict(dict)
    for r in csv.DictReader(open(p,encoding='utf-8-sig')):
        if r['method']!='ppo' or r['role'] not in('current','current_partial_or_new'): continue
        k=(r['vessel'],{'harbor':'harbour','harbour_mission':'harbour','harbor_mission':'harbour'}.get(r['task'],r['task']),r['seed'],r['model']); c=(r['condition'],r['level'])
        assert c not in M[k],('two rows for one condition',k,c); M[k][c]=r
    bad=[(k,c,r['non_finite']) for k in M for c,r in M[k].items() if float(r['non_finite'] or 0)>0]
    if bad: print('STOPPED, simulation broke down (non_finite) in',len(bad),'conditions, nothing written',bad[:10]); sys.exit(1)      # otherwise total() would count them as safely stopped
    empty=collections.Counter(k for k in M for r in M[k].values() if not r['non_finite'].strip())
    for k,v in empty.items(): print('  non_finite not given in',v,'rows of',k,'; check the voyage list')
    C={}
    for k in {q[:3] for q in M}:      # the policy examined in all conditions; two such policies are a fault in the table
        A=[M[q] for q in M if q[:3]==k]; full=[a for a in A if want(k[1])<=set(a)]; assert len(full)<2,('two complete examinations',k); C[k]=full[0] if full else max(A,key=len)
    return C
I=lambda r,q:int(float(r[q] or 0))
def total(cells,task,d4=True):
    """Counts over the conditions of Table 1; returns (dict, problem)."""
    w=want(task)-(set() if d4 else {('cur','D4')}); miss=w-set(cells)
    if miss: return None,'%d of %d conditions missing'%(len(miss),len(w))
    R=[cells[c] for c in w]; bad=[c for c in w if not cells[c]['table_sha256'].startswith(TABLE[cells[c]['vessel']])]
    if bad: return None,'%d conditions judged with another time table'%len(bad)
    if any(I(r,'evidence_incomplete') for r in R): return None,'incomplete records in %d voyages'%sum(I(r,'evidence_incomplete') for r in R)
    t=dict(c=len(R),n=sum(I(r,'n_total') for r in R),on=sum(I(r,'on_time') for r in R),late=sum(I(r,'late') for r in R),dg=sum(I(r,q) for r in R for q in('collision','out_of_bounds','airborne','sinking','capsize')))
    t['s']=t['on']+t['late']; t['stop']=t['n']-t['s']-t['dg']
    if t['n']<len(R)*62: return None,'only %d voyages in %d conditions'%(t['n'],len(R))
    return t,''
T=lambda x:f'{x:,}'
def small(t): return f"{t['c']} & {T(t['n'])} & {T(t['s'])} ({100*t['s']/t['n']:.1f}\\%) & {T(t['on'])} & {T(t['late'])} & {T(t['stop'])} & {T(t['dg'])}"
def large(t,u): return small(t)+f" & {T(u['s'])} / {T(u['dg'])} / {T(u['n'])}"
def main(tex,cells,out=None):
    L=open(tex,encoding='utf-8',newline='').read().split('\n'); C=load(cells); cap=[i for i,x in enumerate(L) if '\\caption{' in x]
    find=lambda s:next(i for i in cap if s in L[i]); E={'S5':find('Counts of PPO, PID and MPPI on the small vessel over all shared'),'S6':find('Counts of PPO, PID and MPPI on the small vessel without'),'S19':find('Counts of PPO, PID and MPPI on the large vessel over'),'T1':find('PPO, PID and MPPI on both vessels, in percent')}
    ok=diff=0; fill=[]; open_=[]
    for name in('S5','S6','S19'):
        e=E[name]; b=max(i for i in range(e) if '\\begin{lrbox}' in L[i]); task=None; ves='wamv' if name=='S19' else 'blueboat'
        for i in range(b,e):
            for n,t in NAME.items():
                if L[i].startswith(n): task=t
            m=re.search(r'^(.*?& )PPO ((?:chain )?seed (\d+)[^&]*|(?:chain|route)[^&]*) & (.*) \\\\$',L[i])
            if not m: continue
            if 'did not learn' in m[4]: continue
            K=[k for k in C if k[0]==ves and k[1]==task and (m[3] is None or k[2]==m[3])]
            if len(K)!=1: t,why=None,'no results' if not K else 'several chains'
            else:
                t,why=total(C[K[0]],task,name!='S6')
                if t and name=='S19': u,why=total(C[K[0]],task,False)
            new=None if not t else large(t,u) if name=='S19' else small(t)
            if '\\pend' in m[4]:
                if new: L[i]=f"{m[1]}PPO {m[2]} & {new} \\\\"; fill.append(f'{name} {task} {m[2][:13]}')
                else: open_.append(f'{name} {task} {m[2][:13]} ({why})')
            elif new is None: print('  not recomputed',name,task,m[2],why)
            elif new==m[4]: ok+=1
            else: diff+=1; print('  DIFFERS',name,task,m[2],'| draft',m[4],'| now',new)
    e=E['T1']; b=max(i for i in range(e) if '\\begin{lrbox}' in L[i])
    for i in range(b,e):
        n=next((n for n in NAME if L[i].startswith(n)),None)
        if not n: continue
        t=NAME[n]; q=L[i][:-3].split(' & '); chain=t=='fortress' or (t=='harbour' and 'multicolumn' in q[1]); S={}      # harbour by seed since r17l
        for k in C:
            if k[0]=='blueboat' and k[1]==t:
                z,_=total(C[k],t,False)
                if z: S[k[2]]=(100*z['s']/z['n'],100*z['dg']/z['n'])
        if not chain:
            seen=[]; done=True
            for j,sd in enumerate(('42','43','44'),1):
                if 'not learned' in q[j] or q[j].strip()=='--': continue
                if sd in S:
                    v=f'{S[sd][0]:.1f}'; seen.append(S[sd][1])
                    if '\\pend' in q[j]: q[j]=v; fill.append(f'T1 {t} seed {sd}')
                    elif q[j].split('\\')[0]==v: ok+=1
                    else: diff+=1; print('  DIFFERS T1',t,sd,q[j],v)
                else: done=False; open_.append(f'T1 {t} seed {sd}')
            if done and seen:
                a,z=f'{min(seen):.1f}',f'{max(seen):.1f}'; v=a if a==z else a+'--'+z
                if '\\pend' in q[4]: q[4]=v
                elif q[4]==v: ok+=1
                else: diff+=1; print('  DIFFERS T1 danger',t,q[4],v)
        else:
            if len(S)==1 and '\\pend' in q[1]: v=list(S.values())[0]; q[1]='\\multicolumn{3}{c}{%.1f}'%v[0]; q[2]='%.1f'%v[1]; fill.append(f'T1 {t} chain')
            elif '\\pend' in q[1]: open_.append(f'T1 {t} chain')
        p=len(q)-3; K=[k for k in C if k[0]=='wamv' and k[1]==t]; z=total(C[K[0]],t,False)[0] if len(K)==1 else None
        if '\\pend' in q[p]:
            if z: q[p]=f"{100*z['s']/z['n']:.1f} / {100*z['dg']/z['n']:.1f}"; fill.append(f'T1 {t} large')
            else: open_.append(f'T1 {t} large')
        L[i]=' & '.join(q)+' \\\\'
    print('recomputed and equal',ok,'different',diff); print('filled',len(fill),fill); print('still open',len(open_)); [print('  ',x) for x in open_]
    if diff: print('STOPPED, nothing written'); sys.exit(1)
    if out: open(out,'w',encoding='utf-8',newline='').write('\n'.join(L)); print('written',out)
if __name__=='__main__': main(*sys.argv[1:4])
