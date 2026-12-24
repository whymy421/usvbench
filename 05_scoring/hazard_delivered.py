"""Read-only: obstacle hazards delivered in every hazard cell (app/dyn) of the official PID/MPPI examination D01 (2,411 cells).
python -I -X utf8 audit_classical_hazard_delivery.py  -> 经典方法险情送达_逐格_20261222.csv"""
import json,csv,os,re,collections,hashlib
E='E:/Storage/Projects/USVBench/'; HERE=os.path.dirname(os.path.abspath(__file__))
R=list(csv.DictReader(open(E+'safety_bing_20261215/in/d01_cert_manifest.csv',encoding='utf-8-sig')))
out=[]; bad=[]
for r in R:
    m=re.match(r'd01_(\w+?)_(bb|wamv)_(\w+?)_(app|dyn)_D(\d)$',r['cell'])
    if not m:
        if re.search('app|dyn|intru',r['cell']) : bad.append(r['cell'])
        continue
    p=r['cert']
    if not os.path.exists(p): out.append(dict(cell=r['cell'],note='MISSING')); continue
    b=open(p,'rb').read(); d=json.loads(b); w=collections.Counter(); n=0; dev=[]; dn=collections.Counter()
    for x in d['records']:
        s=x.get('sa_hazard')
        if not isinstance(s,dict): w['no_block']+=1; continue
        ch=(s.get('channels') or [{}])[0]
        if ch.get('delivered') is True: n+=1; dn[x.get('outcome')]+=1
        else: w['c%s:%s'%(ch.get('not_delivered_class'),ch.get('sub_reason'))]+=1
        v=(s.get('twin') or {}).get('max_pos_dev_m')
        if v is not None: dev.append(v)
    out.append(dict(cell=r['cell'],task=m[1],vessel=m[2],controller=m[3],hazard=m[4],dose=m[5],voyages=len(d['records']),delivered=n,
      not_delivered='; '.join('%s x%d'%k for k in w.most_common()),class4=sum(v for k,v in w.items() if k.startswith('c4')),max_dev_m=max(dev) if dev else '',
      raw_success=sum(bool(x.get('success')) for x in d['records']),sha_ok=hashlib.sha256(b).hexdigest()==r['sha256'],note='',cert=p))
K=['cell','task','vessel','controller','hazard','dose','voyages','delivered','not_delivered','class4','max_dev_m','raw_success','sha_ok','note','cert']
w=csv.DictWriter(open(HERE+'/经典方法险情送达_逐格_20261222.csv','w',newline='',encoding='utf-8-sig'),K); w.writeheader(); w.writerows(out)
print('cells',len(out),'missing',sum(o['note']!='' for o in out),'sha bad',sum(o.get('sha_ok') is False for o in out),'odd names',bad[:10],len(bad))
o2=[o for o in out if not o['note']]
print('zero delivered',[o['cell'] for o in o2 if o['delivered']==0]); print('class4>0',[(o['cell'],o['class4'],o['not_delivered']) for o in o2 if o['class4']]); print('no_block',[o['cell'] for o in o2 if 'no_block' in o['not_delivered']])
print('dev>0',[(o['cell'],o['max_dev_m']) for o in o2 if o['max_dev_m'] not in('',0,0.0)][:20])
A=collections.defaultdict(lambda:[0,0,0,999])
for o in o2:
    for k in((o['vessel'],o['controller'],o['hazard']),(o['vessel'],o['controller'],'all'),('all',)):
        a=A[k]; a[0]+=1; a[1]+=o['voyages']; a[2]+=o['delivered']; a[3]=min(a[3],o['delivered'])
for k,a in sorted(A.items()): print(k,'cells %d voyages %d delivered %d (%.1f%%) min %d'%(a[0],a[1],a[2],100*a[2]/a[1],a[3]))
W=collections.Counter()
for o in o2:
    for t in filter(None,o['not_delivered'].split('; ')): k,n=t.rsplit(' x',1); W[k]+=int(n)
print(dict(W)); print('lowest',sorted((o['delivered'],o['cell'],o['not_delivered']) for o in o2)[:12])
for o in o2:
    if o['task'] in('pf','harb') and o['hazard']=='dyn': print(o['cell'],o['delivered'],o['not_delivered'],'succ',o['raw_success'])