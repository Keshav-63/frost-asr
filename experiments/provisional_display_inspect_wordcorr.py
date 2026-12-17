import json, os, sys
from pathlib import Path
sys.path.insert(0, r'C:\Users\Keshav suthar\Desktop\frost-asr')
from frost.wer import normalize
OUT=Path(os.environ['LOCALAPPDATA'])/'Temp'/'opencode'/'provisional_display'
raw=json.loads((OUT/'main_raw.json').read_text(encoding='utf-8'))
def lev(a,b):
    if len(a)<len(b): a,b=b,a
    prev=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        cur=[i]
        for j,cb in enumerate(b,1):
            cur.append(min(prev[j]+1,cur[j-1]+1,prev[j-1]+(ca!=cb)))
        prev=cur
    return prev[-1]
for tag in ('dual_M8','dual_U8'):
    print('===',tag)
    total_commits=0; prefix_match=0; prefix_mismatch=0; sum_ed=0; max_ed=0; clean_after_correct=0
    per={}
    for iid,r in raw['scenarios'][tag].items():
        prov_feed=[e for e in r['events']['prov'] if e['phase']=='feed']
        comm=[e for e in r['events']['committed'] if e['phase'] in ('feed','finish')]
        # finish chunks sorted chunk already appended after feed; ensure order by chunk
        comm=sorted(comm,key=lambda e:e['chunk'])
        prov_toks=[]; comm_toks=[]
        cm=0; mm=0; eds=[]; prev_ed=0; changes=[]; increases=0; decreases=0
        for ce in comm:
            ca=ce['emitted_after']
            # add committed tokens of this chunk
            comm_toks += [t['piece'] for t in ce['tokens']]
            # provisional feed tokens with frame < ca (should all have been displayed before commit; verify emission time)
            pt=[t['piece'] for e in prov_feed if e['wall_s'] < ce['wall_s']+1e-9 for t in e['tokens'] if t['frame'] < ca]
            # order by frame/index: collect with frame
            pts=sorted([(t['frame'],t['index'],t['piece']) for e in prov_feed if e['wall_s'] < ce['wall_s']+1e-9 for t in e['tokens'] if t['frame'] < ca])
            P=normalize(''.join(p for _,_,p in pts)); C=normalize(''.join(comm_toks))
            ed=lev(P.split(),C.split())
            ed_before=prev_ed
            if ed>prev_ed: increases+=1
            elif ed<prev_ed: decreases+=1
            prev_ed=ed
            eds.append((ce['chunk'],ce['phase'],ed,ed- ed_before,P==C))
            if P==C: cm+=1
            else: mm+=1
        per[iid]=(cm,mm,eds)
        total_commits+=len(comm); prefix_match+=cm; prefix_mismatch+=mm
        print(f'  {iid:20s} commits={len(comm)} prefix_match={cm} mismatch={mm} edits_by_commit={[e[2] for e in eds]}  delta_inc={sum(1 for i in range(len(eds)) if eds[i][3]>0)} delta_dec={sum(1 for i in range(len(eds)) if eds[i][3]<0)}')
        print('     first_changes:', [e for e in eds if e[2]>0][:4])
    print(f'  TOTAL commits={total_commits} prefix_match={prefix_match} ({prefix_match/total_commits:.1%}) prefix_mismatch={prefix_mismatch} ({prefix_mismatch/total_commits:.1%})')
