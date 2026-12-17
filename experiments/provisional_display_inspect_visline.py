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
def vis_text(committed_toks, dim_toks):
    # committed_toks list pieces, dim_toks list (frame,index,piece)
    raw=''.join(committed_toks)+''.join(p for _,_,p in dim_toks)
    return normalize(raw.replace('\u2581',' '))
for tag in ('dual_M8','dual_U8'):
    print('===',tag)
    tot_commits=0; changed=0; unchanged=0; tot_word_edits=0; max_ed=0; per={}; per_utt_ed=[]
    for iid,r in raw['scenarios'][tag].items():
        # timeline: committed feed (by wall) / prov feed (by wall), then committed finish chunks in chunk order at final wall
        feed=[]
        for e in r['events']['committed']:
            if e['phase']=='feed': feed.append((e['wall_s'],0,e))
        for e in r['events']['prov']:
            if e['phase']=='feed': feed.append((e['wall_s'],1,e))
        feed.sort(key=lambda z:(z[0],z[1],z[2]['chunk']))
        fin=sorted([e for e in r['events']['committed'] if e['phase']=='finish'],key=lambda e:e['chunk'])
        timeline=[(w,o,e) for w,o,e in feed]+[(e['wall_s'],0,e) for e in fin]
        comm_pieces=[]; dim=[]; comm_after=0
        cm=0; ch=0; wedits=0; edlist=[]
        for w,o,e in timeline:
            if e['role']=='provisional':
                for t in e['tokens']:
                    if t['frame']>=comm_after:
                        dim.append((t['frame'],t['index'],t['piece']))
            else:
                # visible text before: comm_pieces + dim
                before=vis_text(comm_pieces, sorted(dim,key=lambda x:(x[0],x[1])))
                # commit
                comm_pieces += [t['piece'] for t in e['tokens']]
                comm_after=e['emitted_after']
                dim=[t for t in dim if t[0]>=comm_after]
                after=vis_text(comm_pieces, sorted(dim,key=lambda x:(x[0],x[1])))
                # restrict comparison to common prefix? full line before vs after includes new dim tail? At commit, before line already had entire dim tail (including tail chunk c+1 beyond committed_after), which stays same; committed tokens replace dim inrange, so full line diff equals word changes due to replacement at tail boundaries.
                ed=lev(before.split(), after.split())
                edlist.append(ed)
                if ed>0: ch+=1; wedits+=ed
                else: cm+=1
        per[iid]=(cm,ch,wedits,edlist)
        tot_commits+=cm+ch; changed+=ch; unchanged+=cm; tot_word_edits+=wedits; max_ed=max(max_ed,max(edlist or [0]))
        print(f'  {iid:20s} commits={cm+ch} unchanged={cm} changed={ch} word_edits_sum={wedits} edlist={edlist}')
    print(f'  TOTAL commits={tot_commits} unchanged={unchanged} ({unchanged/tot_commits:.1%}) changed={changed} ({changed/tot_commits:.1%}) word_edit_sum={tot_word_edits} mean_per_changed={tot_word_edits/max(1,changed):.2f} max={max_ed}')

