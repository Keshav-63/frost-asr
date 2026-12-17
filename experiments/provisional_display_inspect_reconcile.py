import json, os
from pathlib import Path
OUT=Path(os.environ['LOCALAPPDATA'])/'Temp'/'opencode'/'provisional_display'
d=json.loads((OUT/'analysis_main.json').read_text(encoding='utf-8'))
for tag in ('dual_M8','dual_U8'):
    print('===',tag)
    tot=0
    for iid,u in d['per_utt'][tag].items():
        rec=u['reconciliation']; c=rec['counts']
        n=sum(v for k,v in c.items() if k in ('clean_confirmed','clean_blank','corrected','missing','not_ready','extra_removed'))
        print(iid, 'committed_chunks',len(u['committed_tokens']), 'commits_total',rec['commits_total'],'cls_sum',n, dict(c))
        tot+=n
    print('sum cls',tot)
