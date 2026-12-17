import json, os
from pathlib import Path
OUT=Path(os.environ['LOCALAPPDATA'])/'Temp'/'opencode'/'provisional_display'
raw=json.loads((OUT/'main_raw.json').read_text(encoding='utf-8'))
q=json.loads((OUT/'quality_raw.json').read_text(encoding='utf-8'))
for cfg,tag,key in [('U24','baseline','committed'),('M8','dual_M8','prov'),('U8','dual_U8','prov')]:
    all_eq=True; details=[]
    for iid,r in raw['scenarios'][tag].items():
        paced = r['finish'][key]['provisional_text'] if key=='prov' else r['finish'][key]['text']
        # Unpaced dict: for M8/U8 text_streaming (provisional), U24 text_effective (committed)
        unp = next(x for x in q['main'][cfg] if x['item_id']==iid)
        u = unp['text_streaming'] if cfg!='U24' else unp['text_effective']
        eq = (paced==u)
        all_eq &= eq
        if not eq: details.append((iid, paced[:60], u[:60]))
    print(cfg, 'unpaced == paced:', all_eq, details[:2])
# frame grid and chunk token counts sanity: committed chunks vs prov chunks count per utt
for tag in ('dual_M8','dual_U8'):
    for iid,r in raw['scenarios'][tag].items():
        cg=r['finish']['committed']['chunk_grid']; pg=r['finish']['prov']['chunk_grid']
        assert len(cg)==len(pg), (tag,iid,len(cg),len(pg))
        for a,b in zip(cg,pg):
            assert (a['chunk'],a['emitted_before'],a['emitted_after'],a['core'],a['pos_core'])==(b['chunk'],b['emitted_before'],b['emitted_after'],b['core'],b['pos_core']), (tag,iid,a,b)
    print(tag, 'all chunk grids match: True')
