import json, os
from pathlib import Path
import numpy as np
OUT=Path(os.environ['LOCALAPPDATA'])/'Temp'/'opencode'/'provisional_display'
d=json.loads((OUT/'main_raw.json').read_text(encoding='utf-8'))
for tag, sc in d['scenarios'].items():
    print('===',tag)
    allms=[]; allcomb=[]
    for iid,r in sc.items():
        # chunk-bearing ticks grouped
        comb=[]; spike=[]
        for tr in r['ticks_with_chunks']:
            tot=sum(s['feed_ms'] for s in tr['streams']); comb.append(tot)
            if tot>800: spike.append((tr['tick'], round(tot,1), [(s['label'],round(s['feed_ms'],1),s['n_chunks']) for s in tr['streams']]))
        for lab,evs in r['events'].items():
            ms=[e['enc_ms'] for e in evs if e['phase']!='finish_after_final']
            allms+=ms
            print(f"  {iid:20s} {lab:9s} enc_ms n={len(ms)} mean={np.mean(ms):.1f} p50={np.median(ms):.1f} p95={np.percentile(ms,95):.1f} max={max(ms):.1f} tickcomb_max={max(comb) if comb else 0:.1f}")
        if spike: print('     spikes:',spike[:8])
        allcomb+=comb
    print(f"  OVERALL chunk_ms mean={np.mean(allms):.1f} p50={np.median(allms):.1f} p95={np.percentile(allms,95):.1f} max={max(allms):.1f}; combined tick max={max(allcomb):.1f}, p95={np.percentile(allcomb,95):.1f}")
