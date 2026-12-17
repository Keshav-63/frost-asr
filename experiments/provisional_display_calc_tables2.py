import json, os, sys, numpy as np
from pathlib import Path
sys.path.insert(0, r'C:\Users\Keshav suthar\Desktop\frost-asr')
from frost.wer import corpus_wer, corpus_cer, normalize
OUT=Path(os.environ['LOCALAPPDATA'])/'Temp'/'opencode'/'provisional_display'
q=json.loads((OUT/'quality_raw.json').read_text(encoding='utf-8'))
for cfg in ('U24','M8','U8','M4','A0'):
    rows=q['main'][cfg]
    for label,sel in [('all6',rows),('long5',[r for r in rows if r['item_id']!='test-other:0'])]:
        p=corpus_wer([r['ref'] for r in sel],[r['text_streaming'] for r in sel]); c=corpus_cer([r['ref'] for r in sel],[r['text_streaming'] for r in sel])
        print(f'WER {cfg:3s} {label}: WER={p:.4f} CER={c:.4f} words={sum(len(normalize(r["ref"]).split()) for r in sel)}')
# normal timing estimates
raw=json.loads((OUT/'main_raw.json').read_text(encoding='utf-8'))
for tag in ('baseline','dual_M8','dual_U8'):
    items=raw['scenarios'][tag]; audio=sum(r['audio_s'] for r in items.values())
    for lab in (['committed'] if tag=='baseline' else ['committed','prov']):
        ms=[]; enc=0; dec=0; spikes=[]
        for iid,r in items.items():
            for e in r['events'][lab]:
                if e['phase']!='finish_after_final':
                    ms.append(e['enc_ms']); enc+=e['enc_s']; dec+=e['dec_s']
                    if e['enc_ms']>600: spikes.append(e['enc_ms'])
        arr=np.array(ms); clean=arr[arr<=600]; med=float(np.median(clean))
        est=enc - sum((s-med)/1000.0 for s in spikes)
        print(f'{tag:7s} {lab:9s}: raw enc_rtf={enc/audio:.4f} chunks mean={arr.mean():.1f} p95={np.percentile(arr,95):.1f} max={arr.max():.1f}; spikes={spikes}; normal_est enc_rtf={est/audio:.4f} clean mean={clean.mean():.1f} p95={np.percentile(clean,95):.1f} max={clean.max():.1f}')
