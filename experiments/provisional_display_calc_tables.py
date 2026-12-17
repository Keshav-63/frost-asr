import json, os, sys, numpy as np
from pathlib import Path
sys.path.insert(0, r'C:\Users\Keshav suthar\Desktop\frost-asr')
from frost.wer import corpus_wer, wer, normalize
OUT=Path(os.environ['LOCALAPPDATA'])/'Temp'/'opencode'/'provisional_display'
raw=json.loads((OUT/'main_raw.json').read_text(encoding='utf-8'))
# baseline clean first text stats
items=raw['scenarios']['baseline']
for tag in raw['scenarios']:
    print('===',tag)
    firsts={}
    for iid,r in raw['scenarios'][tag].items():
        # first visual = min token wall among feed events (committed+prov feed)
        walls=[]
        for lab,evs in r['events'].items():
            for e in evs:
                if e['phase']=='feed' and e['n_tokens']>0: walls.append(e['wall_s'])
        firsts[iid]=min(walls) if walls else None
    long=[v for k,v in firsts.items() if k!='test-other:0']
    print(' first per utt:',{k:round(v,3) if v else v for k,v in firsts.items()})
    print(' 5 long clips mean/p50:',round(np.mean(long),3),round(np.median(long),3),' 6 clips mean/p50:',round(np.mean([v for v in firsts.values() if v is not None]),3),round(np.median([v for v in firsts.values() if v is not None]),3))
    # timing clean stats
    audio=sum(r['audio_s'] for r in raw['scenarios'][tag].values())
    for lab in (['committed'] if tag=='baseline' else ['committed','prov']):
        ms=[]; enc=0; dec=0
        for r in raw['scenarios'][tag].values():
            for e in r['events'][lab]:
                if e['phase']!='finish_after_final':
                    ms.append((e['enc_ms'],e['chunk'],r['item_id']))
                    enc+=e['enc_s']; dec+=e['dec_s']
        arr=np.array([x[0] for x in ms]); mx=arr.max(); med=np.median(arr)
        print(f' {lab}: enc_rtf {enc/audio:.4f} e2e {(enc+dec)/audio:.4f} chunk n={len(arr)} mean={arr.mean():.1f} p50={med:.1f} p95={np.percentile(arr,95):.1f} max={mx:.1f} min={arr.min():.1f}')
        # exclude spikes > 600ms
        clean=arr[arr<=600]
        est_enc=(enc - (arr[arr>600]-np.median(clean)).sum())/audio
        print(f'   excl>600 n={len(clean)} mean={clean.mean():.1f} p95={np.percentile(clean,95):.1f} max={clean.max():.1f}; est normal enc_rtf~{est_enc:.4f}')
    # combined ticks clean
    comb=[]
    for r in raw['scenarios'][tag].values():
        for tr in r['ticks_with_chunks']:
            comb.append(sum(s['feed_ms'] for s in tr['streams']))
    arr=np.array(comb); clean=arr[arr<=1280]
    print(f' combined ticks n={len(arr)} mean={arr.mean():.1f} p50={np.median(arr):.1f} p95={np.percentile(arr,95):.1f} max={arr.max():.1f}; excl>1280 n={len(clean)} mean={clean.mean():.1f} p50={np.median(clean):.1f} p95={np.percentile(clean,95):.1f} max={clean.max():.1f}')
# WER excluding short clip
q=json.loads((OUT/'quality_raw.json').read_text(encoding='utf-8'))
for cfg in ('U24','M8','U8','M4','A0'):
    rows=q['main'][cfg]
    for label,sel in [('all6',rows),('long5',[r for r in rows if r['item_id']!='test-other:0'])]:
        p=corpus_wer([r['ref'] for r in sel],[r['text_streaming'] for r in sel])
        c=corpus_cer([r['ref'] for r in sel],[r['text_streaming'] for r in sel])
        print(f'WER {cfg} {label}: WER={p:.4f} CER={c:.4f} words={sum(len(normalize(r["ref"]).split()) for r in sel)}')
# events count/correctness
print('all committed equality:', {tag: all(json.loads((OUT/'analysis_main.json').read_text(encoding='utf-8'))['per_utt'][tag][iid].get('committed_equals_baseline',{}).get('tokens',True) for iid in raw['scenarios'][tag]) for tag in ('dual_M8','dual_U8')})
