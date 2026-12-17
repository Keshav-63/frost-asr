import json, os
from pathlib import Path
OUT=Path(os.environ['LOCALAPPDATA'])/'Temp'/'opencode'/'provisional_display'
raw=json.loads((OUT/'main_raw.json').read_text(encoding='utf-8'))
for tag in ('dual_M8','dual_U8'):
    r=raw['scenarios'][tag]['tv:0']
    print('===',tag,'tv timeline (first 14 events + last 8)')
    evs=[]
    for lab in ('committed','prov'):
        for e in r['events'][lab]:
            if e['phase'] in ('feed',):
                evs.append((e['wall_s'], 0 if lab=='committed' else 1, lab, e))
    evs.sort(key=lambda z:(z[0],z[1]))
    for w,o,lab,e in evs[:14]:
        txt=''.join(t['piece'] for t in e['tokens']).replace('\u2581',' ').strip()
        print(f"  t={w:6.3f} {lab:9s} chunk={e['chunk']:2d} frames={e['emitted_before']:3d}-{e['emitted_after']:3d} ntok={e['n_tokens']:2d} enc={e['enc_ms']:6.1f}ms proc={e['proc_ms']:6.1f}ms core_end={e['audio_ready_s']-0.64:5.2f}s  text={txt[:60]!r}")
    print('  ...')
    for w,o,lab,e in evs[-8:]:
        txt=''.join(t['piece'] for t in e['tokens']).replace('\u2581',' ').strip()
        print(f"  t={w:6.3f} {lab:9s} chunk={e['chunk']:2d} frames={e['emitted_before']:3d}-{e['emitted_after']:3d} ntok={e['n_tokens']:2d} enc={e['enc_ms']:6.1f}ms proc={e['proc_ms']:6.1f}ms core_end={e['audio_ready_s']-0.64:5.2f}s  text={txt[:60]!r}")
    fc=r['finish']['committed']; print('  FINAL committed at', fc['wall_after_s'], 'nchunks',len(fc['chunk_grid']))
