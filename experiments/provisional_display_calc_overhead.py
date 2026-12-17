import json, os
from pathlib import Path
OUT=Path(os.environ['LOCALAPPDATA'])/'Temp'/'opencode'/'provisional_display'
raw=json.loads((OUT/'main_raw.json').read_text(encoding='utf-8'))
for tag in ('baseline','dual_M8','dual_U8'):
    print('===',tag)
    items=raw['scenarios'][tag]
    for lab in items['tv:0']['tick_totals']:
        tt={k:sum(r['tick_totals'][lab][k] for r in items.values()) for k in ('n_ticks','feed_ms_sum','chunk_tick_feed_ms_sum','nonchunk_tick_feed_ms_sum')}
        feed_enc=sum(e['enc_s']+e['dec_s'] for r in items.values() for e in r['events'][lab] if e['phase']=='feed')*1000
        fin_enc=sum(e['enc_s']+e['dec_s'] for r in items.values() for e in r['events'][lab] if e['phase']!='feed')*1000
        print(f' {lab}: feed_sum={tt["feed_ms_sum"]:.1f}ms feed_enc={feed_enc:.1f}ms feed_nonenc_overhead={tt["feed_ms_sum"]-feed_enc:.1f}ms ({(tt["feed_ms_sum"]-feed_enc)/75790*100:.2f}% audio) nonchunk_feed_sum={tt["nonchunk_tick_feed_ms_sum"]:.1f}ms chunk_tick_feed={tt["chunk_tick_feed_ms_sum"]:.1f}ms finish_chunks enc={fin_enc:.1f}ms')
