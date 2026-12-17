import json, os
from pathlib import Path
OUT=Path(os.environ['LOCALAPPDATA'])/'Temp'/'opencode'/'provisional_display'
am=json.loads((OUT/'analysis_main.json').read_text(encoding='utf-8'))
raw=json.loads((OUT/'main_raw.json').read_text(encoding='utf-8'))
# per-utt first visual (baseline first_committed, dual first_visual)
print('item | dur | base_first | m8_first_prov | m8_first_vis | u8_first | base_lag_p50/p95 | m8_prov_lag_p50/p95 | u8_prov_lag_p50/p95 | commWER | m8WER | u8WER | m8_comm_baseline|u8_equal')
for iid in raw['scenarios']['baseline']:
    b=am['per_utt']['baseline'][iid]; m=am['per_utt']['dual_M8'][iid]; u=am['per_utt']['dual_U8'][iid]
    print(iid, f"{b['audio_s']:.2f}", round(b['first_committed_text_s'],3), m.get('first_prov_text_s'), m.get('first_visual_text_s'), u.get('first_visual_text_s'),
          f"{b['committed_tokens']['lag_wall_s']['p50']}/{b['committed_tokens']['lag_wall_s']['p95']}",
          f"{m['prov_tokens']['lag_wall_s'].get('p50')}/{m['prov_tokens']['lag_wall_s'].get('p95')}",
          f"{u['prov_tokens']['lag_wall_s'].get('p50')}/{u['prov_tokens']['lag_wall_s'].get('p95')}",
          b['committed_wer'], m['provisional_wer_full'], u['provisional_wer_full'], all(m['committed_equals_baseline'].values()), all(u['committed_equals_baseline'].values()))
# per-utt timing enc_rtf & tick combined
for tag in ('baseline','dual_M8','dual_U8'):
    print('--- timing', tag)
    for iid,r in raw['scenarios'][tag].items():
        u=am['per_utt'][tag][iid]; t=u['timing']
        labs=[l for l in ('committed','prov') if l in t]
        print(iid, 'enc_rtf', {l:round(t[l]['enc_rtf'],4) for l in labs}, 'total',t['total_enc_rtf'],'busy',t['worker_busy_rtf'],'chunk_ms',{l:(round(t[l]['chunk_enc_ms']['mean'],1),round(t[l]['chunk_enc_ms']['p95'],1),round(t[l]['chunk_enc_ms']['max'],1)) for l in labs},'comb',(round(t['combined_tick_feed_ms']['mean'],1),round(t['combined_tick_feed_ms']['p95'],1),round(t['combined_tick_feed_ms']['max'],1)),'overflow',t['ticks_over_1280ms'],'backlog',t['max_backlog_s'])
