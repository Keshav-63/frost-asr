import json, sys
p=r'C:\Users\Keshav suthar\AppData\Local\Temp\opencode\provisional_display\smoke_raw.json'
d=json.load(open(p,encoding='utf-8'))
for sc, r in d['scenarios'].items():
    print('===', sc)
    for lab, evs in r['events'].items():
        for e in evs:
            print(lab, e['phase'], 'tick',e['tick'],'chunk',e['chunk'],'frames',e['emitted_before'],e['emitted_after'],'wall',e['wall_s'],'enc_ms',e['enc_ms'],'tok',e['n_tokens'], [ascii(t['piece']) for t in e['tokens']])
    for lab,fi in r['finish'].items():
        print(' FIN',lab,fi['role'],'final_wall',fi['wall_after_s'],'text',ascii(fi['text']),'prov',ascii(fi['provisional_text']),'nchunks',fi['n_chunks'],'tokens_stream',fi['n_streaming_tokens'], 'chunk_counts',fi['chunk_token_counts'])
        print('   grid', [(g['emitted_before'],g['emitted_after'],g['core'],g['T_new'],g['n_tokens']) for g in fi['chunk_grid']])
