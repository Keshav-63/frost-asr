import sys, time, os
from pathlib import Path
sys.dont_write_bytecode = True
TMP = Path(os.environ['LOCALAPPDATA']) / 'Temp' / 'opencode'
sys.path.insert(0, str(TMP / 'stateful_validate'))
import sv_lib as sv
t0=time.time()
for cn,on in [(3,2),(6,4)]:
    items = sv.load_libri_raw(cn,on)
    print(f'--- clean_n={cn} other_n={on} load_s={time.time()-t0:.1f}')
    for it in items:
        print(it['set'], it['idx'], f"{it['dur_s']:.2f}s", len(it['ref'].split()), 'words', it['ref'][:70])
    t0=time.time()
tv = sv.tv_item()
print('TV', f"{tv['dur_s']:.2f}s", len(tv['ref'].split()), 'words', tv['ref'][:80])
