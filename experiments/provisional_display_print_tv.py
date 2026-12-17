import json, os, sys
from pathlib import Path
sys.path.insert(0, r'C:\Users\Keshav suthar\Desktop\frost-asr')
from frost.wer import normalize, wer
OUT=Path(os.environ['LOCALAPPDATA'])/'Temp'/'opencode'/'provisional_display'
raw=json.loads((OUT/'main_raw.json').read_text(encoding='utf-8'))
for tag in ('baseline','dual_M8','dual_U8'):
    print('===',tag,'TV committed/prov')
    r=raw['scenarios'][tag]['tv:0']
    fc=r['finish']['committed']
    print('COMMITTED:',fc['text'])
    if 'prov' in r['finish']:
        print('PROV FEB:',r['finish']['prov']['provisional_text'])
    print()
