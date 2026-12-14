import json, sys
sys.path.insert(0, r"C:\Users\Keshav suthar\Desktop\frost-asr")
from frost.wer import wer, cer, normalize

FROST_FINAL = ("This one brand is finally fixing the biggest TV problem we all face "
    "This is called the Lumo Vision nine. It's a sixty five inch mini LED TV with fifty wd w loudspeakers, "
    "but that's not the crazy part. I'm sure you'll most of the TVs has sluggish UIs and it just takes forever "
    "to open an app or even search for something and this happens with not just affordable des but even the "
    "expensive ones, but this is supposed to fix just that. So this has got three GB lam, a fast sixty four GB "
    "DDR four storage and a fast media tech pentonic sevenar chips and number as side, this literally does not "
    "lag at all. The absolute crazy ast clicks rel just to the moment you press the buttons. So if you've ever "
    "used an Apple TV, this comes very close to that. You know what, drop your biggest TV problems and I'll "
    "tell you if this fixes that")

OFFLINE_REF = ("This one brand is finally fixing the biggest TV problem we all face.. This is called the Lumo "
    "Vision nine. It's a sixty five inch mini LED TV with fifty w loudspeakers, but that's not the crazy part. "
    "I I'm sure you'll agree most of the TV's have sluggish UIs and it just takes forever to open an app or even "
    "search for something and this happens with not just affordable TVs but even the expensive ones. but this is "
    "supposed to fix just that. So this has got three GB lam, a fast sixty four GB DDR four storage and a fast "
    "media tech pentonic seven hundred chips. And number the side, this literally does not lag at all. The app's "
    "open crazy fast clicks rel just to the moment you press the buttons. So if you've ever used an Apple TV, "
    "this comes very close to that. You know what, drop your biggest TV problems and I'll tell you if this fixes that")

ECO = open(r"C:\Users\Keshav suthar\AppData\Local\Temp\opencode\eco_live.txt", encoding="utf-16").read().strip()

def pair(name, ref, hyp):
    r = {"pair": name, "ref_words": len(normalize(ref).split()), "hyp_words": len(normalize(hyp).split()),
         "WER": round(wer(ref, hyp), 4), "CER": round(cer(ref, hyp), 4)}
    print(r)
    return r

out = {
    "note": "No human verbatim reference exists for this file. offline=whole-file Parakeet decode (same model -> streaming tax only); eco=tiny-eco independent model.",
    "pairs": [
        pair("frost_live vs offline_parakeet(same-model ref)", OFFLINE_REF, FROST_FINAL),
        pair("tiny_eco vs offline_parakeet(ref)", OFFLINE_REF, ECO),
        pair("frost_live vs tiny_eco(ref)", ECO, FROST_FINAL),
    ],
    "texts": {"frost_live_final": FROST_FINAL, "offline_parakeet": OFFLINE_REF, "tiny_eco": ECO},
}
p = r"C:\Users\Keshav suthar\Desktop\frost-asr\results\testing_video_eval.json"
json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("wrote", p)
