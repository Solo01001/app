import json, sys, subprocess, wave, os, re
from ukrainian_word_stress import Stressifier, StressSymbol
from piper import PiperVoice
from piper.config import SynthesisConfig
D=os.path.dirname(os.path.abspath(__file__))
speaker=int(sys.argv[1]) if len(sys.argv)>1 else 0
tag=sys.argv[2] if len(sys.argv)>2 else 'main'
ls=float(sys.argv[3]) if len(sys.argv)>3 else 1.05
only=sys.argv[4] if len(sys.argv)>4 else None
S=json.load(open(f'{D}/script.json',encoding='utf-8'))
st=Stressifier(stress_symbol=StressSymbol.CombiningAcuteAccent)
v=PiperVoice.load(f'{D}/voices/uk.onnx')
cfg=SynthesisConfig(speaker_id=speaker,length_scale=ls,noise_scale=float(os.environ.get("NS","0.6")),noise_w_scale=float(os.environ.get("NW","0.8")))
A='\u0301'
FIX={'кладемо':'кладе'+A+'мо','сорок':'со'+A+'рок','зірокс':'зі'+A+'рокс','одного':'одно'+A+'го','виходить':'вихо'+A+'дить','натискаємо':'натиска'+A+'ємо','автоподавач':'автоподава'+A+'ч','застосунок':'застосу'+A+'нок','скануємо':'скану'+A+'ємо','сканувати':'скану'+A+'вати','вмикаємо':'вмика'+A+'ємо','перевіряємо':'перевіря'+A+'ємо','обираємо':'обира'+A+'ємо'}
# Manual stresses: write '+' before the stressed vowel, e.g. "кладем+о".
# Words in stress.txt (one per line) apply to every video; '+' inside script.json "say" applies to that word within its segment.
def _plus(w): return re.sub(r"\+(\w)",lambda m:m.group(1)+A,w)
SF=os.path.join(D,'stress.txt')
if os.path.exists(SF):
    for line in open(SF,encoding='utf-8'):
        w=line.split('#')[0].strip().lower()
        if '+' in w: FIX[w.replace('+','')]=_plus(w)
def fix(t,extra={}):
    return re.sub(r"[\w'\u0301]+",lambda m:{**FIX,**extra}.get(m.group(0).replace(A,'').lower(),m.group(0)),t)
for vid,spec in S.items():
    if only and vid!=only: continue
    os.makedirs(f'{D}/{vid}/audio_{tag}',exist_ok=True)
    for seg in spec['segs']:
        say=seg['say'];man={w.replace('+','').lower():_plus(w.lower()) for w in re.findall(r"[\w'+]*\+[\w'+]*",say)}
        t=fix(st(say.replace('+','')),man).lower()
        t=re.sub(r'[«»"“”]','',t)
        out=f'{D}/{vid}/audio_{tag}/{seg["id"]}.wav'
        with wave.open(out,'wb') as w:
            v.synthesize_wav(t,w,syn_config=cfg)
        print(vid,seg['id'],'ok')
