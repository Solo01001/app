import json, sys, subprocess, numpy as np, re, os
from faster_whisper import WhisperModel
D=os.path.dirname(os.path.abspath(__file__))
S=json.load(open(f'{D}/script.json',encoding='utf-8'))
m=WhisperModel("small",device="cpu",compute_type="int8")
def norm(s): return re.sub(r"[^а-яіїєґ' ]","",s.lower().replace('’',"'")).split()
def lev(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        p,d[0]=d[0],i
        for j,y in enumerate(b,1): p,d[j]=d[j],min(d[j]+1,d[j-1]+1,p+(x!=y))
    return d[-1]
only=os.environ.get('ONLY')
for tag in sys.argv[1:]:
    E=N=0;bad=[]
    for vid,spec in S.items():
        if only and vid!=only: continue
        for seg in spec['segs']:
            raw=subprocess.run(["ffmpeg","-v","error","-i",f'{D}/{vid}/audio_{tag}/{seg["id"]}.wav',"-f","f32le","-ac","1","-ar","16000","-"],capture_output=True).stdout
            segs,_=m.transcribe(np.frombuffer(raw,np.float32),language="uk",beam_size=5)
            hyp=" ".join(s.text for s in segs)
            ref=norm(seg['say'].replace('Зірокс','')); h=norm(hyp.replace('Зірокс','').replace('Xerox',''))
            e=lev(ref,h);E+=e;N+=len(ref)
            if e>2: bad.append((vid,seg['id'],e,hyp.strip()))
    print(tag,'WER %.1f%%'%(100*E/N))
    for b in bad: print('  ',b)
