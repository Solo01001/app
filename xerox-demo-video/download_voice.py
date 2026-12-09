"""Downloads the Ukrainian Piper voice (speakers: lada=0, mykyta=1, tetiana=2) into ./voices."""
import os, urllib.request
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'voices')
os.makedirs(D, exist_ok=True)
B = 'https://huggingface.co/rhasspy/piper-voices/resolve/main/uk/uk_UA/ukrainian_tts/medium/uk_UA-ukrainian_tts-medium'
for ext, name in (('.onnx.json', 'uk.onnx.json'), ('.onnx', 'uk.onnx')):
    out = os.path.join(D, name)
    if not os.path.exists(out):
        print('downloading', name)
        urllib.request.urlretrieve(B + ext, out)
print('voice ready in', D)
