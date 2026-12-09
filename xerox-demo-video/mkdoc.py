import json,os
D=os.path.dirname(os.path.abspath(__file__))
S=json.load(open(f'{D}/script.json',encoding='utf-8'))
names={'intro':'Заставка','problem':'Проблема','problem2':'Проблема','solution':'Рішення','device':'На пристрої (запис з Remote Control Panel)','result':'Результат','tip':'Порада'}
out=['# Сценарії демо-відео: офісні процеси на пристроях Xerox','', 'Формат: 1920×1080, 30 кадрів/с, українська озвучка і субтитри. Таймінг взято з чорнового рендеру.','']
for vid,sp in S.items():
    pl=json.load(open(f'{D}/{vid}/plan.json',encoding='utf-8'))
    out+=[f'## {sp["title"]}: {sp["subtitle"]}',f'Тривалість: {pl["total"]:.0f} с.','', '| Час | Сцена | Що на екрані | Озвучка |','|---|---|---|---|']
    for s in pl['segs']:
        scr=s.get('step') or s.get('text') or sp['title']
        say=s['say'].replace('+','').replace('Зірокс','Xerox').replace('пі ді еф','PDF').replace('ван тач','1-Touch')
        m,sec=divmod(int(s['start']),60)
        out.append(f'| {m}:{sec:02d} | {names[s["scene"]]} | {scr} | {say} |')
    m,sec=divmod(int(pl['outroStart']),60)
    out.append(f'| {m}:{sec:02d} | Фінал | Більше покрокових сценаріїв у базі знань | без озвучки |')
    out.append('')
open(f'{D}/out/scenarii.md','w',encoding='utf-8').write('\n'.join(out))
print('ok')
