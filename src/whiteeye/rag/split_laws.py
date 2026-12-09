"""법규 4개의 본문을 조항별로 나눈다. (부칙·별지, 삭제된 조항, 기준일에 아직 시행되지 않은 개정 조항, 카지노 전용인 업무규정 제2편(제88~149조)은 제외)
1,000자를 넘는 조항은 항(①②…) 단위로 묶어 나누고, 조항 번호와 제목을 조각마다 붙인다.
사용: python src/whiteeye/rag/split_laws.py   → data/processed/rag/laws.jsonl
"""
import re,json
from pathlib import Path
R=Path(__file__).resolve().parents[3];MAX=1000;TODAY=(2026,12,9)
LAWS=[('FTRA_Act','특정금융정보법','법률 제21857호','2026-10-02'),('FTRA_Enf','특정금융정보법 시행령','대통령령 제36902호','2026-12-03'),
      ('FTRA_Rep','보고 및 감독규정','금융정보분석원고시 제2026-3호','2026-10-02'),('AML_CFT','자금세탁방지 업무규정','금융정보분석원고시 제2025-2호','2026-01-22')]
def read(f):
    t=f.read_bytes().decode('latin1')
    t=re.sub(r"\\u(-?\d+) ?(?:\\'[0-9a-fA-F]{2}|\?)?",lambda m:chr(int(m[1])%65536),t)
    t=re.sub(r"(?:\\'[0-9a-fA-F]{2})+",lambda m:bytes.fromhex(m[0].replace("\\'","")).decode("cp949","replace"),t)
    t=re.sub(r'[\r\n]','',t);t=re.sub(r'\\(?:par|line|row|cell)(?![a-z]) ?','\n',t)
    t=re.sub(r'\\[a-z]+-?\d* ?|[{}]','',t);t=re.sub(r'[0-9a-fA-F]{200,}','',t)
    t=re.sub(r'\n\s*\n+','\n',t);a=re.search(r'\n\s*제1조\s*\(',t).start()
    return t[a:a+re.search(r'\n\s*부칙',t[a:]).start()]+'\n'
HEAD=re.compile(r'\n\s*(제\d+조(?:의\d+)?)\s*(?:\(([^\n]*?)\)(?=\s|①|$)|(<?삭\s?제>?))')
CH=re.compile(r'^\s*제\d+(?:장|절|관)(?:의\d+)?\s.*$')
out=[];rep=[];future=[];casino=0
for key,law,no,eff in LAWS:
    body=read(next((R/'data/raw/laws').glob(key+'*.doc')));H=list(HEAD.finditer(body));chap='';n=0;dele=0
    for i,m in enumerate(H):
        seg=body[m.start():H[i+1].start() if i+1<len(H) else len(body)].strip();lines=seg.split('\n');tail=[x for x in lines[1:] if CH.match(x)]
        text='\n'.join(x.strip() for x in lines if not CH.match(x) or x is lines[0]);mine=chap
        if tail:chap=tail[-1].strip()
        if m[3] or len(text.strip().split('\n'))==1 and re.search(r'^[^\n]*<\s*삭\s?제\s*>\s*$',text.split('\n')[0]):dele+=1;continue
        if key=='AML_CFT' and 88<=int(re.match(r'제(\d+)',m[1])[1])<=149:casino+=1;continue
        w=re.search(r'\[시행일:?\s*(\d+)\.\s*(\d+)\.\s*(\d+)',text)
        if w and tuple(map(int,w.groups()))>TODAY:future.append((law,m[1],m[2],sum(h[1]==m[1] for h in H)));continue
        text=re.sub(r'\s{3,}제\d+(?:장|절|관)\s[^\n]*$','',text,flags=re.M);text=re.sub(r'\n\[(?:본조|제목|전문|종전)[^\n]*','',text)
        art=m[1];title=m[2];n+=1
        parts=[text]
        if len(text)>MAX:
            ps=[p for p in re.split(r'\n(?=[①-⑳]|\d+(?:의\d+)?\. )' if len(re.findall('[①-⑳]',text))<2 else r'(?:\n|(?<=\) ))(?=[①-⑳])',text) if p.strip()];parts=[];cur=''
            for p in ps:
                if cur and len(cur)+len(p)>MAX:parts.append(cur);cur=p
                else:cur=cur+('\n' if cur else '')+p
            parts.append(cur)
        for j,p in enumerate(parts):
            p=re.sub(r'\s*<(?:개정|신설)[^>]*>','',p);h=f'{law} {art}({title})'
            out.append(dict(id=f'{key}-{art}-{j+1}',law=law,no=no,effective=eff,chapter=mine,article=art,title=title,part=j+1,parts=len(parts),text=(h+'\n' if j else law+' ')+p.strip()))
    rep.append((law,n,dele,sum(x['law']==law for x in out)))
# 업무규정 부칙(제2024-2호): 제5조제2항제5호가목의 개정규정은 고시 후 2년 6개월 뒤(2027-05-12 무렵) 시행
for x in out:
    x['note']='제2항제5호가목의 개정규정은 아직 시행 전(2027년 5월 무렵 시행)' if x['law']=='자금세탁방지 업무규정' and x['article']=='제5조' else ''
f=R/'data/processed/rag/laws.jsonl';f.write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in out),'utf8')
for r in rep:print('%s: 조항 %d개(삭제 %d개 제외), 조각 %d개'%r)
print('전체',len(out),'가장 긴 조각',sorted((len(x['text']),x['id']) for x in out)[-5:])

print('카지노 전용이라 제외',casino)
print('시행 전이라 제외(법, 조항, 제목, 실린 횟수)',future)
