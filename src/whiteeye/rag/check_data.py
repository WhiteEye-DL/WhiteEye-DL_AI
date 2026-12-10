"""RAG 자료를 점검한다: 법령 조각(laws.jsonl)과 시험 질문(test_questions.jsonl).
사용: python src/whiteeye/rag/check_data.py   → 문제가 있으면 목록을 출력하고 종료 코드 1
"""
import json,re,sys,hashlib
from collections import Counter
from pathlib import Path
D=Path(__file__).resolve().parents[3]/'data/processed/rag'
load=lambda f:[json.loads(s) for s in (D/f).read_text('utf8').splitlines() if s.strip()]
h=lambda f:hashlib.sha256((D/f).read_bytes()).hexdigest()[:12]
L=load('laws.jsonl');Q=load('test_questions.jsonl');bad=[]
LAW={'FTRA_Act':'특정금융정보법','FTRA_Enf':'특정금융정보법 시행령','FTRA_Rep':'보고 및 감독규정','AML_CFT':'자금세탁방지 업무규정'}
NEED=['id','law','no','effective','chapter','article','title','part','parts','text','note']
# 법령 조각
ids=Counter(x['id'] for x in L);bad+=[f'id 중복 {i}' for i,n in ids.items() if n>1]
for x in L:
    i=x.get('id','?')
    if miss:=[k for k in NEED if k not in x]:bad.append(f'{i} 칸 없음 {miss}')
    for k in ['id','law','no','effective','article','text']:
        if not x.get(k):bad.append(f'{i} 빈 칸 {k}')
    m=re.fullmatch(r'(FTRA_Act|FTRA_Enf|FTRA_Rep|AML_CFT)-(제[0-9]+조(?:의[0-9]+)?)-([0-9]+)',i)  # 공통 스키마 doc_id 패턴과 같음
    if not m:bad.append(f'{i} id 형식');continue
    if LAW.get(m[1])!=x['law']:bad.append(f'{i} 법령코드와 법령명 불일치')
    if m[2]!=x['article'] or int(m[3])!=x['part'] or not 1<=x['part']<=x['parts']:bad.append(f'{i} id와 조항·조각 번호 불일치')
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}',x['effective']):bad.append(f'{i} 시행일 형식')
    if not x['text'].startswith(f"{x['law']} {x['article']}"):bad.append(f'{i} 본문 머리에 출처 없음')
    if len(x['text'])>1500:bad.append(f'{i} 조각이 너무 김 {len(x["text"])}자')
parts=Counter((x['law'],x['article']) for x in L)
bad+=[f'{a} 조각 수 불일치' for a,n in parts.items() if n!=next(x['parts'] for x in L if (x['law'],x['article'])==a)]
dup=Counter(x['text'] for x in L);bad+=[f'본문 중복 {n}개' for t,n in dup.items() if n>1]
if set(x['id'].split('-')[0] for x in L)-set(LAW):bad.append('국내 법령 4개 밖의 자료가 섞임')
# 시험 질문
B={x['id']:x for x in L};qid=Counter(q['id'] for q in Q)
bad+=[f'질문 id 중복 {i}' for i,n in qid.items() if n>1]
bad+=[f'질문 문구 중복 {t[:20]}' for t,n in Counter(q['question'] for q in Q).items() if n>1]
for q in Q:
    i=q['id'];s=q.get('split')
    if i.startswith('Q'):
        if s not in('dev','final'):bad.append(f'{i} 나누기 값 {s}')
        if not q['gold']:bad.append(f'{i} 정답 없음')
        if set(q['gold'])!=set(q['evidence']):bad.append(f'{i} gold와 evidence 불일치')
        for g in q['gold']:
            if g not in B:bad.append(f'{i} 없는 조각 {g}')
            elif q['evidence'][g] not in B[g]['text']:bad.append(f'{i} 근거 문구가 {g} 본문에 없음')
    elif i.startswith('N'):
        if s!='abstain' or q['gold'] or q['evidence']:bad.append(f'{i} 답 없는 질문 형식')
    else:bad.append(f'{i} 번호 형식')
    if q.get('answer','') and q['answer'] in q['question']:bad.append(f'{i} 질문에 정답 문구가 들어감')
sp=Counter(q['split'] for q in Q)
print(f"법령 조각 {len(L)}개(조항 {len(parts)}개) {dict(Counter(x['law'] for x in L))}")
print(f"질문 {len(Q)}개 {dict(sp)}, 버전 questions-{h('test_questions.jsonl')} / laws-{h('laws.jsonl')}, 정답 조각 연결 {sum(len(q['gold']) for q in Q)}개")
print('문제 없음' if not bad else '문제 '+str(len(bad))+'개:\n- '+'\n- '.join(bad))
sys.exit(1 if bad else 0)
