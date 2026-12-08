"""Development-only run with previously exported KURE-v1 rankings. No gold data read."""
from pathlib import Path
import argparse, collections, getpass, hashlib, json, os, re
from gemini_stage2 import (MODEL, SYSTEM_PROMPT, PII, routing, evidence_list,
    make_prompt, strict_validate, call_gemini, dumps)
from prompt_template import build_prompt
HERE=Path(__file__).resolve().parent.parent
VERSION='cached-dense-dev-v1'

def prepare(r, mode):
    ev=evidence_list(r['rag_result'], r['as_of'])
    if mode=='validation':
        prompt=make_prompt(r,{(r['item_id'],r['contract_type']):r['criteria']},ev)
    else:
        row={'contract_type':r['contract_type'],'item_id':r['item_id'],'item_name':r['item_name'],'clause_text':r['text']}
        prompt=build_prompt(row,r['criteria'],r['signals'],ev)
        prompt+='\n[검토 기준일] '+r['as_of']+'\n실제 1차 분류 결과는 제공되지 않았습니다. 조항 및 근거만 검토하고 근거 부족 시 필요한 사실을 명시하세요.'
    if any(re.search(p,r['text']) for p in PII): raise ValueError('조항 비식별화 확인 필요')
    return ev,prompt

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--set',choices=['validation','boundary'],default='validation')
    p.add_argument('--mode',choices=['plan','dry-run','run'],default='plan')
    p.add_argument('--threshold',type=float,default=.8)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--model',default=MODEL)
    a=p.parse_args()
    if not 0<=a.threshold<=1 or a.limit<0: p.error('threshold/limit 범위 오류')
    data=json.loads((HERE/'data'/'rag'/f'{a.set}_cached_dense.json').read_text(encoding='utf-8'))
    rows=data['records']; targets=[]; bypass=[]
    for r in rows:
        reasons=routing(r,a.threshold)[1] if a.set=='validation' else ['standalone_boundary']
        (targets if reasons else bypass).append(r)
    print(f'{a.set}: 전체 {len(rows)} / LLM 대상 {len(targets)} / 1차 유지 {len(bypass)}')
    print('검색: 저장된 KURE-v1 순위 + 기준일/계약유형 필터 (최대 5개 법령, Hybrid 아님)')
    print('공통 프롬프트 v1.1: 검토필요 우선; 최신 Claude의 빈칸 우선 결과와 조건 다름')
    if a.set=='boundary': print('주의: 실제 1차 결과 없음. 80건 독립 LLM 예비 실험; 최종 회귀 평가 아님.')
    if a.mode=='plan':
        print('근거 보유:',sum(bool(r['rag_result']) for r in targets),'/',len(targets)); return
    selected=targets[:a.limit] if a.limit else targets
    prepared=[]
    for r in selected:
        try:
            ev,prompt=prepare(r,a.set)
        except (ValueError,KeyError,TypeError) as ex:
            raise SystemExit(f'{r["request_id"]}: {ex}')
        cache=hashlib.sha256(dumps([VERSION,a.set,a.threshold,a.model,r['request_id'],SYSTEM_PROMPT,prompt]).encode()).hexdigest()
        prepared.append((r,ev,prompt,cache))
    if a.mode=='dry-run':
        if prepared: print('=== SYSTEM ===\n'+SYSTEM_PROMPT+'\n=== USER ===\n'+prepared[0][2])
        return
    outdir=HERE/'out'; outdir.mkdir(exist_ok=True)
    logfile=outdir/f'gemini_{a.set}_cached_dense.jsonl'
    done={}
    if logfile.exists():
        for line in logfile.read_text(encoding='utf-8').splitlines():
            old=json.loads(line)
            if old.get('status')=='ok': done[old['cache_key']]=old
    client=None; predictions={}
    with logfile.open('a',encoding='utf-8') as f:
        for i,(r,ev,prompt,cache) in enumerate(prepared,1):
            if cache in done:
                predictions[r['request_id']]=done[cache]; print(f'[{i}/{len(prepared)}] 재사용 {r["request_id"]}'); continue
            if client is None:
                from google import genai
                key=os.getenv('GEMINI_API_KEY') or getpass.getpass('Gemini API Key: ').strip()
                if not key: raise SystemExit('API 키 필요')
                client=genai.Client(api_key=key)
            allowed={e['chunk_id'] for e in ev}
            raw,lat,usage=call_gemini(client,a.model,prompt)
            ok,issues,clean=strict_validate(raw,allowed)
            if not ok:
                raw,lat2,u2=call_gemini(client,a.model,prompt+'\nJSON 필드와 근거 ID를 확인하세요.')
                lat+=lat2; usage={k:usage[k]+u2[k] if usage[k] is not None and u2[k] is not None else None for k in usage}
                ok,issues,clean=strict_validate(raw,allowed)
            rec={'request_id':r['request_id'],'item_id':r['item_id'],'cache_key':cache,'model':a.model,'experiment':VERSION,'status':'ok' if ok else 'invalid_output','stage1_label':r.get('stage1',{}).get('hybrid_label'),'pred_label':clean['label_status'] if ok else None,'output':clean if ok else None,'evidence_given':sorted(allowed),'issues':issues,'latency':lat,**usage}
            f.write(dumps(rec)+'\n'); f.flush(); predictions[r['request_id']]=rec
            print(f'[{i}/{len(prepared)}] {r["request_id"]}: {rec["stage1_label"] or "독립판정"} → {rec["pred_label"] or rec["status"]}')
    # Never silently treat missing LLM outputs as validated final predictions.
    final=[]
    for r in rows:
        rid=r['request_id']; baseline=r.get('stage1',{}).get('hybrid_label'); pred=predictions.get(rid)
        if r in bypass: status='bypass'; label=baseline
        elif pred and pred['status']=='ok': status='ok'; label=pred['pred_label']
        else: status=pred['status'] if pred else 'not_run'; label=None
        final.append({'request_id':rid,'item_id':r['item_id'],'stage1_label':baseline,'final_label':label,'status':status,'output':pred.get('output') if pred else None})
    counts=collections.Counter(x['final_label'] for x in final if x['final_label'])
    changes=[x for x in final if x['status']=='ok' and x['stage1_label'] and x['stage1_label']!=x['final_label']]
    report={'experiment':VERSION,'set':a.set,'model':a.model,'threshold':a.threshold,'retrieval':data['retrieval'],'total':len(rows),'llm_targets':len(targets),'llm_valid':sum(x['status']=='ok' for x in final),'bypass':len(bypass),'pending_or_invalid':sum(x['final_label'] is None for x in final),'label_counts':dict(counts),'changed':len(changes) if a.set=='validation' else None,'transitions':dict(collections.Counter(x['stage1_label']+' → '+x['final_label'] for x in changes)) if a.set=='validation' else None,'records':final}
    path=outdir/f'gemini_{a.set}_summary.json'; path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('라벨 분포:',dict(counts),'\n미완료/형식 오류:',report['pending_or_invalid'])
    if a.set=='validation': print('1차 대비 변경:',len(changes),'건 (유효 판정에 한함)')
    print('결과:',path)
if __name__=='__main__': main()
