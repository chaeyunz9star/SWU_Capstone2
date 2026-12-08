"""Gemini integration: uses stage1 predictions and supplied RAG evidence only.
No gold labels, evaluation.json, training labels or retrieval evaluation files are read.
"""
from __future__ import annotations
import argparse, csv, getpass, hashlib, json, math, os, re, time
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
from prompt_template import LABELS, PROMPT_VERSION, SYSTEM_PROMPT, build_prompt, parse_json, validate

MODEL = 'gemini-3.5-flash-lite'
INTEGRATION_VERSION = PROMPT_VERSION + '-stage1-dev1'
PII = [r'(?<!\d)\d{6}\s*[-–]\s*[1-8]\d{6}(?!\d)', r'(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b', r'(?<!\d)(?:01[016789]|02|0[3-9]\d?)[-.\s]?\d{3,4}[-.\s]?\d{4}(?!\d)']

def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)

def load_input(path):
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    rows = data['records']
    if not rows or len({r['request_id'] for r in rows}) != len(rows):
        raise ValueError('records 없음 또는 request_id 중복')
    return rows

def routing(r, threshold):
    s = r['stage1']
    if s['hybrid_label'] not in LABELS: raise ValueError('1차 Hybrid 라벨 오류')
    p = s['probabilities']
    if set(p) != set(LABELS): raise ValueError('SetFit 확률 항목 오류')
    vals = [float(v) for v in p.values()]
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in vals): raise ValueError('SetFit 확률 오류')
    score = max(vals)
    reasons = []
    if s['hybrid_label'] == '검토필요': reasons.append('hybrid_review')
    if score < threshold: reasons.append('low_setfit_max_probability')
    return score, reasons

def evidence_list(result, as_of):
    # Draft adapter: final RAG JSON schema must be confirmed with the team.
    if isinstance(result, dict):
        result = next((result[k] for k in ('evidence','chunks','results','hits') if k in result), None)
    if not isinstance(result, list) or not result:
        raise ValueError('실제 rag_result 검색 청크 없음 또는 미지원 구조')
    day = date.fromisoformat(as_of)
    kinds = {'law':'법령','law_article':'법령','법령':'법령','법률':'법령','precedent':'판례','case':'판례','판례':'판례','interpretation':'행정해석','행정해석':'행정해석','guide':'가이드','guide_note':'가이드','가이드':'가이드','안내문':'가이드','안내자료':'가이드'}
    out, seen = [], set()
    for e in result:
        if not isinstance(e, dict): raise ValueError('청크 객체 필요')
        kind = kinds.get(e.get('source_type')) or kinds.get(e.get('kind')) or kinds.get(e.get('source_type_ko'))
        if not kind: raise ValueError('법적 근거 문서 유형 미확인 (템플릿 제외)')
        cid, body = e.get('chunk_id'), e.get('text')
        if not isinstance(cid,str) or not cid or not isinstance(body,str) or not body.strip(): raise ValueError('chunk_id/text 누락')
        if cid in seen: raise ValueError('검색 청크 ID 중복')
        seen.add(cid)
        effective, end = e.get('effective_date'), e.get('valid_until')
        if kind == '법령' and not effective: raise ValueError('법령 시행일 누락: '+cid)
        if effective and date.fromisoformat(effective) > day: raise ValueError('미래 시행 근거: '+cid)
        if end and date.fromisoformat(end) < day: raise ValueError('효력 종료 근거: '+cid)
        for field in ('interpretation_date','published_date'):
            if e.get(field) and date.fromisoformat(e[field]) > day: raise ValueError('미래 자료: '+cid)
        citation = e.get('citation') or ' '.join(str(e.get(k) or '') for k in ('law_name','article_no')).strip()
        if not citation: raise ValueError('출처 인용명 누락: '+cid)
        out.append({'chunk_id':cid,'kind':kind,'citation':citation,'text':body,
                    **{k:e[k] for k in ('law_name','article_no','effective_date','valid_until','source_url','score','interpretation_date','published_date') if k in e}})
    return out

def read_criteria(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return {(r['item_id'],r['contract_type']):{k:r[k] for k in ('required_slots','note')} for r in csv.DictReader(f)}

def make_prompt(r, criteria, evidence):
    s = r['stage1']
    row = {'contract_type':r['contract_type'],'item_id':r['item_id'],'item_name':r['item_name'],'clause_text':r['text']}
    c = criteria[(r['item_id'],r['contract_type'])]
    blanks = re.findall(r'_{2,}|\(\s*\)|\[\s*\]',r['text'])
    signals = {'blank_markers':', '.join(blanks), 'missing':', '.join(s.get('missing_slots',[]))}
    base = build_prompt(row,c,signals,evidence)
    # Both LLMs must receive this same addition for the integrated comparison.
    context = {'as_of':r['as_of'],'employee_count':r.get('context',{}).get('employee_count'),
               'hybrid_label':s['hybrid_label'],'setfit_label':s.get('setfit_label'),
               'setfit_probabilities':s['probabilities'],'rule_label':s.get('rule_label'),
               'flags':{k:s.get('flags',{}).get(k) for k in ('flag_missing','flag_ambiguous','flag_legal')},
               'missing_slots':s.get('missing_slots',[]),'fact_check_items':s.get('fact_check_items',[])}
    # Never pass entire rows, evaluation, or raw retrieval metadata to the model.
    extra = '\n\n[1차 분류 결과 및 검토 기준일 — 참고용, 정답 아님]\n'+dumps(context)
    extra += '\n[근거 메타데이터]\n'+dumps([{k:v for k,v in e.items() if k!='text'} for e in evidence])
    extra += '\n1차 결과는 정답이 아니다. 제공된 근거와 조항을 독립 검토한다. 근거 부족 시 사실확인 사항을 제시하고 위법 또는 적법을 단정하지 않는다. JSON 객체 하나만 출력한다.'
    return base + extra

def strict_validate(text, allowed):
    raw = parse_json(text)
    if not isinstance(raw,dict): return False,['JSON 객체 파싱 실패'],None
    required = {'label_status','risk_level','evidence_ids','missing_slots','rationale','fact_check_items','confidence'}
    issues = []
    if not required <= raw.keys(): issues.append('필수 필드 누락: '+str(sorted(required-raw.keys())))
    for k in ('evidence_ids','missing_slots','fact_check_items'):
        if not isinstance(raw.get(k),list) or not all(isinstance(v,str) for v in raw[k]): issues.append(k+' 형식 오류')
    conf = raw.get('confidence')
    if isinstance(conf,bool) or not isinstance(conf,(int,float)) or not math.isfinite(conf) or not 0 <= conf <= 1: issues.append('confidence 범위 오류')
    if issues: return False,issues,None
    ok, issues, clean = validate(raw, allowed)
    return bool(ok and clean and clean.get('evidence_id_valid') and not issues),issues,clean

def call_gemini(client, model, prompt):
    from google.genai import types, errors
    for attempt in range(5):
        try:
            start=time.monotonic()
            resp=client.models.generate_content(model=model,contents=prompt,config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT,temperature=0,response_mime_type='application/json'))
            usage=resp.usage_metadata
            return resp.text or '',round(time.monotonic()-start,2),{'input_tokens':getattr(usage,'prompt_token_count',None),'output_tokens':getattr(usage,'candidates_token_count',None)}
        except errors.APIError as exc:
            code=getattr(exc,'code',None)
            if code not in (429,500,503) or attempt==4: raise
            message=str(exc).lower()
            if code==429 and any(k in message for k in ('perday','per_day','per day','daily')): raise
            time.sleep(5*2**attempt)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,default=REPO_ROOT / 'data/rag/rag_input.json')
    ap.add_argument('--criteria',type=Path,default=REPO_ROOT / 'data/dataset/08_label_criteria.csv')
    ap.add_argument('--threshold',type=float,required=True,help='팀 합의 전 개발용 SetFit 최대확률 기준')
    ap.add_argument('--mode',choices=['plan','dry-run','run'],default='plan')
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--model',default=MODEL)
    ap.add_argument('--out',type=Path,default=REPO_ROOT / 'out/gemini_stage2_predictions.jsonl')
    args=ap.parse_args()
    if not 0<=args.threshold<=1 or args.limit<0: ap.error('threshold는 0~1, limit은 0 이상')
    rows=load_input(args.input)
    picked=[]
    for r in rows:
        score,reasons=routing(r,args.threshold)
        if reasons: picked.append((r,score,reasons))
    print(f'전체: {len(rows)} / 2차 후보: {len(picked)} / 1차 유지: {len(rows)-len(picked)}')
    print(f'선정 기준: Hybrid 검토필요 또는 SetFit 최대확률 < {args.threshold}')
    print(f'후보 중 rag_result 비어 있음: {sum(not r.get("rag_result") for r,_,_ in picked)}')
    if args.mode=='plan': return
    if args.limit: picked=picked[:args.limit]
    if not picked: return
    criteria=read_criteria(args.criteria)
    prepared=[]
    for r,score,reasons in picked:
        try: evidence=evidence_list(r.get('rag_result'),r['as_of']); prompt=make_prompt(r,criteria,evidence)
        except (ValueError,KeyError,TypeError) as e: raise SystemExit(f'{r["request_id"]}: {e}. 실제 RAG 출력 확인 필요.')
        if any(re.search(pattern,prompt) for pattern in PII): raise SystemExit(f'{r["request_id"]}: 비식별화 확인 필요')
        prepared.append((r,score,reasons,evidence,prompt))
    if args.mode=='dry-run':
        print('=== SYSTEM ===\n'+SYSTEM_PROMPT+'\n\n=== USER ===\n'+prepared[0][-1]); return
    from google import genai
    key=os.getenv('GEMINI_API_KEY') or getpass.getpass('Gemini API Key: ').strip()
    if not key: raise SystemExit('API 키 필요')
    client=genai.Client(api_key=key)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    done=set()
    if args.out.exists():
        for line in args.out.read_text(encoding='utf-8').splitlines():
            old=json.loads(line)
            if old.get('status')=='ok': done.add(old['cache_key'])
    with args.out.open('a',encoding='utf-8') as f:
        for i,(r,score,reasons,evidence,prompt) in enumerate(prepared,1):
            cache=hashlib.sha256(dumps([r['request_id'],args.model,INTEGRATION_VERSION,args.threshold,SYSTEM_PROMPT,prompt]).encode()).hexdigest()
            if cache in done: print(f'[{i}/{len(prepared)}] 저장된 결과 재사용'); continue
            allowed={e['chunk_id'] for e in evidence}
            raw,lat,usage=call_gemini(client,args.model,prompt)
            ok,issues,clean=strict_validate(raw,allowed)
            if not ok:
                raw,lat2,usage2=call_gemini(client,args.model,prompt+'\nJSON 형식과 제공된 근거 ID만 사용한다는 조건을 다시 확인하세요.')
                lat+=lat2
                usage={k:(usage[k]+usage2[k] if usage[k] is not None and usage2[k] is not None else None) for k in usage}
                ok,issues,clean=strict_validate(raw,allowed)
            rec={'request_id':r['request_id'],'cache_key':cache,'model':args.model,'prompt_version':INTEGRATION_VERSION,'threshold':args.threshold,'stage1_label':r['stage1']['hybrid_label'],'setfit_max_probability':score,'routing_reasons':reasons,'status':'ok' if ok else 'invalid_output','pred_label':clean['label_status'] if ok else None,'evidence_given':sorted(allowed),'output':clean if ok else None,'issues':issues,'latency':round(lat,2),**usage}
            f.write(dumps(rec)+'\n'); f.flush()
            print(f'[{i}/{len(prepared)}] {r["request_id"]} : {rec["stage1_label"]} → {rec["pred_label"] or rec["status"]}')
    print('저장:',args.out)

if __name__=='__main__': main()
