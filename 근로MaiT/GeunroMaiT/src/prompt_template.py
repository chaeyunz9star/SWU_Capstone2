"""2차 판정 LLM 공통 프롬프트 · JSON 형식 (Claude · Gemini 같이 사용, 설계안 7.3)

Gemini 쪽도 이 파일의 build_prompt() · SYSTEM_PROMPT · validate()를 그대로 쓰면
두 모델이 '같은 입력 · 같은 출력 형식'으로 교차 판정할 수 있다.
"""
from __future__ import annotations

import json
import re

LABELS = ["정상", "모호", "정보공백", "검토필요"]
RISKS = ["낮음", "중간", "높음"]
PROMPT_VERSION = "v1.1"

SYSTEM_PROMPT = """당신은 표준근로계약서 조항을 점검하는 노동법 검토 보조자입니다.
조항 하나를 읽고, 라벨링 기준에 따라 라벨과 위험도를 판정하고, 제공된 근거 안에서만 이유를 설명합니다.

[라벨 정의]
- 정상: 필요한 정보가 구체적으로 적혀 있고 법적 문제 소지가 없음
- 모호: 값은 있으나 해석이 갈리거나, 회사가 일방적으로 정하거나 바꿀 수 있는 표현
- 정보공백: 계약 유형별 필수 정보(필수 슬롯)가 비어 있거나 빈칸 표식만 있음
- 검토필요: 강행규정 위반 소지가 있거나, 사실관계를 확인해야 적법 여부를 알 수 있음

[우선순위] 한 조항에 문제가 겹치면 하나만 고른다: 검토필요 > 정보공백 > 모호 > 정상

[위험도]
- 정상 → 낮음
- 정보공백 → 높음 (단, C12 사회보험은 중간)
- 모호 → 중간
- 검토필요 → 높음 (단, 사실관계에 따라 적법할 수 있으면 중간)
- 판단이 애매하면 더 높은 위험도를 고른다 (보수적 판정)

[주의]
- '○○', '[사업체명]', '[근로자명]'은 비식별화 표기이므로 값이 있는 것으로 본다.
- '근로기준법에서 정하는 바에 따라' 같은 법령 준용 문구는 객관 기준이므로 정상이다.
- 근거는 반드시 [제공된 근거]의 ID 중에서만 고른다. 목록에 없는 법 조문을 지어내지 않는다.
- 제공된 근거로 판단할 수 없으면 fact_check_items에 확인할 사실을 적는다.

[출력] 아래 JSON 객체 하나만 출력한다. 다른 글은 쓰지 않는다.
{
  "label_status": "정상 | 모호 | 정보공백 | 검토필요",
  "risk_level": "낮음 | 중간 | 높음",
  "evidence_ids": ["제공된 근거 ID", "..."],
  "missing_slots": ["비어 있는 필수 정보", "..."],
  "rationale": "판단 이유 (2~3문장, 근거 ID를 괄호로 인용)",
  "fact_check_items": ["근로자가 확인할 사실관계", "..."],
  "confidence": 0.0
}"""


def build_prompt(row: dict, criteria: dict, rule_signals: dict, evidence: list[dict]) -> str:
    """조항 1개에 대한 사용자 메시지. 라벨 · 근거 설명 등 정답 정보는 넣지 않는다."""
    ev_lines = []
    for e in evidence:
        body = re.sub(r"\s+", " ", e["text"])[:600]
        ev_lines.append(f"- [{e['chunk_id']}] ({e['kind']}) {e['citation']}\n  {body}")
    return f"""[계약 유형] {row['contract_type']}
[점검 항목] {row['item_id']} {row['item_name']}
[필수 정보(라벨 기준표)] {criteria.get('required_slots', '')}
[기준표 메모] {criteria.get('note', '')}

[조항 원문]
{row['clause_text'] or '(조항 없음 · 빈칸)'}

[규칙 신호(전처리)]
- 빈칸 표식: {rule_signals.get('blank_markers') or '없음'}
- 추출되지 않은 필수 정보 후보: {rule_signals.get('missing') or '없음'}

[제공된 근거]
{chr(10).join(ev_lines)}

위 조항을 판정하고 JSON만 출력하세요."""


def parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def validate(out: dict | None, allowed_ids: set[str]) -> tuple[bool, list[str], dict | None]:
    """JSON 형식 검증 + 근거 ID 정합성 검사 (설계안 FR-06 · NFR-05).
    반환: (형식 통과 여부, 문제 목록, 정리된 결과)"""
    if out is None:
        return False, ["JSON 파싱 실패"], None
    issues = []
    if out.get("label_status") not in LABELS:
        issues.append(f"label_status 값 오류: {out.get('label_status')}")
    if out.get("risk_level") not in RISKS:
        issues.append(f"risk_level 값 오류: {out.get('risk_level')}")
    ids = out.get("evidence_ids") or []
    if not isinstance(ids, list):
        issues.append("evidence_ids가 목록이 아님")
        ids = []
    bad = [i for i in ids if i not in allowed_ids]
    if bad:
        issues.append(f"제공되지 않은 근거 ID: {bad}")
    for k in ("missing_slots", "fact_check_items"):
        if not isinstance(out.get(k, []), list):
            issues.append(f"{k}가 목록이 아님")
    if not isinstance(out.get("rationale", ""), str) or not out.get("rationale"):
        issues.append("rationale 없음")
    ok = not [i for i in issues if not i.startswith("제공되지 않은")]
    clean = dict(out)
    clean["evidence_ids"] = [i for i in ids if i in allowed_ids]
    clean["evidence_id_valid"] = not bad
    return ok, issues, clean
