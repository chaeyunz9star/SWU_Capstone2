# labor_contract_preprocessed_v1.2 — compact edition

기존 v1.2와 같은 전처리·라벨·분할을 유지한 정리본입니다. 원본 v0.8.1과 법령 RAG 자료는 수정하지 않았습니다.

## 파일 구성
- train.csv : SetFit 학습 169건
- validation.csv : 개발 검증 43건
- boundary_test.csv : 모델 및 규칙 확정 후 평가 80건
- reference.sqlite : 문서/슬롯/검수/기준표/전체 라벨 및 품질 보고서. 모델 입력으로 사용하지 마세요.
- README.md : 이 안내

## 학습
CSV는 text, label 두 컬럼만 포함합니다. 기존 라벨 매핑: 정상=0, 정보공백=1, 모호=2, 검토필요=3. 학습 쌍은 train에서만 생성하세요. 전체 마스터를 다시 무작위 분할하지 마세요. 이전 경계사례 학습 체크포인트는 재사용하지 마세요. 이미 경계사례를 이용해 모델·규칙을 튜닝했다면 새로운 미공개 최종 평가셋이 필요합니다.

## 검수/규칙 엔진 자료 조회
```python
import sqlite3
import pandas as pd
with sqlite3.connect('reference.sqlite') as con:
    tables = pd.read_sql_query("SELECT name, type FROM sqlite_master WHERE type IN ('table','view') ORDER BY name", con)
    annotations = pd.read_sql_query("SELECT * FROM clause_annotations WHERE split = 'train'", con)
    slots = pd.read_sql_query("SELECT * FROM slot_extraction_values WHERE split = 'train'", con)
    document_segments = pd.read_sql_query('SELECT * FROM document_segments', con)
    report = pd.read_sql_query("SELECT content FROM reference_files WHERE name = 'preprocessing_quality_report.json'", con)
```

주요 테이블: clause_annotations(527건), original_clauses, contracts, item_taxonomy, label_criteria, rule_overrides, documents(447건), document_segments, document_item_groups, document_item_coverage, document_gold_annotations, slot_extraction_values, slot_extraction_summary, item_link_audit, model_row_map, review_candidates, c13_synthetic_additions, reference_files. 중복된 분할별 annotation/manifest/누락조항 자료는 SQL view로 제공: split_manifest, train_annotations, validation_annotations, boundary_test_annotations, missing_clause_rule_cases. model_row_map의 row_index는 각 CSV의 0부터 시작하는 데이터 행 번호입니다.

## 전처리 재현
별도 제공한 preprocess_labor_contract_v1_2.py는 기존 전처리/분할/회귀검사/정리 코드를 하나로 통합한 실행 파일입니다. Python 3, pandas 2.2.3, numpy 2.3.5 환경에서 실행하세요.
```bash
python -m pip install pandas==2.2.3 numpy==2.3.5
python preprocess_labor_contract_v1_2.py --input-dir labor_contract_dataset_v0.8.1.zip --output-dir reproduced_v1.2
```
입력은 원본 ZIP 또는 압축 해제 폴더입니다. 출력 경로는 비어 있어야 합니다. 기존 v1.2 결과 폴더를 재정리할 때는 --compact-existing 경로를 대신 사용할 수 있습니다.

## 제한사항
- 같은 해시/표현변형 계보 교차 0건; 모든 의미적 유사성의 제거를 보장하지 않습니다.
- 학습/검증 전체 359/88건 중 중복과 완전 공란을 제거해 모델용 169/43건으로 구성했습니다. 공란 3건은 missing_clause_rule_cases 뷰에서 조회합니다.
- 문서 447건은 표준 조항을 공유하는 합성 문서로 독립 문서 평가셋이 아닙니다. 문서/슬롯 정답을 모델 입력에 섞지 마세요.
- 기존 법적 라벨과 C13/C14 신규 후보는 수동 검수 필요. 신규 후보 6건은 학습에 포함하지 않습니다.
- 회귀검사 19개는 전처리 검사이며 모델 성능/법적 정확성 평가가 아닙니다. 원본 RAG는 별도 사용하고 시행일 기준으로 필터링하세요.
- reference_files 테이블에 기존 README, 상세 품질 보고서, 회귀 테스트 로그 및 requirements를 그대로 보관합니다.
