# 근로MaiT (GeunroMaiT)

표준근로계약서 기반 근로계약 AI 에이전트 · 캡스톤디자인 최종 제출 저장소

근로계약서의 C01~C15 항목을 기준으로 조항 상태(정상·정보공백·모호·검토필요)를 판정하고, 법령 근거를 활용한 Gemini 2차 판정 및 근무 상황 상담을 지원한다. 법률 자문이나 적법성 확정을 대체하지 않는다.

> **제출 및 접근 범위:** 본 저장소는 제공된 원본·전처리 데이터와 정답을 포함하므로 팀원 및 평가자에게만 접근을 허용하는 Private 저장소를 전제로 한다. 개별 자료의 이용 조건과 팀원 공개 동의를 확인하기 전 공개 전환하지 않는다. 모델 가중치 및 API 키는 포함하지 않는다.

## 1. 제출 자료 안내

| 제출 항목 | 경로 |
|---|---|
| 최종 소스코드 및 README | [`src/`](src/), [`notebooks/`](notebooks/), [`requirements.txt`](requirements.txt), 본 문서 |
| 데이터 샘플·스키마·이용 조건 | [`data/`](data/), 본 문서 4절, [`데이터 이용 조건`](docs/데이터_이용_조건.docx) |
| 설계도·실행 화면·테스트 로그 | [`최종결과보고서`](docs/캡스톤디자인_최종결과보고서_수정.docx) (4·7·10·18쪽 설계도/그래프), [`evaluation/`](evaluation/) (실제 CLI 화면 캡처 미제공) |
| 외부 코드 및 AI 활용 내역 | [`외부 코드 및 AI 활용 내역`](docs/외부_코드_및_AI_활용_내역.docx) |

```text
GeunroMaiT/
├── README.md
├── requirements.txt
├── .gitignore
├── src/                        # Python 실행 코드 5개
├── notebooks/                  # 전처리·학습 Colab 2개
├── data/
│   ├── raw/                    # 원본 데이터 ZIP (원본 생성 소스·가이드 포함)
│   ├── dataset/                # CLI 실행용 KB, 매핑, 판정 기준 (원본 ZIP에서 추출)
│   ├── labor_contract_preprocessed_v1.2/  # train, validation, boundary, SQLite, README
│   └── rag/                    # 1차 분류 43건 + 저장된 검색 입력 43/80건
├── evaluation/
│   ├── stage1/                 # 배치별 성능 및 Validation 정답
│   ├── gemini/                 # 경계사례 판정/정답 비교, 2차 실험 보고서
│   └── logs/                   # 기존 Colab 텍스트 출력 및 이번 패키징 검증 로그
└── docs/                       # 보고서, 데이터 이용 조건, 외부 코드·AI 활용 내역
```

실행 후 생성되는 `out/`은 Git 추적 대상이 아니다. 기존 자료는 재현을 위해 그대로 보존하며, 실행 경로만 현재 폴더 구조에 맞췄다. 원본 ZIP 내부 데이터 생성 스크립트 9개도 포함되어 있다. 원본 ZIP은 학습 해시 일치 때문에 그대로 유지하고, CLI에 필요한 CSV 3개만 편의상 별도로 추출했다.

## 2. 구현 구조

```mermaid
flowchart TD
 A[원본 데이터] --> B[전처리 v1.2]
 B --> C[SetFit 학습 + Rule Engine]
 C --> D[Hybrid 1차 분류]
 D --> E[Validation 43건 rag_input]
 E -. 저장된 KURE 검색 근거로 개발 실험 .-> F[Gemini 2차 판정]
 H[계약서 또는 근무 상황] --> I[비식별화 + 경량 KB 검색]
 I --> J[Gemini 검토 및 상담]
 F --> K[판정 결과 검증]
 J --> K
```

| 소스 | 기능 |
|---|---|
| `notebooks/preprocess_labor_contract_v1_2_colab.ipynb` | 전처리, 그룹 분할, 슬롯 후보 추출·검증 |
| `notebooks/train_kure_setfit_hybrid_v1_0_final.ipynb` | KURE-v1 + SetFit, 규칙 엔진, 배치 2/4/8 비교 및 최적 모델 저장 |
| `src/mait_consult.py` | 통합 CLI, 문서 추출·비식별화, 근거 검증, 조항 2차 판정 및 상담 |
| `src/prompt_template.py` | 공통 프롬프트 v1.1, 출력 형식 검증 |
| `src/gemini_stage2.py` | 제공된 1차 결과·검색 근거의 Gemini 연동 |
| `src/run_gemini_fast.py` | 저장된 KURE-v1 검색 순위 기반 개발 실험 |
| `src/mait_ui.py` | 별도 Colab 위젯 UI (`launch(bot, ...)`), bot 구현은 미제공 |

최종 BM25+KURE-v1+RRF 검색기 소스는 제공되지 않았다. 2차 판정 개발 실험에는 저장된 dense 검색 결과를 사용했고, CLI 상담에는 경량 키워드 검색이 구현되어 있다. 신규 계약서 전문 검토는 Gemini가 15개 항목을 점검하는 별도 경로이며 SetFit을 직접 로드하는 구조가 아니다. 완전한 종단간 통합 검증으로 과장하지 않는다.

## 3. 실행 방법

### 3.1 CLI 및 저장된 검색 결과 기반 실험

Python 3.13(보고서 실험 환경) 또는 호환 환경에서 저장소 루트로 이동한다.

```bash
python -m pip install -r requirements.txt
python src/run_gemini_fast.py --set validation --mode plan
python src/run_gemini_fast.py --set validation --mode dry-run --limit 1
python src/run_gemini_fast.py --set boundary --mode plan
```

데이터를 추가로 복사하거나 압축 해제할 필요가 없다. `plan`은 호출 대상 확인, `dry-run`은 프롬프트 검증으로 API를 호출하지 않는다. 실제 호출은 다음과 같다.

```bash
python src/run_gemini_fast.py --set validation --mode run
python src/run_gemini_fast.py --set boundary --mode run
python src/mait_consult.py --mode consult
```

Gemini API 키는 `GEMINI_API_KEY` 환경변수 또는 비표시 입력으로 설정한다. 키를 파일이나 Git에 기록하지 않는다. 모델명 `gemini-3.5-flash-lite`는 제공 코드 그대로이며 실제 API 계정에서 사용 가능 여부 및 비용을 확인한다. 결과는 `out/`에 저장된다. 제공된 summary만으로는 원래 호출 로그를 캐시로 재사용할 수 없다.

### 3.2 1차–2차 연동 점검

```bash
python src/gemini_stage2.py --threshold 0.8 --mode plan
python src/gemini_stage2.py --input data/rag/validation_cached_dense.json --threshold 0.8 --mode dry-run --limit 1
python src/mait_consult.py --mode plan --threshold 0.8
python src/mait_consult.py --mode dry-run --input data/rag/validation_cached_dense.json --threshold 0.8 --limit 1
```

기본 `rag_input.json`은 검색 전 입력이므로 `rag_result`가 비어 있다. `gemini_stage2.py`의 실제 판정에는 검색 결과가 포함된 파일을 지정해야 한다. 2차 호출 조건은 Hybrid 검토필요 또는 SetFit 최대 확률 0.8 미만(개발 기준)이다. 나머지는 1차 결과를 유지한다. 실제 통합 시 검색기 출력 형식을 확인한 후 연결한다.

### 3.3 Colab에서 1차 모델 학습 재현

1. 저장소 전체를 Google Drive `MyDrive/GeunroMaiT/`에 복사하고 `notebooks/train_kure_setfit_hybrid_v1_0_final.ipynb`를 Colab으로 연다. GPU 런타임을 선택한다. 다른 폴더를 쓰면 `PROJECT_DIR`만 변경한다.
2. 원본 ZIP과 기존 전처리 폴더가 이미 포함되어 있어 전처리 노트북을 먼저 실행할 필요가 없다. 전처리 재실행 시 `BACKUP_EXISTING=True`를 설정하면 기존 폴더를 백업한다.
3. 학습 노트북은 Train 169건으로 Batch 2·4·8을 각각 학습하고 Validation 43건의 안전성 조건 및 Hybrid Macro F1로 선택한다. 경계사례 80건은 학습에 로드하지 않는다.
4. 결과는 `out/Hybrid_v1.0/{model_and_rules.zip,evaluation.json,rag_input.json}`에 저장된다. 기존 결과 폴더가 있으면 덮어쓰지 않는다. 기존 제출 자료(`data/rag/`, `evaluation/stage1/`)도 덮어쓰지 않는다.

기존 학습 모델 ZIP은 제공되지 않았다. 원본 Colab 출력의 크기 표시가 약 2,169.74MB이므로 Drive 별도 보관을 권장하며, 재사용할 경우 담당자가 공유 권한을 부여하고 `evaluation/stage1/evaluation.json`의 `archive_sha256` 및 내부 파일 해시를 확인한다. 가중치가 없어도 저장된 검색 결과 기반 개발 실험은 가능하다. 재학습 시 버전/GPU에 따라 동일 결과를 보장하지 않는다.

## 4. 데이터·스키마

| 경로/파일 | 규모 및 핵심 필드 |
|---|---|
| `data/raw/labor_contract_dataset_v0.8.1.zip` | 원본 라벨 515행, `07_rag_corpus.jsonl` 1,283청크, `05_legal_refs.csv`, 원본 README 및 라벨링 기준서 포함 |
| `data/labor_contract_preprocessed_v1.2/train.csv` | 169건: `text`, `label` |
| `.../validation.csv` | 43건: `text`, `label` |
| `.../boundary_test.csv` | 80건: `text`, `label` (평가 전용) |
| `.../reference.sqlite` | `model_row_map`, `clause_annotations`, `reference_files` 등. 전체 전처리 527행, 항목·계약 유형 및 품질/검증 기록 |
| `data/dataset/10_law_kb.csv` | 1,205청크, `rag_include=False` 8개 제외 시 1,197청크. `chunk_id`, `text`, `effective_date`, `valid_until`, `source_url` |
| `data/dataset/11_legal_ref_kb_map.csv` | 27행, `ref_id` 및 `kb_chunk_ids` |
| `data/dataset/08_label_criteria.csv` | 43행, `item_id`, `contract_type`, `required_slots`, `note` |
| `data/rag/rag_input.json` | Validation 43건, `request_id`, `text`, `item_id`, `contract_type`, `as_of`, `stage1`, `retrieval`, `rag_result`(null) |
| `data/rag/validation_cached_dense.json` | 43건, 1차 결과 + 저장된 검색 근거(42건 보유, 1건 빈 목록; 2차 대상 30건 모두 보유) |
| `data/rag/boundary_cached_dense.json` | 80건, 저장된 검색 근거, 실제 1차 결과 없음 |
| `evaluation/stage1/evaluation.json` | 배치별 비교, 학습 설정·버전, 정답 `answer_key`, 가중치 해시 |
| `evaluation/gemini/gemini_boundary_80_with_gold_labels.csv` | 경계사례 실제 정답 및 예측 비교 |

스키마 및 샘플은 실제 CSV·JSON, 전처리 README 및 최종보고서 4~5장을 참고한다. 검색 청크 필드는 `chunk_id`, `source_type`, `citation`, `text`, `law_name`, `article_no`, `effective_date`, `valid_until`, `source_url` 등이다. 05번 파일과 11번 파일은 검색 참조/매핑 자료이며 정답으로 사용하지 않는다. 기준일에 유효한 근거만 선택한다. **평가 정답, 학습 라벨, 경계사례 평가 CSV, 보고서를 RAG 인덱스나 LLM 프롬프트에 넣지 않는다.** 특히 저장소 전체를 통째로 인덱싱하지 않는다.

## 5. 성능 및 증빙

1차 평가 원본 `evaluation/stage1/evaluation.json`: Batch 2·4·8의 Hybrid Macro F1 및 안전성 지표 동률로 Batch 2 선정. SetFit 단독 지표는 배치에 따라 다르다.

| Validation 43건 | Accuracy | Macro F1 | 검토필요 Recall |
|---|---:|---:|---:|
| SetFit (Batch 2) | 74.42% | 77.01% | 58.33% |
| Rule Engine | 74.42% | 72.15% | 58.33% |
| Hybrid | 83.72% | 84.74% | 91.67% |
| Hybrid + 저장된 dense 근거 + Gemini | 90.70% | 90.08% | 91.67% |

Gemini Validation 수치는 `evaluation/gemini/Gemini_report.md` 보고값이다(30건 호출, 13건 1차 유지). Gemini 원본 Validation summary·호출 JSONL은 미제공이다. 경계사례 80건은 실제 1차 분류 없이 저장된 검색 근거로 Gemini 독립 판정하여 Accuracy 75.00%, Macro F1 69.76%, 검토필요 Recall 58.33%를 기록했다. CSV와 summary를 이용해 재계산 가능하다. 이는 전체 시스템의 테스트 점수가 아니다. Validation은 모델 선택에 사용했으며 경계사례는 과거 평가 이력이 있어 신규 독립 테스트셋이 아니다. 근거 ID 정합률과 법률 설명의 정확도는 별도 지표다.

`evaluation/logs/`의 Colab 로그는 첨부 원본 노트북의 stream/text/plain을 추출한 실제 기존 출력이며, 이번에 재학습하여 얻은 값이 아니다. 보고서 원본은 보존했다. 보고서의 기존 경로(`캡디2`, `out/` 등)는 본 README의 새 경로표로 대조한다. 보고서의 초기 다중 타깃 분류 결과와 최종 Batch 2 Hybrid 결과는 서로 다른 실험으로 구분한다.

## 6. 이용 조건 및 외부 기술

데이터 원천은 고용노동부 표준근로계약서·안내자료, 국가법령정보센터 법령·행정해석·판례 및 팀 구성 데이터다. 개별 출처 링크 및 권리 확인은 `docs/데이터_이용_조건.docx`와 원본 ZIP의 README/KB를 참고한다. 일괄 재배포 허락은 확인되지 않았다. 실계약서·개인 상담 기록과 API 키는 포함하지 않으며, 비식별화가 완전성을 보장하지 않는다. 외부 API에는 최소한의 비식별화된 정보만 전송한다.

외부 모델·라이브러리 및 AI 활용 범위, 라이선스와 확인 필요 사항은 `docs/외부_코드_및_AI_활용_내역.docx`에 정리되어 있다. KURE-v1 학습 commit과 실제 설치 버전은 평가 JSON에 기록되어 있다. 프로젝트 자체 공개 라이선스는 합의가 확인되지 않아 별도 부여하지 않았다.

## 7. 제출 시 남은 사항

- 최종 BM25+KURE-v1+RRF 검색기 소스 및 경계사례의 실제 1차→검색→2차 통합 평가 미제공.
- 모델 가중치 ZIP 별도 공유 필요. 보고서상 실제 화면 첨부 부분과 팀원별 역할은 보완 필요.
- Gemini Validation 결과 원본 및 Validation/Boundary API 호출 JSONL 미제공. 기존 결과를 새 로그로 가장하지 않는다.
- 데이터별 이용 조건 및 팀원별 외부 코드·AI 활용 범위 최종 확인 필요.

이번 통합 과정에서는 폴더 및 실행 경로를 변경하고, 노트북 출력/위젯 메타데이터를 분리했다. 분류·검색·판정 알고리즘, 평가 결과, 제출 문서 원본은 바꾸지 않았다. 검증 범위는 `evaluation/logs/repository_check.txt`를 참고한다. GPU 재학습 및 Gemini 실제 API 호출은 수행하지 않았다.
