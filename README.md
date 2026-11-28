# Titanic Feature Engineering Pipeline

Titanic 생존 예측 데이터로 **특성 공학(Feature Engineering) 전략에 따른 성능 차이**를 비교·분석한 프로젝트입니다.
EDA → 결측치 처리 → 인코딩 → 스케일링 → 파생 변수 → 변수 선택 → 모델 학습·평가 전 과정을 하나의 scikit-learn `Pipeline`으로 구현했습니다.

## 구조

```
titanic-fe-pipeline/
├── data/                  # Kaggle train.csv를 여기에 넣기 (저장소에는 포함하지 않음)
├── src/
│   ├── fe_pipeline.py     # 전체 실험 (EDA, 비교 실험, Feature Selection, GridSearchCV, 설명가능성)
│   └── make_report.py     # 결과 파일 → HTML/PDF 보고서
├── outputs/
│   ├── figures/           # EDA·실험·XAI 그림
│   ├── results/           # 실험 결과 CSV, summary.json
│   └── report.pdf         # 최종 보고서
└── requirements.txt
```

## 실행

```bash
pip install -r requirements.txt
# Kaggle에서 train.csv 다운로드 → data/train.csv
python src/fe_pipeline.py --data data/train.csv --out outputs      # 약 5~6분 (2 CPU)
python src/make_report.py --out outputs --github <저장소 URL> --author "<이름/학번>"
```

PDF 변환에는 Chrome/Chromium이 필요합니다. 없으면 `outputs/report.html`을 브라우저에서 열어 PDF로 인쇄하세요.
XGBoost·LightGBM·SHAP이 설치되어 있으면 모델 비교와 SHAP summary plot에 자동으로 포함됩니다.

## 실험 설계

| 실험 | 결측치 처리 | 인코딩 | 스케일링 | Feature Selection |
|---|---|---|---|---|
| Base | 없음 | 없음 | 없음 | X (결측·문자열 없는 수치형 4개만) |
| Exp-1 | Mean | One-Hot | Standard | X |
| Exp-2 | Median | Label(Ordinal) | MinMax | O (RF 중요도 Top-8) |
| Exp-3 | Most Frequent | One-Hot | Robust | O (RF 중요도 Top-8) |
| Exp-4 | GridSearchCV로 전처리 선택지 + 하이퍼파라미터 동시 탐색 | | | |

- 모델: LogisticRegression, RandomForest, HistGradientBoosting (+ XGBoost/LightGBM 선택)
- 평가: 학습 80%에 5-fold × 3회 반복 층화 CV, 테스트 20% 홀드아웃. Accuracy / Precision / Recall / F1 / ROC-AUC
- 단일 요소 비교(ablation): 결측치 4종, 인코딩 2종, 스케일링 4종, 파생 변수 7종(하나씩 추가)
- 변수 선택: RF Importance(SelectFromModel), SelectKBest(상호정보량), RFE — k 곡선 및 전/후 비교
- 설명 가능성: Permutation Importance(원본 컬럼 단위), MDI vs Permutation 비교, Partial Dependence

## 파생 변수

`Title`(이름 호칭), `FamilySize`, `IsAlone`, `FarePerPerson`, `AgeGroup`(결측은 Unknown), `HasCabin`, `Deck`.
모두 한 행의 값만으로 계산하는 사용자 정의 Transformer(`TitanicFeatureBuilder`)로 구현해 교차검증 중 데이터 누수가 없습니다.

재현성: 모든 난수에 `random_state=42`를 고정했습니다.
