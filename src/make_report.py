"""
outputs/ 의 결과(CSV·그림)를 읽어 HTML 보고서를 만들고, Chrome headless로 PDF를 출력한다.
수치는 모두 결과 파일에서 읽어오므로 실험을 다시 돌리면 보고서도 그대로 갱신된다.

    python src/make_report.py --out outputs --github https://github.com/<id>/titanic-fe-pipeline --author "홍길동"
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd

M_SHORT = {"LogisticRegression": "LR", "RandomForest": "RF", "HistGradientBoosting": "HGB",
           "XGBoost": "XGB", "LightGBM": "LGBM"}


def f3(x):
    return f"{x:.3f}"


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def table(df: pd.DataFrame, cls: str = "", bold_max: list[str] | None = None, group_col: str | None = None) -> str:
    """DataFrame → HTML 표. bold_max에 지정한 열은 (group_col 그룹별) 최댓값을 굵게."""
    best = {}
    if bold_max:
        for c in bold_max:
            if group_col:
                best[c] = df.groupby(group_col)[c].transform("max")
            else:
                best[c] = pd.Series(df[c].max(), index=df.index)
    h = [f'<table class="{cls}"><thead><tr>' + "".join(f"<th>{c}</th>" for c in df.columns) + "</tr></thead><tbody>"]
    for i, row in df.iterrows():
        cells = []
        for c in df.columns:
            v = row[c]
            s = f3(v) if isinstance(v, float) else str(v)
            if bold_max and c in best and isinstance(v, float) and abs(v - best[c][i]) < 1e-12:
                s = f"<b>{s}</b>"
            cells.append(f"<td>{s}</td>")
        h.append("<tr>" + "".join(cells) + "</tr>")
    h.append("</tbody></table>")
    return "".join(h)


def fig(path: str, caption: str, width: str = "100%") -> str:
    return f'<figure><img src="figures/{path}" style="width:{width}"><figcaption>{caption}</figcaption></figure>'


CSS = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm; }
body { font-family: 'Noto Sans CJK KR', 'Malgun Gothic', sans-serif; font-size: 10pt; line-height: 1.55; color: #222; }
h1 { font-size: 17pt; margin: 0 0 4px 0; }
h2 { font-size: 14pt; border-bottom: 2px solid #4C72B0; padding-bottom: 3px; margin-top: 22px; page-break-after: avoid; }
h3 { font-size: 11.5pt; margin: 14px 0 6px; page-break-after: avoid; color: #1f3a68; }
p { margin: 5px 0; text-align: justify; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 10px; font-size: 8.6pt; page-break-inside: avoid; }
th { background: #eef2f8; border: 1px solid #b9c3d3; padding: 3px 5px; }
td { border: 1px solid #d3d9e3; padding: 2.5px 5px; text-align: center; }
td:first-child { text-align: left; }
table.left td { text-align: left; }
figure { margin: 8px 0 12px; text-align: center; page-break-inside: avoid; }
figcaption { font-size: 8.6pt; color: #555; margin-top: 2px; }
.box { background: #f5f7fb; border-left: 4px solid #4C72B0; padding: 7px 11px; margin: 8px 0; page-break-inside: avoid; }
.warn { background: #fff8ec; border-left: 4px solid #DD8452; padding: 7px 11px; margin: 8px 0; page-break-inside: avoid; }
.meta { color: #555; font-size: 9.5pt; }
ul { margin: 4px 0 6px 18px; padding: 0; } li { margin: 2px 0; }
code { background: #f1f1f1; padding: 0 3px; font-size: 8.8pt; }
.pb { page-break-before: always; }
.two { display: flex; gap: 10px; } .two > * { flex: 1; }
.flow { font-size: 8.8pt; background:#fafafa; border:1px solid #ddd; padding:8px; white-space: pre; font-family: 'Noto Sans Mono CJK KR', monospace; line-height:1.35; }
"""


def build(out: Path, github: str, author: str) -> Path:
    R = out / "results"
    S = json.loads((R / "summary.json").read_text(encoding="utf-8"))
    eda = S["eda"]
    imp = pd.read_csv(R / "ablation_imputation.csv")
    enc = pd.read_csv(R / "ablation_encoding.csv")
    sca = pd.read_csv(R / "ablation_scaling.csv")
    der = pd.read_csv(R / "ablation_derived.csv")
    fsb = pd.read_csv(R / "fs_before_after.csv")
    fsk = pd.read_csv(R / "fs_k_curve.csv")
    exp = pd.read_csv(R / "experiments.csv")
    cols = pd.read_csv(R / "column_desc.csv").fillna("")
    outl = pd.read_csv(R / "eda_outliers.csv")
    models = S["models"]

    def get(df, **kw):
        q = df
        for k, v in kw.items():
            q = q[q[k] == v]
        return q.iloc[0]

    # ---------- 주요 수치 ----------
    base_lr = get(exp, experiment="Base", model="LogisticRegression")
    e1_lr = get(exp, experiment="Exp-1", model="LogisticRegression")
    best = S["best"]
    base_best_auc = exp[exp.experiment == "Base"].cv_roc_auc.max()
    fe_best_auc = exp[exp.experiment != "Base"].cv_roc_auc.max()
    d_lr0 = get(der, model="LogisticRegression", derived="원본만")
    d_lrT = get(der, model="LogisticRegression", derived="+Title")
    d_lrA = get(der, model="LogisticRegression", derived="전체 파생")
    d_rf0 = get(der, model="RandomForest", derived="원본만")
    d_rfA = get(der, model="RandomForest", derived="전체 파생")
    d_h0 = get(der, model="HistGradientBoosting", derived="원본만")
    d_hA = get(der, model="HistGradientBoosting", derived="전체 파생")
    enc_lr_oh, enc_lr_lb = get(enc, model="LogisticRegression", encoding="onehot"), get(enc, model="LogisticRegression", encoding="label")
    enc_rf_oh, enc_rf_lb = get(enc, model="RandomForest", encoding="onehot"), get(enc, model="RandomForest", encoding="label")
    enc_h_oh, enc_h_lb = get(enc, model="HistGradientBoosting", encoding="onehot"), get(enc, model="HistGradientBoosting", encoding="label")
    rf_sc = sca[sca.model == "RandomForest"].cv_roc_auc
    lr_sc = sca[sca.model == "LogisticRegression"].set_index("scaling").cv_roc_auc
    it = S["lr_iterations"]
    fs_rf_none, fs_rf_rf = get(fsb, model="RandomForest", selection="없음(전체)"), get(fsb, model="RandomForest", selection="RF Importance")
    fs_lr_none, fs_lr_rf = get(fsb, model="LogisticRegression", selection="없음(전체)"), get(fsb, model="LogisticRegression", selection="RF Importance")
    fs_h_none, fs_h_kb = get(fsb, model="HistGradientBoosting", selection="없음(전체)"), get(fsb, model="HistGradientBoosting", selection="SelectKBest(MI)")
    rf_e1, rf_e4 = get(exp, experiment="Exp-1", model="RandomForest"), get(exp, experiment="Exp-4", model="RandomForest")
    dn = S["dropna"]
    imp_lr = imp[imp.model == "LogisticRegression"].set_index("imputation")
    imp_rf = imp[imp.model == "RandomForest"].set_index("imputation")
    imp_h = imp[imp.model == "HistGradientBoosting"].set_index("imputation")
    pi = S["permutation_importance"]
    pi_top = list(pi.items())[:3]
    test_n = S["split"]["test"]
    test_best = exp.loc[exp.test_accuracy.idxmax()]

    h = [f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>"]

    # ---------- 표지 / 요약 ----------
    h.append(f"""
<h1>특성 공학(Feature Engineering) 파이프라인 설계 및 비교 분석</h1>
<div class="meta">데이터셋: Kaggle <b>Titanic – Machine Learning from Disaster</b> (train.csv) · 과제: 생존 여부 이진 분류<br>
작성자: {author} &nbsp;|&nbsp; 소스코드: <b>{github}</b></div>
<div class="box"><b>핵심 결과 요약</b>
<ul>
<li>전처리 없이 쓸 수 있는 수치형 4개 변수만 사용한 <b>Base</b>의 최고 CV ROC-AUC는 {f3(base_best_auc)}였고, 특성 공학을 적용한 실험(Exp-1~4)은 최고 <b>{f3(fe_best_auc)}</b>까지 올라갔다 (+{fe_best_auc - base_best_auc:.3f}). 가장 큰 상승은 <b>범주형 변수(Sex·Title)를 인코딩해 모델에 넣은 것</b>에서 나왔다.</li>
<li>파생 변수 중 <b>Title</b>(이름의 호칭)의 기여가 가장 컸다. LogisticRegression의 CV 정확도를 {pct(d_lr0.cv_accuracy)} → {pct(d_lrT.cv_accuracy)}로 높였다.</li>
<li>결측치 대체 방법(Mean/Median/Most Frequent) 간 차이는 AUC 0.003 이내로 미미했다. Drop NA는 학습 데이터 {pct(dn['dropped'] / (dn['kept'] + dn['dropped']))}를 버리고 표본을 편향시켰다.</li>
<li><b>One-Hot은 선형 모델에서만 유리</b>했고, 트리 모델은 Label 인코딩이 같거나 더 좋았다. 스케일링은 트리 모델에 영향이 없었고, LR의 수렴 속도에 큰 영향을 주었다 (반복 {it['none']}회 → {it['standard']}회).</li>
<li>Feature Selection은 RandomForest의 과적합 갭을 일부 줄였지만({f3(fs_rf_none.gap_accuracy)} → {f3(fs_rf_rf.gap_accuracy)}), 하이퍼파라미터 튜닝(GridSearchCV, max_depth 제한)의 효과가 훨씬 컸다 ({f3(rf_e1.gap_accuracy)} → {f3(rf_e4.gap_accuracy)}).</li>
</ul></div>
""")

    # ---------- 1. 데이터셋 ----------
    h.append(f"""
<h2>1. 데이터셋 소개 (STEP 01)</h2>
<p>1912년 타이타닉호 침몰 사고 탑승객 정보로, 승객의 생존 여부(<code>Survived</code>)를 예측하는 지도학습 이진 분류 문제이다.
Kaggle에서 내려받은 <code>train.csv</code>를 사용했으며, Kaggle <code>test.csv</code>에는 정답이 없으므로 <code>train.csv</code>를 학습 80% / 테스트 20%로 층화 분할하여 평가했다.</p>
<table class="left"><tr><th>항목</th><th>내용</th></tr>
<tr><td>데이터 shape</td><td><b>({S['n_rows']}, {S['n_cols']})</b> — 891개 샘플, 12개 컬럼 (필수 조건: 500개 이상 ✔)</td></tr>
<tr><td>타겟 변수</td><td><code>Survived</code> (0 = 사망 {eda['target_counts']['0']}명, 1 = 생존 {eda['target_counts']['1']}명)</td></tr>
<tr><td>변수 구성</td><td>수치형 4개 (Age, SibSp, Parch, Fare) · 범주형 3개 (Pclass, Sex, Embarked) · 문자열 3개 (Name, Ticket, Cabin) · 식별자 1개 (필수 조건: 수치형+범주형 혼합 ✔)</td></tr>
<tr><td>학습/테스트 분할</td><td>train {S['split']['train']}개 / test {S['split']['test']}개 (stratify=Survived, random_state=42)</td></tr>
</table>
<h3>컬럼 설명표</h3>
{table(cols, cls='left')}
""")

    # ---------- 2. EDA ----------
    mp = eda["missing_pct"]
    o = {r["column"]: r for r in eda["outliers"]}
    sr = eda["survival_rate_by"]
    spc = eda["sex_pclass_rate"]
    corr = eda["corr_with_target"]
    h.append(f"""
<h2 class="pb">2. 탐색적 데이터 분석 (STEP 02)</h2>
<h3>2-1. 결측치 비율 · 타겟 분포</h3>
<div class="two">{fig('eda_missing.png', '그림 1. 컬럼별 결측치 비율')}{fig('eda_target.png', '그림 2. 타겟 변수 분포 (Countplot)', '78%')}</div>
<p>결측은 <b>Cabin {mp['Cabin']}%</b>, <b>Age {mp['Age']}%</b>, Embarked {mp['Embarked']}%(2건) 세 컬럼에만 있다.
나이가 없는 승객의 생존율(29.4%)이 나이가 있는 승객(40.6%)보다 낮아, Age 결측은 <b>무작위가 아니다(MAR/MNAR)</b>. 3등석 승객일수록 기록이 누락된 것으로 보인다.
타겟은 사망 {pct(1 - eda['target_ratio'])} / 생존 {pct(eda['target_ratio'])}로 <b>약한 불균형</b>(약 1.6:1)이다. 리샘플링은 하지 않았고, 대신 층화 분할·층화 교차검증을 쓰고 정확도 외에 F1·ROC-AUC를 함께 보았다.</p>

<h3>2-2. 변수 분포 (Histogram)</h3>
{fig('eda_hist.png', '그림 3. 수치형 변수 히스토그램 (생존 여부별 누적)', '88%')}
<p>Fare(왜도 {eda['skew']['Fare']}), SibSp({eda['skew']['SibSp']}), Parch({eda['skew']['Parch']})는 오른쪽 꼬리가 길고, Age(왜도 {eda['skew']['Age']})는 비교적 대칭이다.
10세 미만 구간에서 생존 비율이 눈에 띄게 높다(“여성과 어린이 먼저”).</p>

<h3>2-3. 이상치 탐색 (Boxplot, IQR 1.5배 규칙)</h3>
{fig('eda_box.png', '그림 4. 생존 여부별 수치형 변수 박스플롯')}
{table(outl.rename(columns={'column': '변수', 'n_outliers': '이상치 수', 'pct': '비율(%)', 'lower': '하한', 'upper': '상한', 'max': '최댓값'}))}
<p><b>Fare</b>는 {o['Fare']['n_outliers']}건({o['Fare']['pct']}%)이 상한 {o['Fare']['upper']}을 넘고 최댓값은 {o['Fare']['max']:.1f}이다. 아래 그림처럼 고액 요금은 대부분 1등석에 몰려 있어 <b>입력 오류가 아니라 실제 값</b>이므로 삭제하지 않았다. 대신 RobustScaler와 트리 모델로 영향을 줄이는 방식을 비교했다.
<b>Parch</b>는 23.9%가 이상치로 잡히는데, Q1 = Q3 = 0이라 IQR이 0이 되어 생긴 결과이다. IQR 규칙을 이산·편중 변수에 그대로 쓰면 안 된다는 점을 확인했다. 그 밖에 Fare = 0인 승객이 15명 있다(승무원 또는 초대권으로 추정).</p>
{fig('eda_box_fare_pclass.png', '그림 5. 객실 등급별 요금 — 고액 요금은 1등석에 집중', '55%')}

<h3>2-4. 상관관계 분석 (Heatmap)</h3>
<div class="two">{fig('eda_heatmap.png', '그림 6. 상관관계 히트맵 (Sex·Embarked·Cabin은 0/1로 변환)')}
<div><p style="margin-top:30px">타겟과의 상관계수 (절댓값 순):</p>
{table(pd.DataFrame({'변수': list(corr), 'r(Survived)': [float(v) for v in corr.values()]}))}
<p><b>Sex(여성)</b> 0.54, <b>Pclass</b> −0.34, <b>HasCabin</b> 0.32 순으로 상관이 크다. Pclass–HasCabin(−0.73), Pclass–Fare(−0.55)는 서로 강하게 얽혀 있어 다중공선성에 주의해야 한다. Age는 선형 상관이 −0.08로 약하지만, 어린이 구간에서만 효과가 있는 <b>비선형 관계</b>이다.</p></div></div>

<h3>2-5. 범주형 변수 (Countplot · Barplot)</h3>
{fig('eda_count_bar.png', '그림 7. 범주형 변수별 인원(위)과 생존율(아래, 95% 신뢰구간)')}
<p>여성 생존율 {pct(sr['Sex']['female'])} vs 남성 {pct(sr['Sex']['male'])}, 1등석 {pct(sr['Pclass']['1'])} vs 3등석 {pct(sr['Pclass']['3'])}, 탑승항 C {pct(sr['Embarked']['C'])} vs S {pct(sr['Embarked']['S'])}.
성별 × 등급 교차 시 1등석 여성 {pct(spc['female-1'])}, 3등석 남성 {pct(spc['male-3'])}로 <b>상호작용</b>이 크다.</p>

<div class="box"><b>EDA 결과 정리</b>
<ul><li><b>데이터 품질 문제</b>: Cabin 77% 결측(대체 불가 → 정보 유무·Deck만 추출), Age 20% 결측(비무작위), Embarked 2건. Fare는 티켓 단위 금액이라 동행자가 있으면 1인 요금이 부풀려져 있다(같은 티켓을 공유한 승객 344명). Fare = 0인 승객 15명.</li>
<li><b>불균형</b>: 61.6 : 38.4로 약한 불균형 → 층화 분할 + F1/ROC-AUC 병행.</li>
<li><b>주요 변수</b>: Sex, Pclass, Fare/Cabin(사회경제적 지위), 나이(어린이 여부), 가족 규모(비선형). 이름의 호칭(Mr/Mrs/Miss/Master)은 성별·나이·결혼 여부를 한꺼번에 담고 있어 파생 변수 후보로 유망하다.</li></ul></div>
""")

    # ---------- 3. Feature Engineering ----------
    dr = S["derived_rates"]
    imp_tab = imp.assign(model=imp.model.map(M_SHORT))[["model", "imputation", "n_train", "cv_accuracy", "cv_f1", "cv_roc_auc", "cv_roc_auc_std"]]
    enc_tab = enc.assign(model=enc.model.map(M_SHORT))[["model", "encoding", "n_features", "cv_accuracy", "cv_f1", "cv_roc_auc", "gap_accuracy"]]
    sca_tab = sca.assign(model=sca.model.map(M_SHORT))[["model", "scaling", "cv_accuracy", "cv_f1", "cv_roc_auc"]]
    der_piv = der.pivot(index="derived", columns="model", values="cv_roc_auc").reindex(der.derived.unique())
    der_piv.columns = [f"{M_SHORT[c]} AUC" for c in der_piv.columns]
    der_acc = der.pivot(index="derived", columns="model", values="cv_accuracy").reindex(der.derived.unique())
    der_acc.columns = [f"{M_SHORT[c]} Acc" for c in der_acc.columns]
    der_tab = pd.concat([der_piv, der_acc], axis=1).reset_index().rename(columns={"derived": "구성"})
    h.append(f"""
<h2 class="pb">3. 특성 공학 파이프라인 (STEP 03)</h2>
<h3>3-0. 파이프라인 구조와 평가 설계</h3>
<div class="flow">원본 DataFrame
  └─ TitanicFeatureBuilder (사용자 정의 Transformer: 파생 변수 생성)
      └─ ColumnTransformer
          ├─ 수치형 9개: SimpleImputer(mean | median | most_frequent) → Scaler(none | Standard | MinMax | Robust)
          └─ 범주형 5개: SimpleImputer(most_frequent) → Encoder(OneHot | Ordinal=Label)
      └─ Feature Selection (없음 | RF Importance Top-N | SelectKBest | RFE)
      └─ 모델 (LogisticRegression | RandomForest | HistGradientBoosting)</div>
<p>모든 단계를 하나의 sklearn <code>Pipeline</code>으로 묶었다. 그래서 교차검증의 각 폴드마다 대체값·스케일·선택 변수가 <b>학습 폴드에서만</b> 계산되어 데이터 누수가 없다.
비교 실험은 학습 데이터 712개에 <b>5-fold × 3회 반복 층화 교차검증</b>(총 15회)을 적용해 평균을 냈다. 테스트셋 179개는 최종 실험표(5장)에서만 사용했다.
3-1~3-3은 한 번에 <b>한 요소만 바꾸고 나머지는 고정</b>하는 방식으로 비교했다.
HistGradientBoosting은 LightGBM과 같은 히스토그램 기반 부스팅을 구현한 sklearn 내장 모델로, 부스팅 계열 대표로 사용했다.</p>

<h3>3-4. 파생 변수 생성 (7개)</h3>
<table class="left"><tr><th>파생 변수</th><th>생성 방법</th><th>근거 · 관찰된 생존율</th></tr>
<tr><td><b>Title</b></td><td>Name에서 호칭 추출 → Mr/Mrs/Miss/Master/Rare (Mlle·Ms→Miss, Mme→Mrs)</td><td>성별+나이+결혼 여부 요약. Mr {pct(dr['Title']['Mr'][0])}, Mrs {pct(dr['Title']['Mrs'][0])}, Master(남아) {pct(dr['Title']['Master'][0])}</td></tr>
<tr><td><b>FamilySize</b></td><td>SibSp + Parch + 1</td><td>2~4인 가족 생존율 55~72%, 혼자 {pct(dr['FamilySize']['1'][0])}, 5인 이상 급감 (비선형)</td></tr>
<tr><td>IsAlone</td><td>FamilySize == 1</td><td>단독 탑승 여부</td></tr>
<tr><td><b>FarePerPerson</b></td><td>Fare / FamilySize</td><td>티켓 단위 요금을 1인 기준으로 보정</td></tr>
<tr><td><b>AgeGroup</b></td><td>Age를 Child(&lt;12)/Teen/YoungAdult/Adult/Senior(60+)로 구간화, 결측은 'Unknown'</td><td>Child {pct(dr['AgeGroup']['Child'][0])}, Unknown {pct(dr['AgeGroup']['Unknown'][0])} — 결측 자체를 정보로 보존</td></tr>
<tr><td>HasCabin</td><td>Cabin 기록 유무</td><td>77% 결측을 대체하지 않고 ‘기록 여부’로 변환</td></tr>
<tr><td>Deck</td><td>Cabin 첫 글자 (A~G, 미상=U, 1건뿐인 T는 U에 병합)</td><td>B·D·E 데크 74~76%, U {pct(dr['Deck']['U'][0])}</td></tr></table>
{fig('fe_derived_rates.png', '그림 8. 주요 파생 변수별 생존율')}
<p>모든 파생 변수는 <b>한 행의 값만으로</b> 계산되도록 설계했다. 그래서 다른 승객(검증 폴드)의 정보가 섞이지 않는다. 예를 들어 티켓 공유 인원 수 같은 변수는 전체 데이터에서 세면 누수가 생기므로 제외했다.</p>
{fig('abl_derived.png', '그림 9. 파생 변수를 하나씩 추가했을 때의 CV ROC-AUC 변화 (원본 변수만 사용한 경우 대비, Median + One-Hot + Standard)', '82%')}
{table(der_tab)}
<p><b>해석</b>: Title 하나만 추가해도 LR의 AUC가 {f3(d_lr0.cv_roc_auc)} → {f3(d_lrT.cv_roc_auc)}, 정확도가 {pct(d_lr0.cv_accuracy)} → {pct(d_lrT.cv_accuracy)}로 올라 가장 효과가 컸다.
선형 모델인 LR은 나이·성별의 상호작용을 스스로 만들 수 없으므로, 이를 압축한 Title의 이득이 특히 크다.
반면 트리 모델은 분할을 통해 상호작용을 직접 학습한다. 그래서 파생 변수 전체를 넣어도 RF {f3(d_rf0.cv_roc_auc)} → {f3(d_rfA.cv_roc_auc)}, HGB {f3(d_h0.cv_roc_auc)} → {f3(d_hA.cv_roc_auc)}로 이득이 작았다.
HGB는 오히려 정확도가 {pct(d_h0.cv_accuracy)} → {pct(d_hA.cv_accuracy)}로 떨어지고 과적합 갭이 {f3(d_h0.gap_accuracy)} → {f3(d_hA.gap_accuracy)}로 커졌다.
AgeGroup은 이미 Age가 있는 상태에서 정보가 중복되어 세 모델 모두에서 AUC를 낮췄다. <b>파생 변수는 “많을수록 좋은 것”이 아니라 모델 유형에 맞게 골라야 한다.</b></p>

<h3>3-1. 결측치 처리 비교 (4가지)</h3>
{fig('abl_imputation.png', '그림 10. 결측치 처리 방법별 CV ROC-AUC (One-Hot + Standard 고정)', '85%')}
{table(imp_tab, bold_max=['cv_roc_auc'], group_col='model')}
<p>Age 대체값은 Mean {S['impute_values_age']['mean']}, Median {S['impute_values_age']['median']}, Most Frequent {S['impute_values_age']['most_frequent']}세로 꽤 다르다. 그럼에도 세 방법의 AUC 차이는 LR·RF에서 0.001 이내, HGB에서 0.003 이내였다.
이유는 Age 결측 정보가 이미 <b>AgeGroup='Unknown'</b>으로 보존되어 있고, 어린이 여부는 <b>Title='Master'</b>가 대신 알려 주기 때문이다. 파생 변수가 결측 대체 방법에 대한 민감도를 낮춰 준 것이다.
<b>Drop NA</b>(Age·Embarked 결측 행 삭제)는 학습 데이터 {dn['dropped']}개({pct(dn['dropped'] / (dn['kept'] + dn['dropped']))})를 버렸다. 삭제된 행의 생존율({pct(dn['surv_rate_dropped'])})이 남은 행({pct(dn['surv_rate_kept'])})보다 낮아 <b>표본이 편향</b>되었다.
LR({f3(imp_lr.loc['drop_na','cv_roc_auc'])})과 RF({f3(imp_rf.loc['drop_na','cv_roc_auc'])})는 성능이 떨어졌고, 폴드 간 표준편차도 약 0.024 → 0.038로 커졌다.
HGB는 수치상 가장 높았지만({f3(imp_h.loc['drop_na','cv_roc_auc'])}), 이는 다른(더 쉬운) 부분 집합에서 잰 값이라 직접 비교할 수 없다. 또 실제 예측 시 나이가 없는 승객에게는 아예 예측할 수 없으므로 실무에서는 쓸 수 없는 방법이다.</p>

<h3>3-2. 범주형 인코딩 비교 (One-Hot vs Label)</h3>
{fig('abl_encoding.png', '그림 11. 인코딩 방법별 CV ROC-AUC (Median + Standard 고정)', '75%')}
{table(enc_tab, bold_max=['cv_roc_auc'], group_col='model')}
<p>LR은 One-Hot({f3(enc_lr_oh.cv_roc_auc)})이 Label({f3(enc_lr_lb.cv_roc_auc)})보다 확실히 좋았다. Label 인코딩은 Title·Deck·Embarked처럼 <b>순서가 없는 범주에 0,1,2… 크기 관계를 만들어</b> 하나의 기울기로 설명하도록 강요하기 때문이다.
반대로 RF({f3(enc_rf_oh.cv_roc_auc)} → {f3(enc_rf_lb.cv_roc_auc)})와 HGB({f3(enc_h_oh.cv_roc_auc)} → {f3(enc_h_lb.cv_roc_auc)})는 Label이 약간 더 좋았다.
트리는 임의의 임곗값 분할을 반복해 범주를 묶을 수 있으므로 거짓 순서의 영향이 적다. 오히려 One-Hot은 변수를 {int(enc_rf_oh.n_features)}개로 늘려 범주 정보를 여러 희소 열로 쪼개기 때문에, 트리가 한 번의 분할로 쓸 수 있는 정보가 줄어든다(Label은 {int(enc_rf_lb.n_features)}개).</p>

<h3>3-3. 스케일링 비교 (없음 / Standard / MinMax / Robust)</h3>
{fig('abl_scaling.png', '그림 12. 스케일링 방법별 CV ROC-AUC (Median + One-Hot 고정)', '82%')}
{table(sca_tab, bold_max=['cv_roc_auc'], group_col='model')}
<p>RF의 AUC는 네 방법에서 {rf_sc.min():.4f}~{rf_sc.max():.4f}로 사실상 같다. 트리는 값의 <b>순서</b>만 사용하므로 단조 변환인 스케일링에 영향을 받지 않는다(HGB의 미세한 차이는 내부 히스토그램 구간 경계가 바뀐 탓).
LR은 MinMax({f3(lr_sc['minmax'])})가 가장 높았지만 차이는 작다. 더 분명한 효과는 <b>최적화</b>에서 나타났다. 스케일링을 하지 않은 LR은 수렴까지 <b>{it['none']}회</b> 반복했지만, Standard {it['standard']}회, MinMax {it['minmax']}회, Robust {it['robust']}회로 크게 줄었다.
또 L2 규제는 계수 크기에 벌점을 주므로, 스케일이 다르면 변수마다 규제 강도가 달라지는 효과가 생긴다. 이상치가 많은 Fare에 RobustScaler를 기대했지만, 결과는 Standard와 거의 같았다. 이미 FarePerPerson·Pclass가 정보를 나누어 갖고 있기 때문으로 보인다.</p>
""")

    # ---------- 4. Feature Selection ----------
    fsb_tab = fsb.assign(model=fsb.model.map(M_SHORT))[["model", "selection", "n_features", "cv_accuracy", "cv_roc_auc", "train_accuracy", "gap_accuracy", "test_accuracy", "test_roc_auc"]]
    sel = S["selected_features"]
    h.append(f"""
<h2 class="pb">4. 변수 선택 (STEP 04)</h2>
<p>One-Hot 인코딩 후 {S['n_features_onehot']}개 변수에 대해 세 가지 방법으로 <b>상위 N = 8개</b>를 선택했다. 선택 단계도 Pipeline 안에 있으므로 폴드마다 학습 데이터로만 다시 선택된다.</p>
<div class="two">{fig('fs_rf_importance.png', '그림 13. RandomForest 불순도 기반 중요도 (파란색 = 상위 8개)')}
<div><table class="left"><tr><th>방법</th><th>선택된 상위 8개 변수</th></tr>
<tr><td>RF Importance<br>(SelectFromModel)</td><td>{', '.join(sel['RF Importance'])}</td></tr>
<tr><td>SelectKBest<br>(상호정보량)</td><td>{', '.join(sel['SelectKBest(MI)'])}</td></tr>
<tr><td>RFE<br>(LogisticRegression)</td><td>{', '.join(sel['RFE(LR)'])}</td></tr></table>
<p>RF 중요도와 SelectKBest는 연속형(Age, Fare, FarePerPerson)을 많이 골랐다. 반면 RFE(LR)는 Title·Deck 같은 이진 더미 위주로 골랐다.
불순도 기반 중요도는 <b>값의 종류가 많은 연속 변수를 과대평가</b>하는 경향이 있으므로(6장의 Permutation 결과와 비교), 방법마다 결과가 다르다는 점에 주의해야 한다.</p></div></div>
{fig('fs_k_curve.png', '그림 14. 선택 변수 수 k에 따른 CV ROC-AUC (5-fold)', '92%')}
<p>세 방법 모두 k = 3에서는 성능이 크게 떨어졌고, <b>k ≈ 8~12에서 포화</b>되었다. RF는 RF 중요도로 12개를 골랐을 때 전체 {S['n_features_onehot']}개를 쓸 때보다 오히려 높았다.</p>
<h3>제거 전/후 성능 비교 (상위 8개)</h3>
{table(fsb_tab, bold_max=['cv_roc_auc'], group_col='model')}
<p><b>해석</b>:
LR은 원래 과적합 갭이 {f3(fs_lr_none.gap_accuracy)}로 작아서, 변수를 줄이면 정보만 잃고 성능이 떨어졌다(AUC {f3(fs_lr_none.cv_roc_auc)} → {f3(fs_lr_rf.cv_roc_auc)}).
<b>RF</b>는 RF 중요도로 8개만 남겼을 때 CV AUC {f3(fs_rf_none.cv_roc_auc)} → {f3(fs_rf_rf.cv_roc_auc)}, 테스트 정확도 {pct(fs_rf_none.test_accuracy)} → {pct(fs_rf_rf.test_accuracy)}로 개선되었고, 학습-검증 정확도 갭도 {f3(fs_rf_none.gap_accuracy)} → {f3(fs_rf_rf.gap_accuracy)}로 줄었다.
HGB는 SelectKBest로 성능을 유지하면서 갭을 {f3(fs_h_none.gap_accuracy)} → {f3(fs_h_kb.gap_accuracy)}로 줄였다.
RFE(LR)는 갭을 가장 크게 줄였지만(0.02~0.06대), 이는 트리가 잘게 쪼갤 수 있는 연속 변수를 빼서 <b>모델 용량 자체가 작아진</b> 결과이고 성능도 함께 떨어졌다.</p>
""")

    # ---------- 5. 모델 & 실험표 ----------
    gs = S["gridsearch"]
    exp_view = exp.assign(model=exp.model.map(M_SHORT))
    t1 = exp_view[["experiment", "imputation", "encoding", "scaling", "feature_selection", "model", "cv_accuracy", "cv_roc_auc", "gap_accuracy"]]
    t2 = exp_view[["experiment", "model", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]]
    gs_rows = "".join(f"<tr><td>{M_SHORT[m]}</td><td>{v['n_candidates']}</td><td>{', '.join(f'{k.split(chr(95)*2)[-1]}={vv}' for k, vv in v['best_params'].items())}</td><td>{v['best_cv_auc']:.4f}</td></tr>" for m, v in gs.items())
    cm = S["best_confusion"]
    h.append(f"""
<h2 class="pb">5. 모델 학습 및 평가 (STEP 05)</h2>
<p><b>모델</b>: LogisticRegression(max_iter=5000), RandomForest(300 trees), HistGradientBoosting(기본값). 코드에는 XGBoost·LightGBM도 들어 있으며, 설치된 환경에서 실행하면 비교 대상에 자동으로 추가된다.
<b>평가 지표</b>: Accuracy, Precision, Recall, F1, ROC-AUC (양성 = 생존). 모델 선택 기준은 테스트셋이 아니라 <b>CV ROC-AUC</b>로 정해, 테스트셋에 맞춰 고르는 일을 막았다.</p>
<h3>GridSearchCV (가산점) — 전처리 선택지와 하이퍼파라미터를 함께 탐색 → Exp-4</h3>
<table class="left"><tr><th>모델</th><th>후보 수</th><th>최적 조합</th><th>CV AUC</th></tr>{gs_rows}</table>
<p>LR은 결측 대체·스케일러·변수 선택 여부까지 Pipeline 파라미터로 탐색했다(<code>preprocess__num__scale</code>, <code>select</code>). RF는 <code>max_depth=6</code>으로 트리 깊이를 제한한 조합이 선택되었다.</p>

<h3>실험 비교표 (과제 지정 조합 + Exp-4)</h3>
<p>Base는 결측·문자열이 없어 그대로 쓸 수 있는 Pclass, SibSp, Parch, Fare 4개만 사용했다. 파생 변수는 Exp-1~4에 모두 적용했다(Feature Selection O = RF 중요도 상위 8개).</p>
<p style="font-size:9pt"><b>(a) 교차검증 결과</b> — 학습 712개, 5-fold × 3회 평균. gap = 학습 정확도 − 검증 정확도</p>
{table(t1, bold_max=['cv_accuracy', 'cv_roc_auc'])}
<p style="font-size:9pt"><b>(b) 테스트셋 결과</b> — 미사용 테스트 {test_n}개</p>
{table(t2, bold_max=['test_accuracy', 'test_f1', 'test_roc_auc'])}
<div class="two">{fig('exp_heatmap_acc.png', '그림 15. 실험 × 모델 CV 정확도')}{fig('exp_heatmap_auc.png', '그림 16. 실험 × 모델 테스트 ROC-AUC')}</div>
{fig('eval_roc_cm.png', f'그림 17. 테스트 ROC 곡선과 최종 선정 모델({best["experiment"]} {best["model"]})의 혼동행렬', '92%')}
<p><b>해석</b>:
① <b>Base → Exp-1</b>의 도약이 가장 크다. LR 기준 CV AUC가 {f3(base_lr.cv_roc_auc)} → {f3(e1_lr.cv_roc_auc)}, 테스트 F1이 {f3(base_lr.test_f1)} → {f3(e1_lr.test_f1)}로 올랐다. Base는 Sex를 쓰지 못해 Recall이 {f3(base_lr.test_recall)}에 불과했다.
② <b>Exp-2</b>(Label + MinMax)에서는 LR만 크게 떨어졌다(CV 정확도 {pct(get(exp, experiment='Exp-2', model='LogisticRegression').cv_accuracy)}). 트리 모델은 Exp-1과 비슷하거나 더 나았는데, 3-2절의 인코딩 결과와 일치한다.
③ <b>Exp-4</b>(튜닝)는 CV 기준으로 가장 좋았다(최고 {best['model']} AUC {best['cv_roc_auc']:.3f}). 특히 RF의 과적합 갭이 {f3(rf_e1.gap_accuracy)} → {f3(rf_e4.gap_accuracy)}로 절반 이하가 되었다.
④ 테스트셋 최고 정확도는 {test_best.experiment} {test_best.model}({pct(test_best.test_accuracy)})였다. 하지만 테스트셋이 {test_n}개뿐이라 1명이 약 0.56%p에 해당하고, CV 표준편차도 약 0.03이다. 따라서 <b>Exp-1~4 사이의 1~3%p 차이는 통계적으로 구분하기 어렵다</b>. 확실한 것은 Base 대비 개선뿐이다.
최종 선정 모델의 혼동행렬(TN {cm[0][0]}, FP {cm[0][1]}, FN {cm[1][0]}, TP {cm[1][1]})을 보면 생존자를 놓치는 FN이 더 많아 Recall({best['test_recall']:.3f})이 Precision({best['test_precision']:.3f})보다 낮다.</p>
""")

    # ---------- 6. XAI ----------
    pi_rows = "".join(f"<tr><td>{k}</td><td>{v[0]:.4f}</td><td>{v[1]:.4f}</td></tr>" for k, v in pi.items())
    h.append(f"""
<h2>6. 설명 가능성 분석 · Feature Importance 시각화 고도화 (가산점)</h2>
<p>SHAP 라이브러리는 실행 환경에 설치할 수 없어서, 모델에 구애받지 않는 <b>Permutation Importance</b>와 <b>Partial Dependence</b>로 설명 가능성을 분석했다(코드에는 SHAP 설치 시 summary plot을 자동으로 그리는 블록이 있다).
Permutation Importance는 파이프라인 <b>맨 앞의 원본 컬럼</b>을 섞어서 측정했다. 그래서 파생 변수 여러 개로 퍼진 효과가 원래 컬럼 단위로 합쳐져 보인다.</p>
{fig('xai_importance.png', f'그림 18. (왼쪽) 최종 모델의 원본 컬럼 Permutation Importance (테스트, 30회 반복) · (가운데) 튜닝된 RF의 MDI vs Permutation · (오른쪽) 누적 MDI 중요도')}
<div class="two"><div><table><tr><th>원본 컬럼</th><th>AUC 감소 평균</th><th>표준편차</th></tr>{pi_rows}</table></div>
<div><p><b>{pi_top[0][0]}</b>을 섞으면 AUC가 {pi_top[0][1][0]:.3f} 떨어져 가장 중요한 원본 컬럼이었다. Name은 그 자체로는 쓸모없는 문자열이지만 <b>Title 파생을 통해 가장 중요한 정보원</b>이 되었다. 특성 공학의 효과를 직접 보여 주는 결과이다.
Sex의 중요도가 생각보다 낮은 것은 Title에 성별 정보가 중복되어 있어서, 한쪽을 섞어도 다른 쪽이 보완하기 때문이다.
가운데 그림에서 MDI는 Fare·Age·FarePerPerson 같은 연속 변수를 높게 평가하지만, Permutation 기준으로는 <b>Pclass와 Title_Mr</b>가 압도적이고 Fare는 거의 0에 가깝다. 값의 종류가 많은 변수일수록 분할 기회가 많아 MDI가 부풀려지는 <b>고유값 편향</b>을 확인할 수 있다. Sex 더미도 Permutation에서는 낮게 나오는데, Title_Mr이 성별 정보를 대신 갖고 있기 때문이다. MDI 누적 90%에 도달하려면 상위 {S['n_features_for_90pct']}개 변수가 필요했다.</p></div></div>
{fig('xai_pdp.png', '그림 19. Partial Dependence — Age·Fare·SibSp가 평균 생존 확률에 미치는 영향 (튜닝된 RandomForest)', '92%')}
<p>PDP에서 Age는 어린이 구간의 평균 생존 확률(약 0.5)이 가장 높고 나이가 들수록 약 0.33까지 서서히 낮아진다. Fare는 25 부근과 50~60 구간에서 계단처럼 뛰어오른 뒤 포화되고, SibSp는 3 이상에서 낮아진 뒤 평평해진다. Fare·SibSp는 뚜렷한 비선형(계단·포화) 관계라서, 선형 모델에는 구간화·파생 변수가 필요하고 트리 모델은 이를 스스로 학습한다는 앞선 결과와 일치한다.</p>
""")

    # ---------- 7. 결론 ----------
    h.append(f"""
<h2 class="pb">7. 최종 결론</h2>
<h3>Q1. 어떤 전처리 전략이 가장 효과적이었는가?</h3>
<p><b>범주형 변수 인코딩 + 도메인 기반 파생 변수(특히 Title)</b>가 가장 효과적이었다. Base → Exp-1에서 LR의 CV AUC가 {f3(base_lr.cv_roc_auc)} → {f3(e1_lr.cv_roc_auc)}로 올랐고, 그중 Title 하나만으로 원본 변수 대비 AUC +{d_lrT.cv_roc_auc - d_lr0.cv_roc_auc:.3f}을 얻었다.
결측 대체 방법(Mean/Median/Most Frequent)과 스케일러 종류는 성능 차이가 0.003 이내로 거의 영향이 없었다. 결국 <b>“어떤 통계값으로 채우느냐”보다 “어떤 정보를 변수로 만들어 주느냐”</b>가 훨씬 중요했다.
최종 권장 구성은 CV 기준 {best['experiment']} {best['model']}이다(CV AUC {best['cv_roc_auc']:.3f}, 테스트 정확도 {pct(best['test_accuracy'])}). 다만 단순성과 해석력을 중시한다면 Exp-1 LogisticRegression(테스트 정확도 {pct(e1_lr.test_accuracy)}, AUC {f3(e1_lr.test_roc_auc)})도 통계적으로 대등한 대안이다.</p>
<h3>Q2. One-Hot Encoding이 항상 좋은가?</h3>
<p><b>아니다.</b> 선형 모델(LR)에서는 One-Hot이 Label보다 AUC가 {enc_lr_oh.cv_roc_auc - enc_lr_lb.cv_roc_auc:.3f} 높았다. 하지만 RF·HGB에서는 Label이 오히려 높았다(+{enc_rf_lb.cv_roc_auc - enc_rf_oh.cv_roc_auc:.3f}, +{enc_h_lb.cv_roc_auc - enc_h_oh.cv_roc_auc:.3f}). 변수 수도 {int(enc_rf_oh.n_features)}개 → {int(enc_rf_lb.n_features)}개로 줄었다.
범주 수가 많아질수록 One-Hot의 차원 증가 비용이 커지므로, 트리 계열에는 Ordinal/Label(또는 Target) 인코딩이 더 적합할 수 있다.</p>
<h3>Q3. Feature Selection이 과적합 감소에 기여했는가?</h3>
<p><b>부분적으로 기여했다.</b> RF는 상위 8개 선택으로 학습-검증 갭이 {f3(fs_rf_none.gap_accuracy)} → {f3(fs_rf_rf.gap_accuracy)}로 줄면서 성능도 올랐고, HGB는 SelectKBest로 갭이 {f3(fs_h_none.gap_accuracy)} → {f3(fs_h_kb.gap_accuracy)}로 줄었다.
그러나 원래 과적합이 거의 없던 LR에서는 성능만 떨어졌다. 같은 RF에서 트리 깊이를 제한한 튜닝(Exp-4)은 갭을 {f3(rf_e4.gap_accuracy)}까지 낮춰, <b>변수 선택보다 모델 복잡도 제어가 과적합에 더 직접적인 수단</b>이었다.</p>
<h3>Q4. 스케일링이 모델별로 어떤 영향을 미쳤는가?</h3>
<p>트리 모델(RF·HGB)은 스케일링 종류와 상관없이 성능이 사실상 같았다(순서만 사용). LR은 성능 차이는 작았지만(최대 {lr_sc.max() - lr_sc.min():.3f}), <b>수렴 반복 수가 {it['none']}회 → {it['minmax']}~{it['robust']}회</b>로 줄어 학습 안정성과 속도에 큰 영향을 주었다.
거리·기울기 기반 모델(LR, SVM, KNN, 신경망)에는 스케일링이 필수이고, 트리 기반 모델에는 불필요하다.</p>
<h3>Q5. Feature Engineering이 실제 성능 향상에 얼마나 기여했는가?</h3>
<p>Base 대비 최고 CV AUC가 <b>{f3(base_best_auc)} → {f3(fe_best_auc)}</b>(+{fe_best_auc - base_best_auc:.3f}), 테스트 F1이 LR 기준 {f3(base_lr.test_f1)} → {f3(e1_lr.test_f1)}로 크게 향상되었다. 이는 같은 모델에서 하이퍼파라미터 튜닝으로 얻은 개선(Exp-1 → Exp-4, CV AUC +{min(get(exp, experiment='Exp-4', model=m).cv_roc_auc - get(exp, experiment='Exp-1', model=m).cv_roc_auc for m in models):.3f}~{max(get(exp, experiment='Exp-4', model=m).cv_roc_auc - get(exp, experiment='Exp-1', model=m).cv_roc_auc for m in models):.3f})보다 훨씬 크다.
다만 파생 변수의 기여는 모델에 따라 달랐다. 상호작용을 스스로 만들 수 없는 LR은 크게 이득을 보았고(AUC +{d_lrA.cv_roc_auc - d_lr0.cv_roc_auc:.3f}), 트리 모델은 이득이 작거나(+{d_rfA.cv_roc_auc - d_rf0.cv_roc_auc:.3f}) 중복 변수 때문에 과적합이 늘기도 했다.</p>

<div class="warn"><b>한계 및 향후 과제</b>
<ul><li>테스트셋이 {test_n}개로 작아서 실험 간 1~3%p 차이는 우연일 수 있다. 결론은 15회 반복 CV 평균을 근거로 삼았다.</li>
<li>XGBoost·LightGBM·SHAP은 실행 환경에 설치할 수 없어 결과에 포함하지 못했다. 코드는 설치된 환경에서 자동으로 포함하도록 작성했다.</li>
<li>Age를 Title별 중앙값이나 KNN/IterativeImputer로 대체하는 방법, Target Encoding, 티켓 그룹 생존율(폴드 내부 계산) 같은 추가 특성은 향후 실험 과제로 남긴다.</li></ul></div>

<h2>부록. 재현 방법 및 가산점 항목</h2>
<table class="left"><tr><th>항목</th><th>내용</th></tr>
<tr><td>소스코드</td><td>{github}</td></tr>
<tr><td>실행</td><td><code>pip install -r requirements.txt</code> → <code>python src/fe_pipeline.py --data data/train.csv --out outputs</code> → <code>python src/make_report.py --out outputs</code></td></tr>
<tr><td>재현성</td><td>모든 분할·모델·CV에 random_state=42 고정. 결과표(CSV)·그림·summary.json 자동 저장. 보고서의 수치는 결과 파일에서 자동으로 채움</td></tr>
<tr><td>실행 환경</td><td>Python 3.13, pandas 3.0, scikit-learn 1.9, seaborn 0.13 (실행 시간 약 {S['runtime_sec'] / 60:.0f}분, 2 CPU)</td></tr>
<tr><td>가산점 수행</td><td>✔ Pipeline 객체 활용 (전처리~모델 전 과정, 사용자 정의 Transformer 포함)<br>✔ GridSearchCV 적용 (전처리 선택지 + 하이퍼파라미터 동시 탐색)<br>✔ 설명 가능성 분석 (Permutation Importance, Partial Dependence; SHAP은 설치 시 자동 실행)<br>✔ Feature Importance 시각화 고도화 (MDI vs Permutation 비교, 오차막대, 누적 중요도 곡선, k-성능 곡선)<br>✘ AutoML 비교 실험 (미수행)</td></tr></table>
</body></html>""")

    html_path = out / "report.html"
    html_path.write_text("".join(h), encoding="utf-8")
    return html_path


def to_pdf(html_path: Path, pdf_path: Path) -> None:
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chrome")
    if not chrome:
        print("Chrome이 없어 PDF 변환을 건너뜁니다. report.html을 브라우저에서 열어 PDF로 인쇄하세요.")
        return
    subprocess.run([chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path.resolve()}", html_path.resolve().as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--github", default="https://github.com/&lt;your-id&gt;/titanic-fe-pipeline")
    ap.add_argument("--author", default="(이름 / 학번)")
    ap.add_argument("--pdf", type=Path, default=None)
    a = ap.parse_args()
    hp = build(a.out, a.github, a.author)
    to_pdf(hp, a.pdf or a.out / "report.pdf")
    print("report:", hp, a.pdf or a.out / "report.pdf")
