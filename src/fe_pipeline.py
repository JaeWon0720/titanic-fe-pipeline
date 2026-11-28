"""
Titanic 생존 예측 — 특성 공학(Feature Engineering) 파이프라인 비교 실험

실행:
    python src/fe_pipeline.py --data data/train.csv --out outputs

산출물:
    outputs/figures/*.png   EDA·실험·설명가능성 그림
    outputs/results/*.csv   모든 실험 결과표
    outputs/results/summary.json  보고서 작성용 요약

모든 전처리는 sklearn Pipeline/ColumnTransformer 안에서 수행되므로
교차검증 시 검증 폴드의 정보가 학습에 새지 않는다(data leakage 방지).
"""
from __future__ import annotations

import argparse
import json
import re
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.feature_selection import (RFE, SelectFromModel, SelectKBest,
                                       mutual_info_classif)
from sklearn.impute import SimpleImputer
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (RocCurveDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler,
                                   OneHotEncoder, OrdinalEncoder,
                                   RobustScaler, StandardScaler)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_STATE = 42
TARGET = "Survived"
TOP_N = 8  # Feature Selection 시 남길 상위 변수 개수
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}
METRICS = list(SCORING)


# ---------------------------------------------------------------------------
# 공통 설정
# ---------------------------------------------------------------------------
def set_korean_font() -> None:
    """OS별 한글 폰트를 순서대로 시도한다 (Linux Noto, Windows 맑은 고딕, macOS 애플고딕)."""
    candidates = ["Noto Sans CJK KR", "NanumGothic", "Malgun Gothic", "AppleGothic"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    sns.set_theme(style="whitegrid", font=plt.rcParams["font.family"][0]
                  if isinstance(plt.rcParams["font.family"], list) else plt.rcParams["font.family"])
    plt.rcParams["axes.unicode_minus"] = False


def savefig(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def optional_models() -> dict:
    """XGBoost / LightGBM이 설치되어 있으면 비교 모델에 추가한다."""
    extra = {}
    try:
        from xgboost import XGBClassifier
        extra["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                         subsample=0.9, colsample_bytree=0.9,
                                         eval_metric="logloss", random_state=RANDOM_STATE)
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier
        extra["LightGBM"] = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                                           random_state=RANDOM_STATE, verbose=-1)
    except ImportError:
        pass
    return extra


def get_models() -> dict:
    models = {
        "LogisticRegression": LogisticRegression(max_iter=5000),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=1),
        # sklearn 내장 그래디언트 부스팅 (LightGBM과 같은 히스토그램 기반 알고리즘)
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    }
    models.update(optional_models())
    return models


# ---------------------------------------------------------------------------
# STEP 01. 데이터 준비
# ---------------------------------------------------------------------------
COLUMN_DESC = [
    ("PassengerId", "승객 고유 번호", "식별자", "모델에서 제외"),
    ("Survived", "생존 여부 (0=사망, 1=생존)", "이진 범주", "타겟 변수"),
    ("Pclass", "객실 등급 (1=1등석, 2=2등석, 3=3등석)", "순서형 범주", "사회경제적 지위의 대리변수"),
    ("Name", "승객 이름 (호칭 포함)", "문자열", "Title 파생에 사용"),
    ("Sex", "성별", "명목형 범주", ""),
    ("Age", "나이 (년)", "수치형(연속)", "결측 약 20%"),
    ("SibSp", "함께 탑승한 형제·자매·배우자 수", "수치형(이산)", ""),
    ("Parch", "함께 탑승한 부모·자녀 수", "수치형(이산)", ""),
    ("Ticket", "티켓 번호", "문자열", "모델에서 제외"),
    ("Fare", "티켓 요금 (파운드)", "수치형(연속)", "오른쪽으로 긴 꼬리"),
    ("Cabin", "객실 번호", "문자열", "결측 약 77%, Deck/HasCabin 파생"),
    ("Embarked", "탑승 항구 (C=Cherbourg, Q=Queenstown, S=Southampton)", "명목형 범주", "결측 2건"),
]


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {c for c, *_ in COLUMN_DESC}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Kaggle Titanic train.csv 형식이 아닙니다. 없는 컬럼: {sorted(missing)}")
    # pandas 버전에 상관없이 문자열 결측을 np.nan으로 통일
    for c in ["Name", "Sex", "Ticket", "Cabin", "Embarked"]:
        df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    return df


# ---------------------------------------------------------------------------
# STEP 02. EDA
# ---------------------------------------------------------------------------
NUM_RAW = ["Age", "SibSp", "Parch", "Fare"]
CAT_RAW = ["Pclass", "Sex", "Embarked"]


def iqr_outliers(s: pd.Series) -> tuple[int, float, float]:
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return int(((s < lo) | (s > hi)).sum()), float(lo), float(hi)


def run_eda(df: pd.DataFrame, fig_dir: Path, res_dir: Path) -> dict:
    out: dict = {"shape": list(df.shape)}

    # 기본 구조
    info = pd.DataFrame({"dtype": df.dtypes.astype(str), "non_null": df.notna().sum(),
                         "n_unique": df.nunique()})
    info.to_csv(res_dir / "eda_info.csv")
    df.describe().T.to_csv(res_dir / "eda_describe.csv")

    # 결측치 비율
    miss = (df.isna().mean() * 100).sort_values(ascending=False)
    miss = miss[miss > 0]
    miss.rename("missing_pct").to_csv(res_dir / "eda_missing.csv")
    out["missing_pct"] = miss.round(2).to_dict()
    fig, ax = plt.subplots(figsize=(6, 3))
    sns.barplot(x=miss.values, y=miss.index, ax=ax, color="#4C72B0")
    for i, v in enumerate(miss.values):
        ax.text(v + 1, i, f"{v:.1f}%", va="center")
    ax.set_xlabel("결측 비율 (%)")
    ax.set_ylabel("")
    ax.set_xlim(0, 100)
    ax.set_title("컬럼별 결측치 비율")
    savefig(fig, fig_dir / "eda_missing.png")

    # 타겟 분포
    vc = df[TARGET].value_counts().sort_index()
    out["target_counts"] = {int(k): int(v) for k, v in vc.items()}
    out["target_ratio"] = round(float(vc[1] / vc.sum()), 4)
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    sns.countplot(x=TARGET, data=df, ax=ax, hue=TARGET, palette=["#C44E52", "#4C72B0"], legend=False)
    for p, v in zip(ax.patches, vc.values):
        ax.annotate(f"{v} ({v / vc.sum():.1%})", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom")
    ax.set_xticks([0, 1], ["사망 (0)", "생존 (1)"])
    ax.set_xlabel("")
    ax.set_title("타겟 변수 분포")
    savefig(fig, fig_dir / "eda_target.png")

    # 히스토그램 (생존 여부별)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for ax, col in zip(axes.ravel(), NUM_RAW):
        bins = 30 if col in ("Age", "Fare") else range(int(df[col].max()) + 2)
        sns.histplot(data=df, x=col, hue=TARGET, bins=bins, ax=ax, multiple="stack",
                     palette=["#C44E52", "#4C72B0"])
        ax.set_title(f"{col} 분포 (생존 여부별)")
    savefig(fig, fig_dir / "eda_hist.png")

    # 왜도
    out["skew"] = {c: round(float(df[c].skew()), 3) for c in NUM_RAW}

    # 이상치 (IQR)
    rows = []
    for c in NUM_RAW:
        n, lo, hi = iqr_outliers(df[c].dropna())
        rows.append({"column": c, "n_outliers": n, "pct": round(n / df[c].notna().sum() * 100, 2),
                     "lower": round(lo, 2), "upper": round(hi, 2), "max": float(df[c].max())})
    outl = pd.DataFrame(rows)
    outl.to_csv(res_dir / "eda_outliers.csv", index=False)
    out["outliers"] = rows

    # 박스플롯
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6))
    for ax, col in zip(axes, NUM_RAW):
        sns.boxplot(data=df, x=TARGET, y=col, ax=ax, hue=TARGET, palette=["#C44E52", "#4C72B0"], legend=False)
        ax.set_xticks([0, 1], ["사망", "생존"])
        ax.set_xlabel("")
        ax.set_title(col)
    fig.suptitle("수치형 변수 박스플롯 (IQR 1.5배 밖 = 이상치)", y=1.02)
    savefig(fig, fig_dir / "eda_box.png")

    fig, ax = plt.subplots(figsize=(6, 3.6))
    sns.boxplot(data=df, x="Pclass", y="Fare", ax=ax, color="#8DA0CB")
    ax.set_title("객실 등급별 요금 (Fare)")
    savefig(fig, fig_dir / "eda_box_fare_pclass.png")

    # 상관관계 히트맵 (Sex, Embarked는 단순 숫자화하여 포함)
    corr_df = df[[TARGET, "Pclass", "Age", "SibSp", "Parch", "Fare"]].copy()
    corr_df["Sex_female"] = (df["Sex"] == "female").astype(int)
    corr_df["Embarked_C"] = (df["Embarked"] == "C").astype(int)
    corr_df["HasCabin"] = df["Cabin"].notna().astype(int)
    corr = corr_df.corr()
    corr.to_csv(res_dir / "eda_corr.csv")
    out["corr_with_target"] = corr[TARGET].drop(TARGET).round(3).sort_values(key=abs, ascending=False).to_dict()
    fig, ax = plt.subplots(figsize=(7, 5.6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, square=True,
                cbar_kws={"shrink": 0.8})
    ax.set_title("상관관계 히트맵 (Pearson)")
    savefig(fig, fig_dir / "eda_heatmap.png")

    # 범주형 변수별 생존율 (Countplot + Barplot)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    rates = {}
    for i, col in enumerate(CAT_RAW):
        sns.countplot(data=df, x=col, hue=TARGET, ax=axes[0, i], palette=["#C44E52", "#4C72B0"])
        axes[0, i].set_title(f"{col}별 인원")
        axes[0, i].legend(title="생존", labels=["사망", "생존"])
        r = df.groupby(col)[TARGET].mean()
        rates[col] = {str(k): round(float(v), 3) for k, v in r.items()}
        sns.barplot(data=df, x=col, y=TARGET, ax=axes[1, i], color="#55A868", errorbar=("ci", 95))
        axes[1, i].set_ylabel("생존율")
        axes[1, i].set_ylim(0, 1)
        axes[1, i].set_title(f"{col}별 생존율 (95% CI)")
    savefig(fig, fig_dir / "eda_count_bar.png")
    out["survival_rate_by"] = rates
    # 성별×객실등급 교차 생존율
    out["sex_pclass_rate"] = {f"{s}-{p}": round(float(v), 3) for (s, p), v in
                              df.groupby(["Sex", "Pclass"])[TARGET].mean().items()}
    return out


# ---------------------------------------------------------------------------
# STEP 03. 특성 공학 — 파생 변수 생성기 (sklearn Transformer)
# ---------------------------------------------------------------------------
TITLE_MAP = {"Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master",
             "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}
AGE_BINS = [0, 12, 18, 35, 60, 200]
AGE_LABELS = ["Child", "Teen", "YoungAdult", "Adult", "Senior"]
DERIVED_ALL = ["Title", "FamilySize", "IsAlone", "FarePerPerson", "AgeGroup", "HasCabin", "Deck"]


def extract_title(name: str) -> str:
    m = re.search(r",\s*([^\.]+)\.", str(name))
    t = m.group(1).strip() if m else "Rare"
    return TITLE_MAP.get(t, "Rare")


class TitanicFeatureBuilder(BaseEstimator, TransformerMixin):
    """원본 DataFrame → 모델 입력용 DataFrame.

    derived: 생성할 파생 변수 목록 (빈 리스트면 원본 변수만 사용)
    모든 파생 변수는 한 행의 값만으로 계산되므로 폴드 간 정보 누수가 없다.
    """

    def __init__(self, derived: tuple = tuple(DERIVED_ALL)):
        self.derived = derived

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        out = X[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]].copy()
        fam = X["SibSp"] + X["Parch"] + 1
        if "Title" in self.derived:
            out["Title"] = X["Name"].map(extract_title)
        if "FamilySize" in self.derived:
            out["FamilySize"] = fam
        if "IsAlone" in self.derived:
            out["IsAlone"] = (fam == 1).astype(int)
        if "FarePerPerson" in self.derived:
            out["FarePerPerson"] = X["Fare"] / fam
        if "AgeGroup" in self.derived:
            # 나이 결측 자체가 정보가 될 수 있으므로 'Unknown' 범주로 보존
            ag = pd.cut(X["Age"], bins=AGE_BINS, labels=AGE_LABELS, right=False).astype(object)
            out["AgeGroup"] = ag.where(ag.notna(), "Unknown")
        if "HasCabin" in self.derived:
            out["HasCabin"] = X["Cabin"].notna().astype(int)
        if "Deck" in self.derived:
            d = X["Cabin"].astype(object).str[0]
            out["Deck"] = d.where(d.notna() & (d != "T"), "U")  # T는 1건뿐이라 U(미상)에 병합
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(self.transform_columns_)

    @property
    def transform_columns_(self):
        base = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
        return base + [d for d in DERIVED_ALL if d in self.derived]


NUM_FEATURES = ["Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize", "IsAlone", "FarePerPerson", "HasCabin"]
CAT_FEATURES = ["Sex", "Embarked", "Title", "AgeGroup", "Deck"]

SCALERS = {"none": "passthrough", "standard": StandardScaler(), "minmax": MinMaxScaler(),
           "robust": RobustScaler()}


def make_encoder(kind: str):
    if kind == "onehot":
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if kind == "label":
        # Label Encoding을 입력 변수에 적용하는 sklearn 표준 구현 (범주 → 0,1,2,...)
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    raise ValueError(kind)


def make_selector(kind: str | None, k: int = TOP_N):
    if kind is None:
        return "passthrough"
    if kind == "rf":
        return SelectFromModel(RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=1),
                               max_features=k, threshold=-np.inf)
    if kind == "kbest":
        return SelectKBest(lambda X, y: mutual_info_classif(X, y, random_state=RANDOM_STATE), k=k)
    if kind == "rfe":
        return RFE(LogisticRegression(max_iter=5000), n_features_to_select=k)
    raise ValueError(kind)


def build_pipeline(model, impute: str = "median", encoder: str = "onehot", scaler: str = "standard",
                   derived: tuple = tuple(DERIVED_ALL), selector: str | None = None, k: int = TOP_N) -> Pipeline:
    builder = TitanicFeatureBuilder(derived=derived)
    cols = builder.transform_columns_
    num = [c for c in NUM_FEATURES if c in cols]
    cat = [c for c in CAT_FEATURES if c in cols]
    num_pipe = Pipeline([("impute", SimpleImputer(strategy=impute)), ("scale", clone(SCALERS[scaler])
                                                                         if scaler != "none" else "passthrough")])
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", make_encoder(encoder))])
    pre = ColumnTransformer([("num", num_pipe, num), ("cat", cat_pipe, cat)], verbose_feature_names_out=False)
    return Pipeline([("features", builder), ("preprocess", pre), ("select", make_selector(selector, k)),
                     ("model", clone(model))])


BASE_COLS = ["Pclass", "SibSp", "Parch", "Fare"]  # 결측도 없고 문자열도 아닌, 전처리 없이 쓸 수 있는 컬럼


def build_base_pipeline(model) -> Pipeline:
    """Base: 결측치 처리·인코딩·스케일링·파생변수·변수선택 모두 없음."""
    pick = FunctionTransformer(lambda X: X[BASE_COLS].to_numpy(dtype=float), feature_names_out=lambda *_: BASE_COLS)
    return Pipeline([("select_raw", pick), ("model", clone(model))])


# ---------------------------------------------------------------------------
# 평가 도구
# ---------------------------------------------------------------------------
CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)


def cv_eval(pipe, X, y, cv=CV) -> dict:
    r = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, return_train_score=True, n_jobs=-1)
    out = {}
    for m in METRICS:
        out[f"cv_{m}"] = r[f"test_{m}"].mean()
        out[f"cv_{m}_std"] = r[f"test_{m}"].std()
    out["train_accuracy"] = r["train_accuracy"].mean()
    out["gap_accuracy"] = out["train_accuracy"] - out["cv_accuracy"]
    out["train_roc_auc"] = r["train_roc_auc"].mean()
    out["gap_roc_auc"] = out["train_roc_auc"] - out["cv_roc_auc"]
    return out


def holdout_eval(pipe, X_tr, y_tr, X_te, y_te) -> tuple[dict, Pipeline]:
    p = clone(pipe).fit(X_tr, y_tr)
    pred = p.predict(X_te)
    proba = p.predict_proba(X_te)[:, 1]
    tr_pred = p.predict(X_tr)
    res = {"test_accuracy": accuracy_score(y_te, pred), "test_precision": precision_score(y_te, pred),
           "test_recall": recall_score(y_te, pred), "test_f1": f1_score(y_te, pred),
           "test_roc_auc": roc_auc_score(y_te, proba),
           "holdout_train_accuracy": accuracy_score(y_tr, tr_pred)}
    res["holdout_gap_accuracy"] = res["holdout_train_accuracy"] - res["test_accuracy"]
    return res, p


def n_features_after(pipe: Pipeline, X, y) -> int:
    p = clone(pipe).fit(X, y)
    if "preprocess" not in p.named_steps:
        return len(BASE_COLS)
    Z = p[:-1].transform(X.iloc[:5])
    return Z.shape[1]


def plot_ablation(df: pd.DataFrame, factor: str, title: str, path: Path, metric: str = "cv_roc_auc",
                  order=None) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    sns.barplot(data=df, x="model", y=metric, hue=factor, ax=ax, hue_order=order)
    lo = max(0.0, df[metric].min() - 0.05)
    ax.set_ylim(lo, min(1.0, df[metric].max() + 0.03))
    ax.set_ylabel(metric.replace("cv_", "CV ").upper().replace("ROC_AUC", "ROC-AUC"))
    ax.set_xlabel("")
    ax.set_title(title)
    ax.legend(title=factor, bbox_to_anchor=(1.01, 1), loc="upper left")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=7, padding=1)
    savefig(fig, path)


# ---------------------------------------------------------------------------
# 메인 실험
# ---------------------------------------------------------------------------
def main(data_path: Path, out_dir: Path) -> None:
    t0 = time.time()
    set_korean_font()
    fig_dir, res_dir = out_dir / "figures", out_dir / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {}

    # STEP 01 ---------------------------------------------------------------
    df = load_data(data_path)
    print(f"[STEP 01] data shape = {df.shape}")
    pd.DataFrame(COLUMN_DESC, columns=["컬럼", "설명", "타입", "비고"]).to_csv(res_dir / "column_desc.csv", index=False)
    summary["n_rows"], summary["n_cols"] = df.shape

    # STEP 02 ---------------------------------------------------------------
    summary["eda"] = run_eda(df, fig_dir, res_dir)
    print("[STEP 02] EDA done")

    # 파생 변수 분포 그림
    fb = TitanicFeatureBuilder().fit_transform(df)
    fb[TARGET] = df[TARGET]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    derived_rates = {}
    for ax, col in zip(axes, ["Title", "FamilySize", "AgeGroup", "Deck"]):
        order = AGE_LABELS + ["Unknown"] if col == "AgeGroup" else sorted(fb[col].unique())
        sns.barplot(data=fb, x=col, y=TARGET, ax=ax, order=order, color="#8172B2", errorbar=None)
        ax.set_ylim(0, 1)
        ax.set_ylabel("생존율")
        ax.set_title(f"{col}별 생존율")
        ax.tick_params(axis="x", rotation=45)
        derived_rates[col] = {str(k): [round(float(v), 3), int(n)] for (k, v), n in
                              zip(fb.groupby(col)[TARGET].mean().items(), fb.groupby(col)[TARGET].size())}
    savefig(fig, fig_dir / "fe_derived_rates.png")
    summary["derived_rates"] = derived_rates

    # 학습/테스트 분할 (테스트 20%는 최종 비교에만 사용)
    X = df.drop(columns=[TARGET])
    y = df[TARGET].to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    summary["split"] = {"train": len(X_tr), "test": len(X_te)}
    models = get_models()
    summary["models"] = list(models)
    print(f"[models] {list(models)}")

    # STEP 03-1 결측치 처리 비교 -----------------------------------------------
    rows = []
    for name, m in models.items():
        for imp in ["mean", "median", "most_frequent"]:
            r = cv_eval(build_pipeline(m, impute=imp, encoder="onehot", scaler="standard"), X_tr, y_tr)
            rows.append({"model": name, "imputation": imp, "n_train": len(X_tr), **r})
        # Drop NA: Age·Embarked 결측 행 삭제 (Cabin은 결측 77%라 행 삭제 시 데이터가 거의 남지 않음 → 컬럼 정보는 HasCabin/Deck로만 사용)
        mask = X_tr[["Age", "Embarked"]].notna().all(axis=1).to_numpy()
        r = cv_eval(build_pipeline(m, impute="median", encoder="onehot", scaler="standard"), X_tr[mask], y_tr[mask])
        rows.append({"model": name, "imputation": "drop_na", "n_train": int(mask.sum()), **r})
    imp_df = pd.DataFrame(rows)
    imp_df.to_csv(res_dir / "ablation_imputation.csv", index=False)
    plot_ablation(imp_df, "imputation", "결측치 처리 방법 비교 (One-Hot + Standard, 5-fold×3 CV)",
                  fig_dir / "abl_imputation.png", order=["mean", "median", "most_frequent", "drop_na"])
    # Drop NA 시 삭제된 행의 생존율 (편향 확인)
    summary["dropna"] = {"kept": int(mask.sum()), "dropped": int((~mask).sum()),
                         "surv_rate_kept": round(float(y_tr[mask].mean()), 3),
                         "surv_rate_dropped": round(float(y_tr[~mask].mean()), 3)}
    # 대체값 자체
    summary["impute_values_age"] = {"mean": round(float(X_tr["Age"].mean()), 2),
                                    "median": float(X_tr["Age"].median()),
                                    "most_frequent": float(X_tr["Age"].mode()[0])}
    print("[STEP 03-1] imputation done")

    # STEP 03-2 인코딩 비교 -----------------------------------------------------
    rows = []
    for name, m in models.items():
        for enc in ["onehot", "label"]:
            p = build_pipeline(m, impute="median", encoder=enc, scaler="standard")
            r = cv_eval(p, X_tr, y_tr)
            rows.append({"model": name, "encoding": enc, "n_features": n_features_after(p, X_tr, y_tr), **r})
    enc_df = pd.DataFrame(rows)
    enc_df.to_csv(res_dir / "ablation_encoding.csv", index=False)
    plot_ablation(enc_df, "encoding", "범주형 인코딩 비교 (Median + Standard)", fig_dir / "abl_encoding.png",
                  order=["onehot", "label"])
    print("[STEP 03-2] encoding done")

    # STEP 03-3 스케일링 비교 ---------------------------------------------------
    rows = []
    for name, m in models.items():
        for sc in ["none", "standard", "minmax", "robust"]:
            r = cv_eval(build_pipeline(m, impute="median", encoder="onehot", scaler=sc), X_tr, y_tr)
            rows.append({"model": name, "scaling": sc, **r})
    sc_df = pd.DataFrame(rows)
    sc_df.to_csv(res_dir / "ablation_scaling.csv", index=False)
    plot_ablation(sc_df, "scaling", "스케일링 비교 (Median + One-Hot)", fig_dir / "abl_scaling.png",
                  order=["none", "standard", "minmax", "robust"])
    # 스케일링 없는 LR의 수렴 반복 횟수 (스케일링이 최적화에 주는 영향)
    iters = {}
    for sc in ["none", "standard", "minmax", "robust"]:
        p = build_pipeline(LogisticRegression(max_iter=5000), impute="median", encoder="onehot", scaler=sc).fit(X_tr, y_tr)
        iters[sc] = int(p.named_steps["model"].n_iter_[0])
    summary["lr_iterations"] = iters
    print("[STEP 03-3] scaling done")

    # STEP 03-4 파생 변수 효과 --------------------------------------------------
    rows = []
    configs = {"원본만": tuple(), **{f"+{d}": (d,) for d in DERIVED_ALL}, "전체 파생": tuple(DERIVED_ALL)}
    for name, m in models.items():
        for label, der in configs.items():
            r = cv_eval(build_pipeline(m, impute="median", encoder="onehot", scaler="standard", derived=der), X_tr, y_tr)
            rows.append({"model": name, "derived": label, **r})
    der_df = pd.DataFrame(rows)
    der_df.to_csv(res_dir / "ablation_derived.csv", index=False)
    piv = der_df.pivot(index="derived", columns="model", values="cv_roc_auc").reindex(list(configs))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    base_row = piv.loc["원본만"]
    (piv - base_row).plot(kind="barh", ax=ax, width=0.8)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("ROC-AUC 변화량 (원본 변수만 사용 대비)")
    ax.set_ylabel("")
    ax.set_title("파생 변수 추가 효과 (CV ROC-AUC)")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
    savefig(fig, fig_dir / "abl_derived.png")
    print("[STEP 03-4] derived done")

    # STEP 04 Feature Selection --------------------------------------------
    # 4-a) RF 중요도 순위 (One-Hot 기준, 학습 데이터 전체)
    p_full = build_pipeline(RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE, n_jobs=-1),
                            impute="median", encoder="onehot", scaler="standard").fit(X_tr, y_tr)
    feat_names = p_full.named_steps["preprocess"].get_feature_names_out()
    imp = pd.Series(p_full.named_steps["model"].feature_importances_, index=feat_names).sort_values(ascending=False)
    imp.rename("rf_importance").to_csv(res_dir / "fs_rf_importance.csv")
    summary["n_features_onehot"] = len(feat_names)
    summary["top_features_rf"] = imp.head(TOP_N).round(4).to_dict()

    # 4-b) 선택 개수 k에 따른 성능 곡선 (3가지 방법)
    ks = [3, 5, 8, 12, 16, 20, len(feat_names)]
    rows = []
    for sel in ["rf", "kbest", "rfe"]:
        for k in ks:
            for name in ["LogisticRegression", "RandomForest"]:
                p = build_pipeline(models[name], impute="median", encoder="onehot", scaler="standard",
                                   selector=sel if k < len(feat_names) else None, k=k)
                r = cv_eval(p, X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE))
                rows.append({"selector": sel, "k": k, "model": name, **r})
    fs_df = pd.DataFrame(rows)
    fs_df.to_csv(res_dir / "fs_k_curve.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    label_map = {"rf": "RF Importance", "kbest": "SelectKBest(MI)", "rfe": "RFE(LR)"}
    for ax, name in zip(axes, ["LogisticRegression", "RandomForest"]):
        d = fs_df[fs_df.model == name]
        for sel, g in d.groupby("selector"):
            ax.plot(g["k"], g["cv_roc_auc"], marker="o", label=label_map[sel])
        ax.axvline(TOP_N, ls="--", color="gray", lw=0.8)
        ax.set_title(f"{name}: 선택 변수 수에 따른 CV ROC-AUC")
        ax.set_xlabel("선택한 변수 수 k")
        ax.set_ylabel("CV ROC-AUC")
        ax.legend()
    savefig(fig, fig_dir / "fs_k_curve.png")

    # 4-c) 제거 전/후 비교 (상위 N개)
    rows = []
    for name, m in models.items():
        for sel in [None, "rf", "kbest", "rfe"]:
            p = build_pipeline(m, impute="median", encoder="onehot", scaler="standard", selector=sel)
            r = cv_eval(p, X_tr, y_tr)
            h, _ = holdout_eval(p, X_tr, y_tr, X_te, y_te)
            rows.append({"model": name, "selection": "없음(전체)" if sel is None else label_map[sel],
                         "n_features": len(feat_names) if sel is None else TOP_N, **r, **h})
    fsc_df = pd.DataFrame(rows)
    fsc_df.to_csv(res_dir / "fs_before_after.csv", index=False)
    # 선택된 변수 목록 (각 방법)
    chosen = {}
    for sel in ["rf", "kbest", "rfe"]:
        p = build_pipeline(LogisticRegression(max_iter=5000), selector=sel).fit(X_tr, y_tr)
        mask_sel = p.named_steps["select"].get_support()
        chosen[label_map[sel]] = list(p.named_steps["preprocess"].get_feature_names_out()[mask_sel])
    summary["selected_features"] = chosen

    # RF 중요도 그림
    fig, ax = plt.subplots(figsize=(7, 6))
    colors = ["#4C72B0" if i < TOP_N else "#BBBBBB" for i in range(len(imp))]
    ax.barh(imp.index[::-1], imp.values[::-1], color=colors[::-1])
    ax.set_title(f"Random Forest Feature Importance (상위 {TOP_N}개 = 파란색)")
    ax.set_xlabel("Mean Decrease in Impurity")
    savefig(fig, fig_dir / "fs_rf_importance.png")
    print("[STEP 04] feature selection done")

    # STEP 05 + 5. 실험 비교표 ------------------------------------------------
    experiments = {
        "Base": dict(kind="base", desc=("없음", "없음", "없음", "X")),
        "Exp-1": dict(impute="mean", encoder="onehot", scaler="standard", selector=None,
                      desc=("Mean", "One-Hot", "Standard", "X")),
        "Exp-2": dict(impute="median", encoder="label", scaler="minmax", selector="rf",
                      desc=("Median", "Label", "MinMax", "O (RF Top-8)")),
        "Exp-3": dict(impute="most_frequent", encoder="onehot", scaler="robust", selector="rf",
                      desc=("Most Frequent", "One-Hot", "Robust", "O (RF Top-8)")),
    }
    rows, fitted = [], {}
    for ename, cfg in experiments.items():
        for name, m in models.items():
            if cfg.get("kind") == "base":
                p = build_base_pipeline(m)
            else:
                p = build_pipeline(m, impute=cfg["impute"], encoder=cfg["encoder"], scaler=cfg["scaler"],
                                   selector=cfg["selector"])
            r = cv_eval(p, X_tr, y_tr)
            h, fp = holdout_eval(p, X_tr, y_tr, X_te, y_te)
            fitted[(ename, name)] = fp
            d = cfg["desc"]
            rows.append({"experiment": ename, "imputation": d[0], "encoding": d[1], "scaling": d[2],
                         "feature_selection": d[3], "model": name, **r, **h})
        print(f"[STEP 05] {ename} done")
    exp_df = pd.DataFrame(rows)

    # 가산점: GridSearchCV (전처리 선택지 + 하이퍼파라미터를 함께 탐색) ---------------
    gs_results = {}
    grids = {
        "LogisticRegression": {"model__C": [0.01, 0.1, 1, 10], "preprocess__num__scale": [StandardScaler(), RobustScaler(), MinMaxScaler()],
                               "preprocess__num__impute__strategy": ["mean", "median"], "select": ["passthrough", make_selector("rf", TOP_N)]},
        "RandomForest": {"model__max_depth": [4, 6, 8, None], "model__min_samples_leaf": [1, 3],
                         "model__max_features": ["sqrt", 0.5],
                         "preprocess__num__impute__strategy": ["mean", "median"]},
        "HistGradientBoosting": {"model__learning_rate": [0.03, 0.1], "model__max_depth": [3, None],
                                 "model__max_leaf_nodes": [15, 31], "model__l2_regularization": [0.0, 1.0],
                                 "preprocess__num__impute__strategy": ["mean", "median"]},
    }
    for name, grid in grids.items():
        base = build_pipeline(models[name], impute="median", encoder="onehot", scaler="standard")
        gs = GridSearchCV(base, grid, scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
                          n_jobs=-1, refit=True)
        gs.fit(X_tr, y_tr)
        best = gs.best_estimator_
        r = cv_eval(best, X_tr, y_tr)
        h, fp = holdout_eval(best, X_tr, y_tr, X_te, y_te)
        fitted[("Exp-4", name)] = fp
        params = {k: (type(v).__name__ if not isinstance(v, (int, float, str, type(None))) else v)
                  for k, v in gs.best_params_.items()}
        if "select" in gs.best_params_:
            s = gs.best_params_["select"]
            params["select"] = "없음" if s == "passthrough" else f"RF Top-{s.max_features}"
        gs_results[name] = {"best_params": params, "best_cv_auc": round(float(gs.best_score_), 4),
                            "n_candidates": len(gs.cv_results_["params"])}
        rows.append({"experiment": "Exp-4", "imputation": params.get("preprocess__num__impute__strategy", ""),
                     "encoding": "One-Hot", "scaling": params.get("preprocess__num__scale", "Standard"),
                     "feature_selection": params.get("select", "X"), "model": name, **r, **h})
    summary["gridsearch"] = gs_results
    exp_df = pd.DataFrame(rows)
    exp_df.to_csv(res_dir / "experiments.csv", index=False)
    print("[STEP 05] GridSearch done")

    # 실험표 히트맵 그림
    piv = exp_df.pivot(index="experiment", columns="model", values="test_roc_auc")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    sns.heatmap(piv, annot=True, fmt=".3f", cmap="Blues", ax=ax, cbar=False)
    ax.set_title("실험별 Test ROC-AUC")
    ax.set_xlabel("")
    ax.set_ylabel("")
    savefig(fig, fig_dir / "exp_heatmap_auc.png")
    piv = exp_df.pivot(index="experiment", columns="model", values="cv_accuracy")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    sns.heatmap(piv, annot=True, fmt=".3f", cmap="Greens", ax=ax, cbar=False)
    ax.set_title("실험별 CV Accuracy (5-fold × 3)")
    ax.set_xlabel("")
    ax.set_ylabel("")
    savefig(fig, fig_dir / "exp_heatmap_acc.png")

    # 최종 모델 선정: CV ROC-AUC 최고 (테스트셋으로 고르지 않음)
    best_row = exp_df.sort_values("cv_roc_auc", ascending=False).iloc[0]
    best_key = (best_row["experiment"], best_row["model"])
    best_pipe = fitted[best_key]
    summary["best"] = {"experiment": best_key[0], "model": best_key[1],
                       **{k: round(float(best_row[k]), 4) for k in
                          ["cv_roc_auc", "cv_accuracy", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]}}

    # ROC 곡선 + 혼동행렬
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ename, mname in [("Base", "LogisticRegression"), ("Base", "RandomForest"), ("Exp-1", "LogisticRegression"),
                         ("Exp-3", "RandomForest"), best_key]:
        RocCurveDisplay.from_estimator(fitted[(ename, mname)], X_te, y_te, ax=axes[0], name=f"{ename} {mname}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set_title("ROC Curve (Test)")
    cm = confusion_matrix(y_te, best_pipe.predict(X_te))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1], cbar=False,
                xticklabels=["사망", "생존"], yticklabels=["사망", "생존"])
    axes[1].set_xlabel("예측")
    axes[1].set_ylabel("실제")
    axes[1].set_title(f"혼동행렬: {best_key[0]} {best_key[1]}")
    savefig(fig, fig_dir / "eval_roc_cm.png")
    summary["best_confusion"] = cm.tolist()

    # 가산점: 설명 가능성 — Permutation Importance(원본 컬럼 단위) + 불순도 중요도 비교 + PDP ---------
    raw_cols = ["Pclass", "Name", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"]
    pi = permutation_importance(best_pipe, X_te, y_te, scoring="roc_auc", n_repeats=30,
                                random_state=RANDOM_STATE, n_jobs=-1)
    pi_df = pd.DataFrame({"feature": X_te.columns, "mean": pi.importances_mean, "std": pi.importances_std})
    pi_df = pi_df[pi_df.feature.isin(raw_cols)].sort_values("mean", ascending=True)
    pi_df.to_csv(res_dir / "xai_permutation.csv", index=False)
    summary["permutation_importance"] = {r.feature: [round(r.mean, 4), round(r.std, 4)]
                                         for r in pi_df.sort_values("mean", ascending=False).itertuples()}

    rf_tuned = fitted[("Exp-4", "RandomForest")]
    names_t = rf_tuned.named_steps["preprocess"].get_feature_names_out()
    sel_step = rf_tuned.named_steps["select"]
    if sel_step != "passthrough":
        names_t = names_t[sel_step.get_support()]
    mdi = pd.Series(rf_tuned.named_steps["model"].feature_importances_, index=names_t)
    Zte = rf_tuned[:-1].transform(X_te)
    pi_t = permutation_importance(rf_tuned.named_steps["model"], Zte, y_te, scoring="roc_auc", n_repeats=30,
                                  random_state=RANDOM_STATE, n_jobs=-1)
    pit = pd.Series(pi_t.importances_mean, index=names_t)
    top = mdi.sort_values(ascending=False).head(12).index
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    axes[0].barh(pi_df.feature, pi_df["mean"], xerr=pi_df["std"], color="#4C72B0", capsize=3)
    axes[0].set_title(f"원본 컬럼 Permutation Importance\n({best_key[0]} {best_key[1]}, Test, 30회)")
    axes[0].set_xlabel("ROC-AUC 감소량")
    comp = pd.DataFrame({"MDI(불순도)": mdi[top] / mdi[top].sum(), "Permutation": pit[top].clip(lower=0) / max(pit[top].clip(lower=0).sum(), 1e-9)})
    comp[::-1].plot(kind="barh", ax=axes[1], width=0.8)
    axes[1].set_title("튜닝된 RF: MDI vs Permutation (정규화)")
    axes[1].set_xlabel("상대 중요도")
    # 누적 중요도 곡선
    cum = mdi.sort_values(ascending=False).cumsum()
    axes[2].plot(range(1, len(cum) + 1), cum.values, marker="o")
    axes[2].axhline(0.9, ls="--", color="gray", lw=0.8)
    axes[2].set_xlabel("상위 변수 개수")
    axes[2].set_ylabel("누적 MDI 중요도")
    axes[2].set_title("누적 중요도 곡선 (90% 기준선)")
    savefig(fig, fig_dir / "xai_importance.png")
    summary["n_features_for_90pct"] = int((cum.values < 0.9).sum() + 1)

    # PDP: 원본 수치 컬럼에 대한 부분 의존도 (파이프라인 전체를 통과)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    X_pdp = X_tr.dropna(subset=["Age"]).copy()  # 결측이 있으면 PDP 격자가 NaN이 됨
    X_pdp[["Age", "Fare", "SibSp", "Parch"]] = X_pdp[["Age", "Fare", "SibSp", "Parch"]].astype(float)
    PartialDependenceDisplay.from_estimator(rf_tuned, X_pdp, ["Age", "Fare", "SibSp"], ax=axes,
                                            kind="average", grid_resolution=30)
    for a in axes:
        a.set_ylim(0.2, 0.7)
    fig.suptitle("Partial Dependence (튜닝된 RandomForest) — 평균 생존 확률", y=1.03)
    savefig(fig, fig_dir / "xai_pdp.png")

    # SHAP (설치되어 있으면)
    try:
        import shap
        Ztr = rf_tuned[:-1].transform(X_tr)
        explainer = shap.TreeExplainer(rf_tuned.named_steps["model"])
        sv = explainer.shap_values(Zte)
        sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if sv.ndim == 3 else sv)
        shap.summary_plot(sv, pd.DataFrame(Zte, columns=names_t), show=False)
        plt.savefig(fig_dir / "xai_shap_summary.png", dpi=150, bbox_inches="tight")
        plt.close()
        summary["shap"] = True
    except Exception as e:  # shap 미설치 등
        summary["shap"] = f"skipped: {type(e).__name__}"

    summary["runtime_sec"] = round(time.time() - t0, 1)
    with open(res_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    print(f"done in {summary['runtime_sec']}s → {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/train.csv"))
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    a = ap.parse_args()
    main(a.data, a.out)
