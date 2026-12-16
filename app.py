import os, platform
from math import pi
from datetime import datetime
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix


# & 'C:\Users\dohoo\AppData\Local\Python\pythoncore-3.15-64\python.exe' -m streamlit run app.py
# 이걸로 실행하기


# 0. 기본 설정 및 한글 폰트
def setup_korean_font():
    fonts = {"Windows": ["Malgun Gothic", "NanumGothic"], "Darwin": ["AppleGothic", "Apple SD Gothic Neo"]}.get(
        platform.system(), ["NanumGothic", "Noto Sans CJK KR"]
    )
    installed = {f.name for f in fm.fontManager.ttflist}
    for f in fonts:
        if f in installed:
            plt.rcParams["font.family"] = f
            break
    plt.rcParams["axes.unicode_minus"] = False

def render_fig(fig):
    st.pyplot(fig)
    plt.close(fig)

setup_korean_font()
st.set_page_config(page_title="Bio-Fit 건강 알리미", page_icon="🩺", layout="wide")
st.title("🩺 Bio-Fit 건강 알리미 챗봇 (핵심 7문항)")
st.caption("실제 설문 데이터(N=236) 기반 Python 수학 분석 + AI 디시전 트리 + 그래픽 건강 리포트")

DATA_FILE, LOG_FILE = "Untitled form.csv", "biofit_7q_log.csv"
REC_SLEEP, REC_EX_DAYS, REC_BF = 7.0, 3.5, 5.0

# 1. 핵심 7문항 정의
CHATBOT_QUESTIONS = [
    {"key": "sleep", "col": "2. 평소 하루 평균 수면 시간은 얼마나 되나요?", "question": "1. 요즘 하루 평균 몇 시간 정도 자나요?",
     "options": {"5시간 미만": "5시간 미만", "5~6시간": "5시간 이상~6시간 미만", "6~7시간": "6시간 이상~7시간 미만",
                 "7~8시간": "7시간 이상~8시간 미만", "8~9시간": "8시간 이상~9시간 미만", "9시간 이상": "9시간 이상"}},
    {"key": "morning_fatigue", "col": "17. 아침에 일어났을 때 피곤함을 느끼는 정도는 어느 정도인가요?", "question": "2. 아침에 일어났을 때 얼마나 피곤한가요?",
     "options": {"1점 (전혀 안 피곤함)": "1점: 전혀 피곤하지 않음", "2점 (조금 피곤함)": "2점: 조금 피곤함",
                 "3점 (보통)": "3점: 보통", "4점 (많이 피곤함)": "4점: 많이 피곤함", "5점 (매우 피곤함)": "5점: 매우 피곤함"}},
    {"key": "sleepiness", "col": "15. 수업 중 졸음을 느끼는 빈도는 어느 정도인가요?", "question": "3. 수업 시간에 얼마나 자주 졸리나요?",
     "options": {"거의 없음": "거의 없음", "가끔": "가끔", "보통": "보통", "자주": "자주", "거의 항상": "거의 항상"}},
    {"key": "exercise_days", "col": "6. 일주일에 운동을 며칠 정도 하나요?", "question": "4. 일주일에 운동을 며칠 정도 하나요?",
     "options": {"거의 안 함": "거의 하지 않음", "1~2일": "1~2일", "3~4일": "3~4일", "5~6일": "5~6일", "매일": "매일"}},
    {"key": "exercise_refresh", "col": "5. 운동 후 개운함을 만족하시나요?", "question": "5. 운동하고 나면 몸이 개운한 편인가요?",
     "options": {"1점 (전혀 안 개운함)": "1점: 전혀 개운하지 않음", "2점 (별로 안 개운함)": "2점: 별로 개운하지 않음",
                 "3점 (보통)": "3점: 보통", "4점 (개운함)": "4점: 개운함", "5점 (매우 개운함)": "5점: 매우 개운함"}},
    {"key": "breakfast", "col": "10. 아침 식사를 얼마나 자주 하나요?", "question": "6. 아침 식사는 일주일에 얼마나 자주 하나요?",
     "options": {"거의 안 먹음": "거의 먹지 않음", "주 1회 이하": "주 1회 이하", "주 2~3회": "주 2~3회", "주 4~6회": "주 4~6회", "매일 먹음": "매일 먹음"}},
    {"key": "stress", "col": "16. 평소 스트레스 정도는 어느 정도인가요?", "question": "7. 요즘 평소 스트레스는 어느 정도인가요?",
     "options": {"1점 (전혀 없음)": "1점: 전혀 스트레스받지 않음", "2점 (조금 받음)": "2점: 조금 스트레스받음",
                 "3점 (보통)": "3점: 보통", "4점 (많이 받음)": "4점: 많이 스트레스받음", "5점 (매우 심함)": "5점: 매우 스트레스받음"}},
]

# 2. 수치화 · 100점 채점 · 패턴 분류
MAPS = {
    "sleep": {"5시간 미만": 4.5, "5시간 이상~6시간 미만": 5.5, "6시간 이상~7시간 미만": 6.5, "7시간 이상~8시간 미만": 7.5, "8시간 이상~9시간 미만": 8.5, "9시간 이상": 9.5},
    "ex_days": {"거의 하지 않음": 0.0, "1~2일": 1.5, "3~4일": 3.5, "5~6일": 5.5, "매일": 7.0},
    "ex_mins": {"운동하지 않음": 0.0, "30분 미만": 15.0, "30분~1시간": 45.0, "1~2시간": 90.0, "2시간 이상": 150.0},
    "bf": {"거의 먹지 않음": 0.0, "주 1회 이하": 1.0, "주 2~3회": 2.5, "주 4~6회": 5.0, "매일 먹음": 7.0},
    "drowsy": {"거의 없음": 1.0, "가끔": 2.0, "보통": 3.0, "자주": 4.0, "거의 항상": 5.0},
}

def to_score(v):
    s = str(v).strip()
    return float(s[0]) if s and s[0].isdigit() else 3.0

def preprocess_dict(row):
    g = lambda col, d="": str(row.get(col, d)).strip()
    ex_d = MAPS["ex_days"].get(g("6. 일주일에 운동을 며칠 정도 하나요?"), 1.5)
    ex_m = MAPS["ex_mins"].get(g("7. 운동하는 날의 하루 평균 운동 시간은 얼마나 되나요?", "30분~1시간"), 30.0)
    return {
        "수면시간": MAPS["sleep"].get(g("2. 평소 하루 평균 수면 시간은 얼마나 되나요?"), 6.5),
        "운동개운함": to_score(g("5. 운동 후 개운함을 만족하시나요?", "3")),
        "주당운동일수": ex_d,
        "일평균운동시간": 0.0 if (ex_d == 0 or ex_m == 0) else round((ex_d * ex_m) / 7.0, 2),
        "아침식사빈도": MAPS["bf"].get(g("10. 아침 식사를 얼마나 자주 하나요?"), 2.5),
        "하루피로도": to_score(g("14. 평소 하루 동안 느끼는 피로도는 어느 정도인가요?", "3")),
        "수업중졸음": MAPS["drowsy"].get(g("15. 수업 중 졸음을 느끼는 빈도는 어느 정도인가요?"), 3.0),
        "스트레스": to_score(g("16. 평소 스트레스 정도는 어느 정도인가요?", "3")),
        "아침피로도": to_score(g("17. 아침에 일어났을 때 피곤함을 느끼는 정도는 어느 정도인가요?", "3")),
    }

def calc_biofit_score(r):
    s = round(min(15.0, max(0.0, (r["수면시간"] / REC_SLEEP) * 15.0)) + ((6.0 - r["아침피로도"]) / 5.0) * 10.0, 1)
    e = round(min(15.0, (r["주당운동일수"] / REC_EX_DAYS) * 15.0) + (r["운동개운함"] / 5.0) * 10.0, 1)
    d = round((r["아침식사빈도"] / 7.0) * 25.0, 1)
    c = round(((6.0 - r["수업중졸음"]) / 5.0) * 12.5 + ((6.0 - r["스트레스"]) / 5.0) * 12.5, 1)
    return {"수면": s, "운동": e, "식습관": d, "컨디션": c, "총점": round(s + e + d + c, 1)}

def classify_pattern(r):
    if r["수면시간"] >= 6.5 and r["아침피로도"] <= 2 and r["수업중졸음"] <= 2: return "균형 활력형"
    if r["수면시간"] <= 5.5 and (r["아침피로도"] >= 4 or r["수업중졸음"] >= 4): return "수면 부족·학업 피로형"
    if r["스트레스"] >= 4 and (r["아침피로도"] >= 3 or r["수업중졸음"] >= 3): return "스트레스·긴장 누적형"
    if r["주당운동일수"] < 1.5 or r["아침식사빈도"] <= 2.5: return "활동·식습관 불균형형"
    return "생활 리듬 관리형"

def get_badge(score):
    return "🏆 최상위 활력 등급 (S)" if score >= 80 else ("🟢 건강한 균형 등급 (A)" if score >= 68 else ("🟡 생활 리듬 주의 등급 (B)" if score >= 55 else "🔴 집중 건강 관리 등급 (C)"))

# 3. 개인별 비주얼 차트 3종
def draw_user_charts(scores, peer_avg, all_scores, top_pct, u):
    # ① 레이더 차트
    fig1, ax1 = plt.subplots(figsize=(4.6, 4.3), subplot_kw=dict(polar=True))
    cats = ["수면\n(25점)", "운동\n(25점)", "식습관\n(25점)", "컨디션\n(25점)"]
    keys = ["수면", "운동", "식습관", "컨디션"]
    angles = np.linspace(0, 2 * pi, 4, endpoint=False).tolist()
    ax1.set_theta_offset(pi / 2); ax1.set_theta_direction(-1)
    for vals, style, col, lbl, alp in [([peer_avg[k] for k in keys], "--", "#64748b", "친구 평균", 0.18),
                                       ([scores[k] for k in keys], "-o", "#2563eb", "나의 점수", 0.28)]:
        ax1.plot(angles + angles[:1], vals + vals[:1], style, lw=2, color=col, label=lbl)
        ax1.fill(angles + angles[:1], vals + vals[:1], color=col, alpha=alp)
    ax1.set_xticks(angles); ax1.set_xticklabels(cats, fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 25); ax1.set_yticks([5, 10, 15, 20, 25]); ax1.set_title("① 나의 4대 건강 밸런스", fontsize=11, fontweight="bold", pad=15)
    ax1.legend(loc="upper right", bbox_to_anchor=(1.28, 1.12), fontsize=8.5); plt.tight_layout()

    # ② 분포 히스토그램
    fig2, ax2 = plt.subplots(figsize=(4.8, 4.1))
    my_s, avg_s = scores["총점"], all_scores.mean()
    ax2.hist(all_scores, bins=15, color="#cbd5e1", edgecolor="white")
    ax2.axvline(avg_s, color="#475569", ls="--", lw=1.8, label=f"전체 평균 ({avg_s:.1f}점)")
    ax2.axvline(my_s, color="#ef4444", ls="-", lw=2.8, label=f"나의 점수 ({my_s:.1f}점)")
    ym = ax2.get_ylim()[1]
    ax2.annotate(f"내 위치\n(상위 {top_pct}%)", xy=(my_s, ym * 0.72), xytext=(my_s + (-23 if my_s > 72 else 7), ym * 0.84),
                 arrowprops=dict(arrowstyle="->", color="#ef4444", lw=2), fontsize=9, fontweight="bold", color="#dc2626",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#fee2e2", ec="#ef4444"))
    ax2.set_title(f"② {len(all_scores)}명 중 나의 점수 위치", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Bio-Fit 종합 점수 (100점 만점)"); ax2.set_ylabel("학생 수 (명)")
    ax2.legend(loc="upper left", fontsize=8.5); ax2.grid(axis="y", ls="--", alpha=0.4); plt.tight_layout()

    # ③ 신호등 달성률 차트
    fig3, ax3 = plt.subplots(figsize=(5.0, 4.1))
    labels = ["하루 수면", "주당 운동", "아침 식사", "수업 집중도", "스트레스 여유"]
    pcts = [(u["수면시간"]/REC_SLEEP)*100, (u["주당운동일수"]/REC_EX_DAYS)*100, (u["아침식사빈도"]/REC_BF)*100,
            ((6.0-u["수업중졸음"])/4.0)*100, ((6.0-u["스트레스"])/4.0)*100]
    txts = [f"{u['수면시간']}시간", f"주 {u['주당운동일수']:.1f}일", f"주 {u['아침식사빈도']:.1f}회", f"졸음 {u['수업중졸음']:.0f}단계", f"스트레스 {u['스트레스']:.0f}점"]
    lens = [min(130, p) for p in pcts]
    cols = ["#10b981" if p >= 100 else ("#f59e0b" if p >= 70 else "#ef4444") for p in pcts]
    y = np.arange(5)
    ax3.barh(y, lens, height=0.55, color=cols, alpha=0.9)
    ax3.axvline(100, color="#059669", ls="--", lw=1.8, label="권장 기준 (100%)")
    for i, (bl, rp, t) in enumerate(zip(lens, pcts, txts)):
        ax3.text(bl + 3, i, f"{rp:.0f}% ({t})", va="center", fontsize=8.5, fontweight="bold")
    ax3.set_yticks(y); ax3.set_yticklabels(labels, fontsize=9.5, fontweight="bold"); ax3.invert_yaxis(); ax3.set_xlim(0, 195)
    ax3.set_title("③ 핵심 습관 신호등 달성률", fontsize=11, fontweight="bold"); ax3.set_xlabel("권장 기준 달성률 (%)")
    ax3.legend(loc="lower right", fontsize=8.5); ax3.grid(axis="x", ls="--", alpha=0.4); plt.tight_layout()
    return fig1, fig2, fig3

# 4. CSV 로드 & AI 디시전 트리 학습
def read_csv_safely(src):
    for enc in ["utf-8-sig", "utf-8", "cp949", "euc-kr"]:
        try:
            if hasattr(src, "seek"): src.seek(0)
            return pd.read_csv(src, encoding=enc)
        except Exception: continue
    raise ValueError("CSV 인코딩 오류: UTF-8로 저장해 주세요.")

@st.cache_data
def prepare_dataset(raw_df):
    proc = pd.DataFrame([preprocess_dict(row) for _, row in raw_df.iterrows()])
    proc["피로위험군"] = np.where((proc["하루피로도"] + proc["수업중졸음"] + proc["아침피로도"]) / 3.0 >= 3.5, "피로 고위험군", "안정/보통군")
    sc = [calc_biofit_score(r) for _, r in proc.iterrows()]
    for k in ["수면", "운동", "식습관", "컨디션", "총점"]: proc[f"점수_{k}"] = [x[k] for x in sc]
    return proc

st.sidebar.header("📂 데이터 및 시스템 설정")
uploaded_csv = st.sidebar.file_uploader("설문 CSV 직접 업로드 (선택)", type=["csv"])
if uploaded_csv is not None: raw_df = read_csv_safely(uploaded_csv)
elif os.path.exists(DATA_FILE): raw_df = read_csv_safely(DATA_FILE)
else: st.error(f"'{DATA_FILE}' 파일이 없습니다. CSV를 업로드해 주세요."); st.stop()

df = prepare_dataset(raw_df)
peer_avg = {k: df[f"점수_{k}"].mean() for k in ["수면", "운동", "식습관", "컨디션", "총점"]}

ML_FEATURES = ["수면시간", "운동개운함", "주당운동일수", "아침식사빈도", "스트레스"]
X, y = df[ML_FEATURES], df["피로위험군"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
dt_model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=12, random_state=42).fit(X_train, y_train)
y_pred = dt_model.predict(X_test)
test_acc = accuracy_score(y_test, y_pred) * 100
cv_acc = cross_val_score(dt_model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42)).mean() * 100
cm = confusion_matrix(y_test, y_pred, labels=["안정/보통군", "피로 고위험군"])

# 5. 전체 데이터 수학 분석 & AI 검증 대시보드
with st.expander(f"📊 ② 전체 데이터 수학 분석 & ③ AI 모델 검증 리포트 (N={len(df)}명)", expanded=False):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("평균 수면 시간", f"{df['수면시간'].mean():.2f} 시간")
    c2.metric("주당 평균 운동", f"{df['주당운동일수'].mean():.2f} 일")
    c3.metric("평균 아침 피로도", f"{df['아침피로도'].mean():.2f} / 5.0 점")
    c4.metric("평균 Bio-Fit 점수", f"{df['점수_총점'].mean():.1f} / 100 점")
    st.markdown(f"- **핵심 상관계수:** 수면 ↔ 아침피로 `{df['수면시간'].corr(df['아침피로도']):.3f}` | 운동개운함 ↔ 하루피로 `{df['운동개운함'].corr(df['하루피로도']):.3f}` | 스트레스 ↔ 하루피로 `{df['스트레스'].corr(df['하루피로도']):.3f}`\n"
                f"- **③ AI 검증:** 테스트 정확도 **`{test_acc:.1f}%`** / 5-Fold 교차검증 **`{cv_acc:.1f}%`** *(안정군 {cm[0,0]}/{cm[0].sum()}, 고위험군 {cm[1,1]}/{cm[1].sum()})*")
    g1, g2 = st.columns(2)
    with g1:
        f1, a1 = plt.subplots(figsize=(6, 3.3))
        sg = df.groupby("수면시간")[["아침피로도", "수업중졸음"]].mean(); xs = np.arange(len(sg))
        a1.bar(xs - 0.18, sg["아침피로도"], 0.35, label="아침 피로도", color="#3b82f6")
        a1.bar(xs + 0.18, sg["수업중졸음"], 0.35, label="수업 중 졸음", color="#f59e0b")
        a1.set_xticks(xs); a1.set_xticklabels([f"{h}시간" for h in sg.index]); a1.set_ylim(0, 5.2)
        a1.set_title("① 수면 시간에 따른 피로도·졸음"); a1.legend(); a1.grid(axis="y", ls="--", alpha=0.4); plt.tight_layout()
        render_fig(f1)
    with g2:
        f2, a2 = plt.subplots(figsize=(6, 3.3))
        eb = pd.cut(df["일평균운동시간"], bins=[-0.1, 0.1, 15, 30, 60, 200], labels=["0분", "1~15분", "16~30분", "31~60분", "60분+"])
        eg = df.groupby(eb, observed=False)["하루피로도"].mean()
        bars = a2.bar(eg.index.astype(str), eg.values, color=["#94a3b8", "#60a5fa", "#60a5fa", "#10b981", "#f97316"])
        for b in bars: a2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.08, f"{b.get_height():.2f}", ha="center", fontsize=9)
        a2.set_ylim(0, 4.5); a2.set_title("② 일평균 운동 시간별 하루 피로도"); a2.grid(axis="y", ls="--", alpha=0.4); plt.tight_layout()
        render_fig(f2)
    with st.expander("🌳 디시전 트리(Decision Tree) 구조 보기"):
        ft, at = plt.subplots(figsize=(12, 4.5))
        plot_tree(dt_model, feature_names=ML_FEATURES, class_names=dt_model.classes_, filled=True, rounded=True, fontsize=9, ax=at)
        plt.tight_layout(); render_fig(ft)

# 6. 챗봇 진행 & 결과 리포트
def reset_chat():
    st.session_state.update(step=0, answers={}, history=[], saved=False)

if "step" not in st.session_state: reset_chat()

st.divider()
h1, h2, h3 = st.columns([3.5, 1.2, 1.2])
h1.subheader("💬 ④ Bio-Fit 건강 알리미 상담창")
if h2.button("⬅️ 이전 질문으로", disabled=(st.session_state.step == 0), use_container_width=True):
    st.session_state.step -= 1
    if st.session_state.history: st.session_state.history.pop()
    st.session_state.answers.pop(CHATBOT_QUESTIONS[st.session_state.step]["col"], None)
    st.session_state.saved = False; st.rerun()
if h3.button("🔄 처음부터 다시하기", use_container_width=True):
    reset_chat(); st.rerun()

st.progress(min(st.session_state.step / len(CHATBOT_QUESTIONS), 1.0), text=f"진행률: {st.session_state.step} / {len(CHATBOT_QUESTIONS)} 문항")

if st.session_state.step < len(CHATBOT_QUESTIONS):
    for q_txt, a_txt in st.session_state.history:
        st.chat_message("assistant").markdown(q_txt)
        st.chat_message("user").markdown(f"**{a_txt}**")
    cq = CHATBOT_QUESTIONS[st.session_state.step]
    opts = list(cq["options"].items())
    with st.chat_message("assistant"):
        st.markdown(f"**{cq['question']}**")
        if cq["key"] == "exercise_refresh" and st.session_state.answers.get("6. 일주일에 운동을 며칠 정도 하나요?") == "거의 하지 않음":
            st.caption("💡 운동을 거의 안 하신다면 평소 몸 컨디션 기준('3점 (보통)')을 선택해 주세요.")
        cols = st.columns(min(len(opts), 3))
        for idx, (lbl, val) in enumerate(opts):
            if cols[idx % 3].button(lbl, key=f"btn_{st.session_state.step}_{idx}", use_container_width=True):
                st.session_state.answers[cq["col"]] = val
                st.session_state.history.append((cq["question"], lbl))
                st.session_state.step += 1; st.rerun()
else:
    with st.expander("📝 내가 선택한 7개 응답 내역 펼쳐보기", expanded=False):
        for q_txt, a_txt in st.session_state.history: st.write(f"**{q_txt}** 👉 `{a_txt}`")

    u = preprocess_dict(st.session_state.answers)
    in_df = pd.DataFrame([[u[f] for f in ML_FEATURES]], columns=ML_FEATURES)
    pred_risk = dt_model.predict(in_df)[0]
    risk_prob = dt_model.predict_proba(in_df)[0][list(dt_model.classes_).index("피로 고위험군")] * 100
    scores, pattern = calc_biofit_score(u), classify_pattern(u)
    top_pct = max(1, round((df["점수_총점"] > scores["총점"]).mean() * 100))
    areas = ["수면", "운동", "식습관", "컨디션"]
    weak1, weak2, strong = sorted(areas, key=lambda k: scores[k])[0], sorted(areas, key=lambda k: scores[k])[1], max(areas, key=lambda k: scores[k])

    if not st.session_state.saved:
        rec = {"응답시각": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), **st.session_state.answers, "BioFit총점": scores["총점"], "AI피로위험예측": pred_risk, "생활패턴": pattern}
        pd.DataFrame([rec]).to_csv(LOG_FILE, mode="a", header=not os.path.exists(LOG_FILE), index=False, encoding="utf-8-sig")
        st.session_state.saved = True

    st.success(f"🎉 **Bio-Fit 핵심 7문항 정밀 분석 완료!** — **{get_badge(scores['총점'])}**")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🏅 Bio-Fit 종합 점수", f"{scores['총점']} / 100점", delta=f"평균 대비 {scores['총점'] - peer_avg['총점']:+.1f}점")
    k2.metric("📈 236명 중 내 위치", f"상위 {top_pct}%", delta=f"강점: {strong} ({scores[strong]}점)")
    k3.metric("🤖 AI 피로 위험 예측", "🔴 고위험군" if pred_risk == "피로 고위험군" else "🟢 안정/보통군", delta=f"고위험 확률 {risk_prob:.1f}%", delta_color="inverse")
    k4.metric("🧭 나의 생활 패턴", pattern, delta=f"최우선 개선: {weak1}", delta_color="off")

    tab1, tab2, tab3 = st.tabs(["📊 1. 그림으로 보는 내 건강", "🎯 2. 나의 3단계 맞춤 미션", "🤖 3. AI 진단 근거"])
    with tab1:
        figs = draw_user_charts(scores, peer_avg, df["점수_총점"], top_pct, u)
        for col, fig in zip(st.columns(3), figs):
            with col: render_fig(fig)
        st.markdown("#### 🚦 4대 영역별 신호등 게이지 (각 25점 만점)")
        icons = {"수면": "🌙", "운동": "🏃", "식습관": "🥗", "컨디션": "⚡"}
        for col, area in zip(st.columns(4), areas):
            v = scores[area]
            col.markdown(f"**{icons[area]} {area}: `{v}/25점`** ({'🟢 양호' if v >= 19 else ('🟡 보통' if v >= 14 else '🔴 개선 필요')})")
            col.progress(min(1.0, v / 25.0))
            col.caption(f"친구 평균: {peer_avg[area]:.1f}점")

    with tab2:
        actions = {
            "수면": f"현재 수면 **{u['수면시간']}시간**, 아침 피로도 **{u['아침피로도']:.0f}점**. 오늘 밤 취침을 30분 앞당기고 취침 전 스마트폰을 멀리 두세요.",
            "운동": f"주당 운동 **{u['주당운동일수']:.1f}일**, 개운함 **{u['운동개운함']:.0f}점**. 점심시간 15분 걷기와 주 3회 이상 개운한 운동을 시작하세요.",
            "식습관": f"아침 식사 **주 {u['아침식사빈도']:.1f}회**. 등교 전 바나나·우유·삶은 달걀 같은 5분 간단식부터 챙겨 보세요.",
            "컨디션": f"수업 중 졸음 **{u['수업중졸음']:.0f}단계**, 스트레스 **{u['스트레스']:.0f}점**. 쉬는 시간 스트레칭과 하교 후 15분 산책으로 긴장을 낮추세요."
        }
        m1, m2, m3 = st.columns(3)
        m1.error(f"**🔴 1순위 집중 개선: `{weak1}` ({scores[weak1]}점)**\n\n{actions[weak1]}")
        m2.warning(f"**🟡 2순위 보완 목표: `{weak2}` ({scores[weak2]}점)**\n\n{actions[weak2]}")
        m3.success(f"**🟢 나의 강점 유지: `{strong}` ({scores[strong]}점)**\n\n4대 영역 중 `{strong}` 점수가 가장 높습니다. 지금의 좋은 습관을 주말에도 유지하세요.")

    with tab3:
        a1, a2 = st.columns([1.2, 1])
        with a1:
            imp = pd.Series(dt_model.feature_importances_, index=ML_FEATURES)
            imp = imp[imp > 0].sort_values() * 100
            fi, ai = plt.subplots(figsize=(5.5, 3.2))
            bars = ai.barh(imp.index, imp.values, color="#6366f1")
            for b in bars: ai.text(b.get_width() + 1, b.get_y() + b.get_height()/2, f"{b.get_width():.1f}%", va="center", fontsize=9)
            ai.set_xlim(0, max(imp.values) * 1.22 if len(imp) else 100); ai.set_title("디시전 트리 변수 중요도 (%)"); ai.grid(axis="x", ls="--", alpha=0.4); plt.tight_layout()
            render_fig(fi)
        with a2:
            st.markdown(f"#### 🌳 나의 데이터 AI 판단 요약\n"
                        f"- **수면 시간:** `{u['수면시간']}시간` ({'6시간 이하 위험 요인' if u['수면시간'] <= 6.0 else '6시간 초과 양호'})\n"
                        f"- **스트레스:** `{u['스트레스']:.0f}점` ({'4점 이상 위험 요인' if u['스트레스'] >= 4.0 else '3점 이하 양호'})\n"
                        f"- **주당 운동:** `주 {u['주당운동일수']:.1f}일` ({'주 1~2일 이하 부족' if u['주당운동일수'] <= 1.5 else '주 3일 이상 양호'})\n"
                        f"- **최종 판정:** **`{pred_risk}`** *(고위험 확률 `{risk_prob:.1f}%`, 테스트 정확도 `{test_acc:.1f}%`)*")

st.sidebar.write(f"기본 학습 데이터: **중3 {len(df)}명**")
if os.path.exists(LOG_FILE):
    ldf = pd.read_csv(LOG_FILE)
    st.sidebar.success(f"누적된 7문항 응답: **{len(ldf)}명**")
    st.sidebar.download_button("📥 7문항 누적 데이터 다운로드 (CSV)", data=ldf.to_csv(index=False).encode("utf-8-sig"), file_name="biofit_7q_responses.csv", mime="text/csv")
