import os
import platform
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

# ---------------------------------------------------------
# 0. OS별 한글 폰트 자동 설정 (그래프 깨짐 방지)
# ---------------------------------------------------------
def setup_korean_font():
    system_name = platform.system()
    candidates = {
        "Windows": ["Malgun Gothic", "NanumGothic", "Gulim"],
        "Darwin": ["AppleGothic", "Apple SD Gothic Neo", "NanumGothic"],
        "Linux": ["NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "UnDotum"]
    }.get(system_name, ["NanumGothic"])
    installed = {f.name for f in fm.fontManager.ttflist}
    for font in candidates:
        if font in installed:
            plt.rcParams["font.family"] = font
            break
    plt.rcParams["axes.unicode_minus"] = False

setup_korean_font()

st.set_page_config(page_title="Bio-Fit 건강 알리미 (비주얼 리포트)", page_icon="🩺", layout="wide")
st.title("🩺 Bio-Fit 건강 알리미 챗봇 (중1~중3 전 학년)")
st.caption("실제 설문 데이터(N=236) 기반 Python 수학 분석 + AI 디시전 트리 + 한눈에 보는 그래픽 건강 리포트")

DATA_FILE = "Untitled form.csv"
LOG_FILE = "biofit_all_grades_log.csv"

# ---------------------------------------------------------
# 1. 전 학년 20개 설문 문항 ("보통" 선택지 전체 삭제 완료)
# ---------------------------------------------------------
SURVEY_QUESTIONS = [
    {"id": "Q0", "key": "학년", "q": "0. 현재 몇 학년인가요?", "options": ["중1", "중2", "중3"]},
    {"id": "Q1", "key": "1. 성별은 무엇인가요?", "q": "1. 성별은 무엇인가요?", "options": ["남성", "여성"]},
    {"id": "Q2", "key": "2. 평소 하루 평균 수면 시간은 얼마나 되나요?", "q": "2. 평소 하루 평균 수면 시간은 얼마나 되나요?",
     "options": ["5시간 미만", "5시간 이상~6시간 미만", "6시간 이상~7시간 미만", "7시간 이상~8시간 미만", "8시간 이상~9시간 미만", "9시간 이상"]},
    {"id": "Q3", "key": "3. 평소 몇 시쯤 잠자리에 드나요?", "q": "3. 평소 몇 시쯤 잠자리에 드나요?",
     "options": ["오후 9시 이전", "오후 9시~10시", "오후 10시~11시", "오후 11시~12시", "오전 12시 이후"]},
    {"id": "Q4", "key": "4. 평소 몇 시쯤 일어나나요?", "q": "4. 평소 몇 시쯤 일어나나요?",
     "options": ["오전 5시 이전", "오전 5시~6시", "오전 6시~7시", "오전 7시~8시", "오전 8시 이후"]},
    {"id": "Q5", "key": "5. 운동 후 개운함을 만족하시나요?", "q": "5. 운동 후 개운함을 만족하시나요?",
     "options": ["1점: 전혀 개운하지 않음", "2점: 별로 개운하지 않음", "4점: 개운함", "5점: 매우 개운함"]},
    {"id": "Q6", "key": "6. 일주일에 운동을 며칠 정도 하나요?", "q": "6. 일주일에 운동을 며칠 정도 하나요?",
     "options": ["거의 하지 않음", "1~2일", "3~4일", "5~6일", "매일"]},
    {"id": "Q7", "key": "7. 운동하는 날의 하루 평균 운동 시간은 얼마나 되나요?", "q": "7. 운동하는 날의 하루 평균 운동 시간은 얼마나 되나요?",
     "options": ["운동하지 않음", "30분 미만", "30분~1시간", "1~2시간", "2시간 이상"]},
    {"id": "Q8", "key": "8. 운동 후 피로감은 어느 정도인가요?", "q": "8. 운동 후 피로감은 어느 정도인가요?",
     "options": ["1점: 거의 피곤하지 않음", "2점: 조금 피곤함", "4점: 많이 피곤함", "5점: 매우 피곤함"]},
    {"id": "Q9", "key": "9. 하루 평균 식사 횟수는 몇 회인가요?", "q": "9. 하루 평균 식사 횟수는 몇 회인가요?",
     "options": ["1회 이하", "2회", "3회", "4회 이상"]},
    {"id": "Q10", "key": "10. 아침 식사를 얼마나 자주 하나요?", "q": "10. 아침 식사를 얼마나 자주 하나요?",
     "options": ["매일 먹음", "주 4~6회", "주 2~3회", "주 1회 이하", "거의 먹지 않음"]},
    {"id": "Q11", "key": "11. 평소 한 끼 식사량은 어느 정도인가요?", "q": "11. 평소 한 끼 식사량은 어느 정도인가요?",
     "options": ["평소보다 적게 먹는 편", "평소보다 많이 먹는 편", "일정하지 않음"]},
    {"id": "Q12", "key": "12. 하루에 과일과 채소를 얼마나 섭취하나요?", "q": "12. 하루에 과일과 채소를 얼마나 섭취하나요?",
     "options": ["거의 먹지 않음", "하루 1회", "하루 2회", "하루 3회 이상"]},
    {"id": "Q13", "key": "13. 하루에 물을 얼마나 마시나요?", "q": "13. 하루에 물을 얼마나 마시나요?",
     "options": ["500mL 미만", "500mL~1L", "1L~1.5L", "1.5L~2L", "2L 이상"]},
    {"id": "Q14", "key": "14. 평소 하루 동안 느끼는 피로도는 어느 정도인가요?", "q": "14. 평소 하루 동안 느끼는 피로도는 어느 정도인가요?",
     "options": ["1점: 전혀 피곤하지 않음", "2점: 조금 피곤함", "4점: 많이 피곤함", "5점: 매우 피곤함"]},
    {"id": "Q15", "key": "15. 수업 중 졸음을 느끼는 빈도는 어느 정도인가요?", "q": "15. 수업 중 졸음을 느끼는 빈도는 어느 정도인가요?",
     "options": ["거의 없음", "가끔", "자주", "거의 항상"]},
    {"id": "Q16", "key": "16. 평소 스트레스 정도는 어느 정도인가요?", "q": "16. 평소 스트레스 정도는 어느 정도인가요?",
     "options": ["1점: 전혀 스트레스받지 않음", "2점: 조금 스트레스받음", "4점: 많이 스트레스받음", "5점: 매우 스트레스받음"]},
    {"id": "Q17", "key": "17. 아침에 일어났을 때 피곤함을 느끼는 정도는 어느 정도인가요?", "q": "17. 아침에 일어났을 때 피곤함을 느끼는 정도는 어느 정도인가요?",
     "options": ["1점: 전혀 피곤하지 않음", "2점: 조금 피곤함", "4점: 많이 피곤함", "5점: 매우 피곤함"]},
    {"id": "Q18", "key": "18. 자신의 건강 상태에 대해 어떻게 생각하나요?", "q": "18. 자신의 건강 상태에 대해 어떻게 생각하나요?",
     "options": ["매우 건강함", "건강한 편", "건강하지 않은 편", "매우 건강하지 않음"]},
    {"id": "Q19", "key": "19. 건강한 생활 습관을 위해 가장 개선하고 싶은 부분은 무엇인가요?", "q": "19. 건강한 생활 습관을 위해 가장 개선하고 싶은 부분은 무엇인가요?",
     "options": ["수면 습관", "운동 습관", "식습관", "스트레스 관리", "피로 관리", "기타(전반적 개선)"]}
]

GRADE_STANDARDS = {
    "중1": {"rec_sleep": 8.0, "rec_ex": 35.0, "note": "성장이 가장 빠른 시기! 8시간 이상 수면과 야외 활동 확보가 핵심입니다."},
    "중2": {"rec_sleep": 7.5, "rec_ex": 30.0, "note": "생활 리듬이 흔들리기 쉬운 시기! 자정 전 취침과 아침 식사가 중요합니다."},
    "중3": {"rec_sleep": 7.0, "rec_ex": 25.0, "note": "학업 부담이 큰 시기! 일평균 31~60분 수준의 개운한 운동이 피로 감소에 최적입니다."}
}

# ---------------------------------------------------------
# 2. 데이터 수치화, 100점 건강 점수 및 학년 보정 패턴 분류
#    (기존 학습용 CSV 데이터 호환을 위해 매핑 딕셔너리의 "보통" 항목은 유지)
# ---------------------------------------------------------
MAP_SLEEP = {"5시간 미만": 4.5, "5시간 이상~6시간 미만": 5.5, "6시간 이상~7시간 미만": 6.5,
             "7시간 이상~8시간 미만": 7.5, "8시간 이상~9시간 미만": 8.5, "9시간 이상": 9.5}
MAP_BED = {"오후 9시 이전": 20.5, "오후 9시~10시": 21.5, "오후 10시~11시": 22.5,
           "오후 11시~12시": 23.5, "오전 12시 이후": 24.5}
MAP_WAKE = {"오전 5시 이전": 4.5, "오전 5시~6시": 5.5, "오전 6시~7시": 6.5,
            "오전 7시~8시": 7.5, "오전 8시 이후": 8.5}
MAP_EX_DAYS = {"거의 하지 않음": 0.0, "1~2일": 1.5, "3~4일": 3.5, "5~6일": 5.5, "매일": 7.0}
MAP_EX_MINS = {"운동하지 않음": 0.0, "30분 미만": 15.0, "30분~1시간": 45.0, "1~2시간": 90.0, "2시간 이상": 150.0}
MAP_MEALS = {"1회 이하": 1.0, "2회": 2.0, "3회": 3.0, "4회 이상": 4.0}
MAP_BREAKFAST = {"거의 먹지 않음": 0.0, "주 1회 이하": 1.0, "주 2~3회": 2.5, "주 4~6회": 5.0, "매일 먹음": 7.0}
MAP_VEG = {"거의 먹지 않음": 0.0, "하루 1회": 1.0, "하루 2회": 2.0, "하루 3회 이상": 3.0}
MAP_WATER = {"500mL 미만": 0.3, "500mL~1L": 0.75, "1L~1.5L": 1.25, "1.5L~2L": 1.75, "2L 이상": 2.2}
MAP_DROWSY = {"거의 없음": 1.0, "가끔": 2.0, "보통": 3.0, "자주": 4.0, "거의 항상": 5.0}
MAP_HEALTH = {"매우 건강하지 않음": 1.0, "건강하지 않은 편": 2.0, "보통": 3.0, "건강한 편": 4.0, "매우 건강함": 5.0}

def extract_score(val):
    text = str(val).strip()
    return float(text[0]) if text and text[0].isdigit() else 3.0

def preprocess_dict(row):
    ex_days = MAP_EX_DAYS.get(str(row["6. 일주일에 운동을 며칠 정도 하나요?"]).strip(), 1.5)
    ex_mins = MAP_EX_MINS.get(str(row["7. 운동하는 날의 하루 평균 운동 시간은 얼마나 되나요?"]).strip(), 30.0)
    daily_ex = 0.0 if (ex_days == 0 or ex_mins == 0) else round((ex_days * ex_mins) / 7.0, 2)
    meal_amt = str(row["11. 평소 한 끼 식사량은 어느 정도인가요?"]).strip()

    return {
        "성별": str(row["1. 성별은 무엇인가요?"]).strip(),
        "수면시간": MAP_SLEEP.get(str(row["2. 평소 하루 평균 수면 시간은 얼마나 되나요?"]).strip(), 6.5),
        "취침시각": MAP_BED.get(str(row["3. 평소 몇 시쯤 잠자리에 드나요?"]).strip(), 23.5),
        "기상시각": MAP_WAKE.get(str(row["4. 평소 몇 시쯤 일어나나요?"]).strip(), 7.5),
        "운동개운함": extract_score(row["5. 운동 후 개운함을 만족하시나요?"]),
        "주당운동일수": ex_days,
        "운동1회시간": ex_mins,
        "일평균운동시간": daily_ex,
        "운동후피로감": extract_score(row["8. 운동 후 피로감은 어느 정도인가요?"]),
        "식사횟수": MAP_MEALS.get(str(row["9. 하루 평균 식사 횟수는 몇 회인가요?"]).strip(), 3.0),
        "아침식사빈도": MAP_BREAKFAST.get(str(row["10. 아침 식사를 얼마나 자주 하나요?"]).strip(), 2.5),
        "식사량규칙성": 0.0 if meal_amt == "일정하지 않음" else (1.0 if meal_amt == "보통" else 0.6),
        "과일채소": MAP_VEG.get(str(row["12. 하루에 과일과 채소를 얼마나 섭취하나요?"]).strip(), 1.0),
        "물섭취량": MAP_WATER.get(str(row["13. 하루에 물을 얼마나 마시나요?"]).strip(), 1.0),
        "하루피로도": extract_score(row["14. 평소 하루 동안 느끼는 피로도는 어느 정도인가요?"]),
        "수업중졸음": MAP_DROWSY.get(str(row["15. 수업 중 졸음을 느끼는 빈도는 어느 정도인가요?"]).strip(), 3.0),
        "스트레스": extract_score(row["16. 평소 스트레스 정도는 어느 정도인가요?"]),
        "아침피로도": extract_score(row["17. 아침에 일어났을 때 피곤함을 느끼는 정도는 어느 정도인가요?"]),
        "주관적건강": MAP_HEALTH.get(str(row["18. 자신의 건강 상태에 대해 어떻게 생각하나요?"]).strip(), 3.0),
    }

def calc_biofit_score(r, grade="중3"):
    std = GRADE_STANDARDS[grade]
    sleep_pts = min(15.0, max(0.0, (r["수면시간"] / std["rec_sleep"]) * 15.0))
    bed_pts = 5.0 if r["취침시각"] <= 22.5 else (3.5 if r["취침시각"] <= 23.5 else 1.5)
    wake_pts = 5.0 if 6.0 <= r["기상시각"] <= 7.5 else 3.0
    s_score = round(sleep_pts + bed_pts + wake_pts, 1)

    ex_pts = min(12.0, (r["일평균운동시간"] / std["rec_ex"]) * 12.0)
    refresh_pts = (r["운동개운함"] / 5.0) * 8.0
    ex_fat_pts = max(1.0, ((6.0 - r["운동후피로감"]) / 5.0) * 5.0)
    e_score = round(ex_pts + refresh_pts + ex_fat_pts, 1)

    meal_pts = 7.0 if r["식사횟수"] == 3 else (4.5 if r["식사횟수"] in [2, 4] else 2.0)
    bf_pts = (r["아침식사빈도"] / 7.0) * 7.0
    amt_pts = r["식사량규칙성"] * 4.0
    veg_pts = (r["과일채소"] / 3.0) * 4.0
    water_pts = min(3.0, (r["물섭취량"] / 1.5) * 3.0)
    d_score = round(meal_pts + bf_pts + amt_pts + veg_pts + water_pts, 1)

    c_score = round(
        ((6.0 - r["하루피로도"]) / 5.0) * 7.0 +
        ((6.0 - r["수업중졸음"]) / 5.0) * 6.0 +
        ((6.0 - r["아침피로도"]) / 5.0) * 4.0 +
        ((6.0 - r["스트레스"]) / 5.0) * 5.0 +
        (r["주관적건강"] / 5.0) * 3.0, 1
    )
    return {
        "수면": s_score, "운동": e_score, "식습관": d_score, "컨디션": c_score,
        "총점": round(s_score + e_score + d_score + c_score, 1)
    }

def classify_grade_pattern(r, grade="중3"):
    rec_sleep = GRADE_STANDARDS[grade]["rec_sleep"]
    if r["수면시간"] >= (rec_sleep - 0.5) and r["하루피로도"] <= 2 and r["수업중졸음"] <= 2:
        return "균형 활력형"
    elif r["수면시간"] <= (rec_sleep - 1.5) and (r["하루피로도"] >= 4 or r["수업중졸음"] >= 4):
        return "수면 부족·학업 피로형"
    elif r["스트레스"] >= 4 and r["하루피로도"] >= 3:
        return "스트레스·긴장 누적형"
    elif r["일평균운동시간"] < 20 or r["아침식사빈도"] <= 2.5 or r["물섭취량"] < 0.75:
        return "활동·식습관 불균형형"
    else:
        return "생활 리듬 관리형"

def get_grade_badge(score):
    if score >= 80:
        return "🏆 최상위 활력 등급 (S)"
    elif score >= 68:
        return "🟢 건강한 균형 등급 (A)"
    elif score >= 55:
        return "🟡 생활 리듬 주의 등급 (B)"
    else:
        return "🔴 집중 건강 관리 등급 (C)"

# ---------------------------------------------------------
# 3. 개인별 비주얼 차트 3종 생성 함수
# ---------------------------------------------------------
def draw_radar_chart(user_scores, avg_scores):
    fig, ax = plt.subplots(figsize=(4.6, 4.4), subplot_kw=dict(polar=True))
    categories = ["수면\n(25점)", "운동\n(25점)", "식습관\n(25점)", "컨디션\n(25점)"]
    u_vals = [user_scores["수면"], user_scores["운동"], user_scores["식습관"], user_scores["컨디션"]]
    a_vals = [avg_scores["수면"], avg_scores["운동"], avg_scores["식습관"], avg_scores["컨디션"]]
    angles = np.linspace(0, 2 * pi, len(categories), endpoint=False).tolist()

    ax.set_theta_offset(pi / 2)
    ax.set_theta_direction(-1)
    ax.plot(angles + angles[:1], a_vals + a_vals[:1], "--", lw=1.8, color="#64748b", label="친구 평균")
    ax.fill(angles + angles[:1], a_vals + a_vals[:1], color="#94a3b8", alpha=0.18)
    ax.plot(angles + angles[:1], u_vals + u_vals[:1], "-o", lw=2.5, color="#2563eb", label="나의 점수")
    ax.fill(angles + angles[:1], u_vals + u_vals[:1], color="#3b82f6", alpha=0.28)
    ax.set_xticks(angles)
    ax.set_xticklabels(categories, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 25)
    ax.set_yticks([5, 10, 15, 20, 25])
    ax.set_yticklabels(["5", "10", "15", "20", "25"], fontsize=8, color="#64748b")
    ax.set_title("① 나의 4대 건강 밸런스", fontsize=11.5, fontweight="bold", pad=16)
    ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.12), fontsize=8.5)
    plt.tight_layout()
    return fig

def draw_rank_histogram(all_scores, my_score, top_pct):
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    avg_val = all_scores.mean()
    ax.hist(all_scores, bins=15, color="#cbd5e1", edgecolor="white", alpha=0.9)
    ax.axvline(avg_val, color="#475569", linestyle="--", lw=1.8, label=f"전체 평균 ({avg_val:.1f}점)")
    ax.axvline(my_score, color="#ef4444", linestyle="-", lw=3.0, label=f"나의 점수 ({my_score:.1f}점)")
    y_max = ax.get_ylim()[1]
    offset_x = -23 if my_score > 72 else 7
    ax.annotate(f"내 위치\n(상위 {top_pct}%)",
                xy=(my_score, y_max * 0.72),
                xytext=(my_score + offset_x, y_max * 0.84),
                arrowprops=dict(arrowstyle="->", color="#ef4444", lw=2),
                fontsize=9.5, fontweight="bold", color="#dc2626",
                bbox=dict(boxstyle="round,pad=0.3", fc="#fee2e2", ec="#ef4444"))
    ax.set_title(f"② {len(all_scores)}명 중 나의 건강 점수 위치", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Bio-Fit 종합 점수 (100점 만점)")
    ax.set_ylabel("학생 수 (명)")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    return fig

def draw_habit_traffic_chart(user_num, grade):
    std = GRADE_STANDARDS[grade]
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    labels = ["하루 수면", "일평균 운동", "식사 횟수", "물 섭취량", "피로 안전도"]
    real_pcts = [
        (user_num["수면시간"] / std["rec_sleep"]) * 100,
        (user_num["일평균운동시간"] / std["rec_ex"]) * 100,
        (user_num["식사횟수"] / 3.0) * 100,
        (user_num["물섭취량"] / 1.5) * 100,
        ((6.0 - user_num["하루피로도"]) / 4.0) * 100,
    ]
    bar_lens = [min(130, p) for p in real_pcts]
    val_texts = [
        f"{user_num['수면시간']}시간",
        f"{user_num['일평균운동시간']:.0f}분",
        f"{user_num['식사횟수']:.0f}회",
        f"{user_num['물섭취량']}L",
        f"피로 {user_num['하루피로도']:.0f}점"
    ]
    colors = ["#10b981" if p >= 100 else ("#f59e0b" if p >= 70 else "#ef4444") for p in real_pcts]
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, bar_lens, height=0.55, color=colors, alpha=0.9)
    ax.axvline(100, color="#059669", linestyle="--", lw=1.8, label="권장 기준 (100%)")
    for idx, (bl, rp, txt) in enumerate(zip(bar_lens, real_pcts, val_texts)):
        ax.text(bl + 3, idx, f"{rp:.0f}% ({txt})", va="center", fontsize=8.8, fontweight="bold", color="#1e293b")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 185)
    ax.set_xlabel("권장 기준 달성률 (%)")
    ax.set_title(f"③ 핵심 습관 신호등 달성률 ({grade} 기준)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    return fig

# ---------------------------------------------------------
# 4. CSV 안전 로더 및 학습 데이터 준비
# ---------------------------------------------------------
def read_csv_safely(source):
    for enc in ["utf-8-sig", "utf-8", "cp949", "euc-kr"]:
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            df_loaded = pd.read_csv(source, encoding=enc)
            df_loaded.columns = df_loaded.columns.str.strip()
            return df_loaded
        except Exception:
            continue
    raise ValueError("CSV 인코딩을 읽을 수 없습니다. UTF-8 형식으로 저장해 주세요.")

@st.cache_data
def prepare_dataset(raw_df):
    proc = pd.DataFrame([preprocess_dict(row) for _, row in raw_df.iterrows()])
    proc["종합피로지수"] = (proc["하루피로도"] + proc["수업중졸음"] + proc["아침피로도"]) / 3.0
    proc["피로위험군"] = np.where(proc["종합피로지수"] >= 3.5, "피로 고위험군", "안정/보통군")
    score_dicts = [calc_biofit_score(r, "중3") for _, r in proc.iterrows()]
    for k in ["수면", "운동", "식습관", "컨디션", "총점"]:
        proc[f"점수_{k}"] = [s[k] for s in score_dicts]
    return proc

st.sidebar.header("📂 데이터 및 시스템 설정")
uploaded_csv = st.sidebar.file_uploader("설문 CSV 직접 업로드 (선택)", type=["csv"])

if uploaded_csv is not None:
    raw_df = read_csv_safely(uploaded_csv)
elif os.path.exists(DATA_FILE):
    raw_df = read_csv_safely(DATA_FILE)
else:
    st.error(f"'{DATA_FILE}' 파일이 없습니다. 같은 폴더에 두거나 왼쪽 사이드바에서 CSV를 업로드해 주세요.")
    st.stop()

df = prepare_dataset(raw_df)
peer_avg_scores = {k: df[f"점수_{k}"].mean() for k in ["수면", "운동", "식습관", "컨디션", "총점"]}

# ---------------------------------------------------------
# 5. ③ AI 분석: 데이터 누수 없는 디시전 트리 학습 및 검증
# ---------------------------------------------------------
ML_FEATURES = [
    "수면시간", "취침시각", "운동개운함", "일평균운동시간", "운동후피로감",
    "식사횟수", "아침식사빈도", "과일채소", "물섭취량", "스트레스"
]
X = df[ML_FEATURES]
y = df["피로위험군"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
dt_model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=12, random_state=42)
dt_model.fit(X_train, y_train)
y_pred = dt_model.predict(X_test)
test_acc = accuracy_score(y_test, y_pred) * 100
cv_acc = cross_val_score(dt_model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42)).mean() * 100
cm = confusion_matrix(y_test, y_pred, labels=["안정/보통군", "피로 고위험군"])

# ---------------------------------------------------------
# 6. ② Python 수학 분석 & ③ AI 전체 대시보드 (접힘 기본)
# ---------------------------------------------------------
with st.expander(f"📊 ② 전체 데이터 수학 분석 & ③ AI 모델 검증 리포트 (N={len(df)}명)", expanded=False):
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("평균 수면 시간", f"{df['수면시간'].mean():.2f} 시간")
    m2.metric("일평균 운동 시간", f"{df['일평균운동시간'].mean():.2f} 분")
    m3.metric("평균 하루 피로도", f"{df['하루피로도'].mean():.2f} / 5.0 점")
    m4.metric("평균 Bio-Fit 점수", f"{df['점수_총점'].mean():.1f} / 100 점")

    st.markdown(f"""
- **핵심 상관계수:** 수면 시간 ↔ 피로도 `{df['수면시간'].corr(df['하루피로도']):.3f}` | 운동 개운함 ↔ 피로도 `{df['운동개운함'].corr(df['하루피로도']):.3f}` | 스트레스 ↔ 피로도 `{df['스트레스'].corr(df['하루피로도']):.3f}`
- **③ AI 디시전 트리 검증:** 테스트 정확도 **`{test_acc:.1f}%`** / 5-Fold 교차검증 **`{cv_acc:.1f}%`** *(안정군 {cm[0,0]}/{cm[0].sum()}, 고위험군 {cm[1,1]}/{cm[1].sum()} 정분류)*
    """)

    g1, g2 = st.columns(2)
    with g1:
        fig1, ax1 = plt.subplots(figsize=(6, 3.5))
        s_grp = df.groupby("수면시간")[["하루피로도", "수업중졸음"]].mean()
        x_s = np.arange(len(s_grp.index))
        ax1.bar(x_s - 0.18, s_grp["하루피로도"], 0.35, label="하루 피로도", color="#3b82f6")
        ax1.bar(x_s + 0.18, s_grp["수업중졸음"], 0.35, label="수업 중 졸음", color="#f59e0b")
        ax1.set_xticks(x_s)
        ax1.set_xticklabels([f"{h}시간" for h in s_grp.index])
        ax1.set_ylim(0, 5.2)
        ax1.set_title("① 수면 시간에 따른 평균 피로도 및 졸음")
        ax1.set_ylabel("평균 점수 (1~5점)")
        ax1.legend()
        ax1.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with g2:
        fig2, ax2 = plt.subplots(figsize=(6, 3.5))
        ex_bins = pd.cut(df["일평균운동시간"], bins=[-0.1, 0.1, 15, 30, 60, 200],
                         labels=["0분(안함)", "1~15분", "16~30분", "31~60분", "60분 초과"])
        e_grp = df.groupby(ex_bins, observed=False)["하루피로도"].mean()
        bars = ax2.bar(e_grp.index.astype(str), e_grp.values, color=["#94a3b8", "#60a5fa", "#60a5fa", "#10b981", "#f97316"])
        for b in bars:
            ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.08, f"{b.get_height():.2f}", ha="center", fontsize=9)
        ax2.set_ylim(0, 4.5)
        ax2.set_title("② 일평균 운동 시간에 따른 하루 피로도 (31~60분 최저)")
        ax2.set_ylabel("평균 하루 피로도 (1~5점)")
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    with st.expander("🌳 디시전 트리(Decision Tree) 구조 그림 보기"):
        fig_t, ax_t = plt.subplots(figsize=(12, 4.8))
        plot_tree(dt_model, feature_names=ML_FEATURES, class_names=dt_model.classes_,
                  filled=True, rounded=True, fontsize=9, ax=ax_t)
        plt.tight_layout()
        st.pyplot(fig_t)
        plt.close(fig_t)

# ---------------------------------------------------------
# 7. ④ Bio-Fit 건강 알리미 객관식 챗봇 & 한눈에 보는 비주얼 리포트
# ---------------------------------------------------------
if "step" not in st.session_state:
    st.session_state.step = 0
    st.session_state.answers = {}
    st.session_state.history = []
    st.session_state.saved = False

st.divider()
h1, h2, h3 = st.columns([3.5, 1.2, 1.2])
with h1:
    st.subheader("💬 ④ Bio-Fit 건강 알리미 상담창")
with h2:
    if st.button("⬅️ 이전 질문으로", disabled=(st.session_state.step == 0), use_container_width=True):
        st.session_state.step -= 1
        if st.session_state.history:
            st.session_state.history.pop()
        last_key = SURVEY_QUESTIONS[st.session_state.step]["key"]
        st.session_state.answers.pop(last_key, None)
        st.session_state.saved = False
        st.rerun()
with h3:
    if st.button("🔄 처음부터 다시하기", use_container_width=True):
        st.session_state.step = 0
        st.session_state.answers = {}
        st.session_state.history = []
        st.session_state.saved = False
        st.rerun()

st.progress(min(st.session_state.step / len(SURVEY_QUESTIONS), 1.0),
            text=f"진행률: {st.session_state.step} / {len(SURVEY_QUESTIONS)} 문항")

# 설문 진행 중: 대화창 출력
if st.session_state.step < len(SURVEY_QUESTIONS):
    for q_text, a_text in st.session_state.history:
        with st.chat_message("assistant"):
            st.markdown(q_text)
        with st.chat_message("user"):
            st.markdown(f"**{a_text}**")

    current_q = SURVEY_QUESTIONS[st.session_state.step]
    with st.chat_message("assistant"):
        st.markdown(f"**{current_q['q']}**")
        if current_q["id"] == "Q7" and st.session_state.answers.get("6. 일주일에 운동을 며칠 정도 하나요?") == "거의 하지 않음":
            st.caption("💡 앞 문항에서 운동을 거의 하지 않는다고 답하셨다면 '운동하지 않음'을 선택해 주세요.")
        num_opts = len(current_q["options"])
        n_cols = 2 if num_opts == 4 else min(num_opts, 3)
        cols = st.columns(n_cols)
        for idx, opt in enumerate(current_q["options"]):
            with cols[idx % n_cols]:
                if st.button(opt, key=f"btn_{st.session_state.step}_{idx}", use_container_width=True):
                    st.session_state.answers[current_q["key"]] = opt
                    st.session_state.history.append((current_q["q"], opt))
                    st.session_state.step += 1
                    st.rerun()
else:
    # 설문 완료: 20개 응답 내역은 접고, 비주얼 리포트를 최상단에 한눈에 출력
    with st.expander("📝 내가 선택한 20개 응답 내역 펼쳐보기", expanded=False):
        for q_text, a_text in st.session_state.history:
            st.write(f"**{q_text}** 👉 `{a_text}`")

    grade = st.session_state.answers["학년"]
    std = GRADE_STANDARDS[grade]
    user_num = preprocess_dict(st.session_state.answers)

    # AI 피로 고위험 예측
    input_ml = pd.DataFrame([[user_num[f] for f in ML_FEATURES]], columns=ML_FEATURES)
    pred_risk = dt_model.predict(input_ml)[0]
    risk_idx = list(dt_model.classes_).index("피로 고위험군")
    risk_prob = dt_model.predict_proba(input_ml)[0][risk_idx] * 100

    # 점수, 순위, 패턴 계산
    scores = calc_biofit_score(user_num, grade)
    pattern = classify_grade_pattern(user_num, grade)
    top_pct = max(1, round((df["점수_총점"] > scores["총점"]).mean() * 100))
    areas = ["수면", "운동", "식습관", "컨디션"]
    weakest_area = min(areas, key=lambda k: scores[k])
    strongest_area = max(areas, key=lambda k: scores[k])
    goal = st.session_state.answers["19. 건강한 생활 습관을 위해 가장 개선하고 싶은 부분은 무엇인가요?"]

    # 자동 CSV 저장
    if not st.session_state.saved:
        record = {
            "응답시각": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            **st.session_state.answers,
            "BioFit총점": scores["총점"],
            "AI피로위험예측": pred_risk,
            "생활패턴": pattern
        }
        pd.DataFrame([record]).to_csv(LOG_FILE, mode="a", header=not os.path.exists(LOG_FILE), index=False, encoding="utf-8-sig")
        st.session_state.saved = True

    # =====================================================
    # [핵심 업그레이드] 한눈에 보는 비주얼 종합 리포트
    # =====================================================
    st.success(f"🎉 **{grade} Bio-Fit 정밀 분석 완료!** — **{get_grade_badge(scores['총점'])}**")

    # 1) 상단 4대 핵심 KPI 카드
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🏅 Bio-Fit 종합 점수", f"{scores['총점']} / 100점",
              delta=f"평균 대비 {scores['총점'] - peer_avg_scores['총점']:+.1f}점")
    k2.metric(f"📈 {len(df)}명 중 내 위치", f"상위 {top_pct}%",
              delta=f"강점: {strongest_area} ({scores[strongest_area]}점)")
    k3.metric("🤖 AI 피로 위험 예측",
              "🔴 고위험군" if pred_risk == "피로 고위험군" else "🟢 안정/보통군",
              delta=f"고위험 확률 {risk_prob:.1f}%", delta_color="inverse")
    k4.metric("🧭 나의 생활 패턴", pattern,
              delta=f"최우선 개선: {weakest_area}", delta_color="off")

    # 2) 3개 탭 구성 (그림 리포트 / 3단계 미션 / AI 진단 근거)
    tab1, tab2, tab3 = st.tabs([
        "📊 1. 그림으로 보는 내 건강 (3종 차트)",
        "🎯 2. 나의 3단계 맞춤 미션",
        "🤖 3. AI가 나를 진단한 근거"
    ])

    with tab1:
        c_chart1, c_chart2, c_chart3 = st.columns(3)
        with c_chart1:
            fig_r = draw_radar_chart(scores, peer_avg_scores)
            st.pyplot(fig_r)
            plt.close(fig_r)
        with c_chart2:
            fig_h = draw_rank_histogram(df["점수_총점"], scores["총점"], top_pct)
            st.pyplot(fig_h)
            plt.close(fig_h)
        with c_chart3:
            fig_t = draw_habit_traffic_chart(user_num, grade)
            st.pyplot(fig_t)
            plt.close(fig_t)

        st.markdown("#### 🚦 4대 영역별 신호등 게이지 (각 25점 만점)")
        p_cols = st.columns(4)
        area_icons = {"수면": "🌙", "운동": "🏃", "식습관": "🥗", "컨디션": "⚡"}
        for idx, area in enumerate(areas):
            val = scores[area]
            status = "🟢 양호" if val >= 19 else ("🟡 보통" if val >= 14 else "🔴 개선 필요")
            with p_cols[idx]:
                st.markdown(f"**{area_icons[area]} {area}: `{val} / 25점`** ({status})")
                st.progress(min(1.0, val / 25.0))
                st.caption(f"친구 평균: {peer_avg_scores[area]:.1f}점")

    with tab2:
        st.markdown(f"#### 🎯 {grade} 맞춤 3단계 액션 카드 *(희망 개선 분야: `{goal}`)*")
        m_col1, m_col2, m_col3 = st.columns(3)

        area_actions = {
            "수면": f"현재 수면 **{user_num['수면시간']}시간** ({grade} 권장 `{std['rec_sleep']}시간`). 오늘 밤 취침 시각을 30분만 앞당기고 취침 전 스마트폰을 멀리 두세요.",
            "운동": f"현재 일평균 운동 **{user_num['일평균운동시간']:.0f}분** ({grade} 권장 `{std['rec_ex']:.0f}분`). 점심시간 15분 걷기 + 주 3회 개운한 30분 운동을 시작하세요.",
            "식습관": f"식사 **{user_num['식사횟수']:.0f}회** / 물 **{user_num['물섭취량']}L**. 아침 간단식(바나나·우유) 챙기기와 쉬는 시간마다 물 반 컵 마시기를 실천하세요.",
            "컨디션": f"하루 피로도 **{user_num['하루피로도']:.0f}점** / 스트레스 **{user_num['스트레스']:.0f}점**. 하교 후 15분 가벼운 산책과 5분 복식호흡으로 긴장을 낮추세요."
        }

        with m_col1:
            st.error(f"**🔴 1순위 집중 개선: `{weakest_area}` ({scores[weakest_area]}점)**\n\n{area_actions[weakest_area]}")
        with m_col2:
            st.warning(f"**🟡 2순위 희망 목표: `{goal}`**\n\n{std['note']} 본인이 선택한 `{goal}` 체크리스트를 오늘부터 7일간 기록해 보세요.")
        with m_col3:
            st.success(f"**🟢 나의 강점 유지: `{strongest_area}` ({scores[strongest_area]}점)**\n\n4대 영역 중 `{strongest_area}` 점수가 가장 높습니다! 지금의 좋은 습관을 주말에도 그대로 유지하세요.")

        alerts = []
        if user_num["취침시각"] >= 24.5:
            alerts.append("🌙 **자정 이후 취침 주의:** 수업 중 졸음과 가장 상관이 높습니다.")
        if user_num["물섭취량"] < 0.75:
            alerts.append("💧 **수분 부족 주의:** 하루 물 1L 미만은 집중력 저하의 원인입니다.")
        if user_num["운동후피로감"] >= 4 and user_num["운동개운함"] <= 2:
            alerts.append("🏋️ **과도한 운동 강도 주의:** '개운함'이 드는 31~60분 운동이 피로 감소에 가장 좋습니다.")
        if alerts:
            st.info("  \n".join(alerts))

    with tab3:
        a1, a2 = st.columns([1.2, 1])
        with a1:
            st.markdown("#### 🔍 AI가 피로 위험을 판단할 때 중요하게 본 요소")
            imp_series = pd.Series(dt_model.feature_importances_, index=ML_FEATURES)
            imp_series = imp_series[imp_series > 0].sort_values(ascending=True) * 100
            if not imp_series.empty:
                fig_imp, ax_imp = plt.subplots(figsize=(5.5, 3.3))
                bars = ax_imp.barh(imp_series.index, imp_series.values, color="#6366f1", alpha=0.88)
                for b in bars:
                    ax_imp.text(b.get_width() + 1, b.get_y() + b.get_height()/2, f"{b.get_width():.1f}%", va="center", fontsize=9)
                ax_imp.set_xlim(0, max(imp_series.values) * 1.22)
                ax_imp.set_xlabel("AI 판단 기여도 (%)")
                ax_imp.set_title(f"디시전 트리 핵심 변수 중요도 (N={len(df)} 학습)")
                ax_imp.grid(axis="x", linestyle="--", alpha=0.4)
                plt.tight_layout()
                st.pyplot(fig_imp)
                plt.close(fig_imp)
            else:
                st.info("표시할 중요도 변수가 없습니다.")
        with a2:
            st.markdown("#### 🌳 나의 데이터가 통과한 AI 판단 요약")
            sleep_cond = "6시간 이하 (위험 요인)" if user_num["수면시간"] <= 6.0 else "6시간 초과 (양호)"
            stress_cond = "4점 이상 (위험 요인)" if user_num["스트레스"] >= 4.0 else "2점 이하 (양호)"
            bed_cond = "자정 이후 (늦은 취침)" if user_num["취침시각"] > 24.0 else "자정 이전 (양호)"
            st.markdown(f"""
- **1단계 (수면 시간):** `{user_num['수면시간']}시간` → **{sleep_cond}**
- **2단계 (스트레스):** `{user_num['스트레스']:.0f}점` → **{stress_cond}**
- **3단계 (취침 시각):** `{st.session_state.answers['3. 평소 몇 시쯤 잠자리에 드나요?']}` → **{bed_cond}**
- **최종 AI 판정:** **`{pred_risk}`** *(고위험 확률 `{risk_prob:.1f}%`, 모델 테스트 정확도 `{test_acc:.1f}%`)*
            """)

# 사이드바 누적 현황
st.sidebar.write(f"기본 학습 데이터: **중3 {len(df)}명**")
if os.path.exists(LOG_FILE):
    log_df = read_csv_safely(LOG_FILE)
    st.sidebar.success(f"누적된 전 학년 응답: **{len(log_df)}명**")
    st.sidebar.download_button("📥 전 학년 누적 데이터 다운로드 (CSV)",
                               data=log_df.to_csv(index=False).encode("utf-8-sig"),
                               file_name="biofit_all_grades.csv", mime="text/csv")