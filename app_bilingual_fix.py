
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from io import BytesIO

st.set_page_config(
    page_title="Hypoglycaemia Risk Calculator | 消化内镜住院治疗患者低血糖风险计算器",
    layout="wide"
)

lang = st.sidebar.radio("Language / 语言", ["中文", "English"], index=0)

TXT = {
  "中文": {
    "title": "消化内镜住院治疗患者发生低血糖的风险计算器",
    "caption": "基于Logistic回归的网络版护理辅助决策工具（含个体级解释、可下载图表）",
    "inputs": "输入变量",
    "dx": "原发诊断",
    "dbp": "舒张压分组",
    "glucose": "血糖 (mmol/L)",
    "bun": "尿素氮 (mmol/L)",
    "hb": "血红蛋白 (g/L)",
    "lax": "导泻剂使用",
    "nrs": "营养风险 NRS-2002 ≥ 3",
    "settings": "解释设置（基线与配色）",
    "base_glu": "基线：血糖 mmol/L",
    "base_bun": "基线：尿素氮 mmol/L",
    "base_hb": "基线：血红蛋白 g/L",
    "base_dbp": "基线：舒张压分组",
    "base_lax": "基线：导泻剂使用",
    "base_nrs": "基线：NRS-2002 ≥3",
    "pos_color": "正向贡献颜色（提高风险）",
    "neg_color": "负向贡献颜色（降低风险）",
    "compute": "计算风险",
    "pred": "预测概率：{p:.1%}｜风险等级：{tier}",
    "low": "低风险",
    "mid": "中等风险",
    "high": "高风险",
    "advice_low": "常规护理观察；保持正常进食与补液。",
    "advice_mid": "强化导泻及营养评估；术前监测血糖。",
    "advice_high": "优化血糖控制；个体化肠道准备；密切动态监测。",
    "explain_title": "个体级解释（特征贡献，SHAP-like）",
    "explain_cap": "基于线性logit逐项分解；正值↑风险，负值↓风险；相对设定的“基线”计算。",
    "download_png": "下载解释图（PNG）",
    "download_csv": "下载结果（CSV）",
    "global_title": "全局变量重要性（|系数|近似）",
    "hint": "请在左侧输入变量后点击 **计算风险**。"
  },
  "English": {
    "title": "Hypoglycaemia Risk Calculator for Hospitalized Endoscopic Patients",
    "caption": "Web-based nursing decision-support tool based on logistic regression (with patient-level explanations & downloads)",
    "inputs": "Inputs",
    "dx": "Primary diagnosis",
    "dbp": "DBP category",
    "glucose": "Serum glucose (mmol/L)",
    "bun": "Blood urea nitrogen (mmol/L)",
    "hb": "Hemoglobin (g/L)",
    "lax": "Laxative use",
    "nrs": "NRS-2002 ≥ 3",
    "settings": "Explanation settings (baseline & colors)",
    "base_glu": "Baseline: glucose (mmol/L)",
    "base_bun": "Baseline: BUN (mmol/L)",
    "base_hb": "Baseline: hemoglobin (g/L)",
    "base_dbp": "Baseline: DBP category",
    "base_lax": "Baseline: laxative use",
    "base_nrs": "Baseline: NRS-2002 ≥3",
    "pos_color": "Positive contribution color (↑risk)",
    "neg_color": "Negative contribution color (↓risk)",
    "compute": "Compute risk",
    "pred": "Predicted probability: {p:.1%} | Risk tier: {tier}",
    "low": "Low risk",
    "mid": "Moderate risk",
    "high": "High risk",
    "advice_low": "Routine care; normal diet and hydration.",
    "advice_mid": "Reinforce laxative tolerance & nutrition; monitor glucose pre-procedure.",
    "advice_high": "Optimize glucose; individualized bowel prep; close monitoring.",
    "explain_title": "Patient-level explanation (SHAP-like)",
    "explain_cap": "Linear log-odds decomposition; positive = higher risk, negative = lower risk; relative to baseline.",
    "download_png": "Download explanation (PNG)",
    "download_csv": "Download result (CSV)",
    "global_title": "Global importance (|coefficient| proxy)",
    "hint": "Enter inputs on the left and click **Compute risk**."
  }
}

st.title(TXT[lang]["title"])
st.caption(TXT[lang]["caption"])

COEF = {
  "intercept": -6.18,
  "dx_colon": -2.342,
  "dx_gastric": -3.267,
  "dx_esophageal": -1.344,
  "dx_other": -1.534,
  "lax_yes": 2.826,
  "dbp_cat2": 1.928,
  "dbp_cat3": 0.287,
  "dbp_cat4": -0.168,
  "bun": 0.101,
  "glucose": 0.074,
  "hb": 0.151,
  "nrs_yes": 5.46
}

with st.sidebar:
    st.header(TXT[lang]["inputs"])
    diagnosis = st.selectbox(TXT[lang]["dx"], [
        "Gallbladder/pancreatic disease (reference)",
        "Colonic lesion","Gastric neoplasm","Esophageal lesion","Other diseases"])
    dbp_cat = st.selectbox(TXT[lang]["dbp"], ["< 90 mmHg (reference)","90–100 mmHg","101–110 mmHg","> 110 mmHg"])
    glucose = st.number_input(TXT[lang]["glucose"], 2.0, 30.0, 5.6, 0.1)
    bun = st.number_input(TXT[lang]["bun"], 0.0, 40.0, 6.0, 0.1)
    hb = st.number_input(TXT[lang]["hb"], 60, 200, 130, 1)
    lax = st.selectbox(TXT[lang]["lax"], ["No / 否","Yes / 是"])
    nrs = st.selectbox(TXT[lang]["nrs"], ["No / 否","Yes / 是"])

    with st.expander(TXT[lang]["settings"]):
        base_glu = st.number_input(TXT[lang]["base_glu"], 2.0, 30.0, 5.6, 0.1)
        base_bun = st.number_input(TXT[lang]["base_bun"], 0.0, 40.0, 6.0, 0.1)
        base_hb  = st.number_input(TXT[lang]["base_hb"], 60, 200, 130, 1)
        base_dbp = st.selectbox(TXT[lang]["base_dbp"], ["< 90 mmHg (reference)","90–100 mmHg","101–110 mmHg","> 110 mmHg"], index=0)
        base_lax = st.selectbox(TXT[lang]["base_lax"], ["No / 否","Yes / 是"], index=0)
        base_nrs = st.selectbox(TXT[lang]["base_nrs"], ["No / 否","Yes / 是"], index=0)
        pos_color = st.color_picker(TXT[lang]["pos_color"], "#c0392b")
        neg_color = st.color_picker(TXT[lang]["neg_color"], "#2980b9")

    go = st.button(TXT[lang]["compute"])

def logistic(x): return 1/(1+np.exp(-x))

def logit_from_inputs(diagnosis, dbp_cat, glucose, bun, hb, lax, nrs):
    z = COEF["intercept"] + COEF["glucose"]*glucose + COEF["bun"]*bun + COEF["hb"]*hb
    if dbp_cat == "90–100 mmHg": z += COEF["dbp_cat2"]
    elif dbp_cat == "101–110 mmHg": z += COEF["dbp_cat3"]
    elif dbp_cat == "> 110 mmHg": z += COEF["dbp_cat4"]
    if "Yes" in lax: z += COEF["lax_yes"]
    if "Yes" in nrs: z += COEF["nrs_yes"]
    if diagnosis == "Colonic lesion": z += COEF["dx_colon"]
    elif diagnosis == "Gastric neoplasm": z += COEF["dx_gastric"]
    elif diagnosis == "Esophageal lesion": z += COEF["dx_esophageal"]
    elif diagnosis == "Other diseases": z += COEF["dx_other"]
    return z

def contributions(diagnosis, dbp_cat, glucose, bun, hb, lax, nrs, base):
    contrib = {}
    contrib["Serum_glucose (mmol/L)"] = COEF["glucose"] * (glucose - base["glucose"])
    contrib["Blood_urea_nitrogen (mmol/L)"] = COEF["bun"] * (bun - base["bun"])
    contrib["Hemoglobin (g/L)"] = COEF["hb"] * (hb - base["hb"])
    for k,label in [("dbp_cat2","90–100 mmHg"),("dbp_cat3","101–110 mmHg"),("dbp_cat4","> 110 mmHg")]:
        contrib[f"DBP: {label}"] = COEF[k] * (1.0 if dbp_cat==label else 0.0)
    contrib["Laxative use (Yes)"] = COEF["lax_yes"] * (1.0 if "Yes" in lax else 0.0)
    contrib["NRS-2002 ≥3 (Yes)"] = COEF["nrs_yes"] * (1.0 if "Yes" in nrs else 0.0)
    for key,label in [("dx_colon","Colonic lesion"),("dx_gastric","Gastric neoplasm"),("dx_esophageal","Esophageal lesion"),("dx_other","Other diseases")]:
        contrib[f"Diagnosis: {label}"] = COEF[key] * (1.0 if diagnosis==label else 0.0)
    return contrib

col1, col2 = st.columns([1,1])

if go:
    z = logit_from_inputs(diagnosis, dbp_cat, glucose, bun, hb, lax, nrs)
    p = logistic(z)
    if p < 0.35:
        tier, advice = TXT[lang]["low"], TXT[lang]["advice_low"]
        col1.success(TXT[lang]["pred"].format(p=p, tier=tier))
    elif p < 0.65:
        tier, advice = TXT[lang]["mid"], TXT[lang]["advice_mid"]
        col1.warning(TXT[lang]["pred"].format(p=p, tier=tier))
    else:
        tier, advice = TXT[lang]["high"], TXT[lang]["advice_high"]
        col1.error(TXT[lang]["pred"].format(p=p, tier=tier))
    col1.write(advice)

    base = {"glucose": base_glu, "bun": base_bun, "hb": base_hb, "dbp": base_dbp, "lax": base_lax, "nrs": base_nrs}
    contrib = contributions(diagnosis, dbp_cat, glucose, bun, hb, lax, nrs, base)
    df = pd.DataFrame({"Feature": list(contrib.keys()), "Contribution": list(contrib.values())}).set_index("Feature").sort_values("Contribution")

    col2.subheader(TXT[lang]["explain_title"])
    col2.caption(TXT[lang]["explain_cap"])
    fig, ax = plt.subplots(figsize=(7,4))
    colors = [pos_color if v>0 else neg_color for v in df["Contribution"].values]
    ax.barh(df.index, df["Contribution"].values, color=colors)
    ax.axvline(0, linestyle="--", linewidth=1)
    ax.set_xlabel("Contribution to log-odds"); ax.set_ylabel("Feature")
    col2.pyplot(fig)

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    col2.download_button(TXT[lang]["download_png"], data=buf.getvalue(), file_name="explanation.png", mime="image/png")

    out = pd.DataFrame({"diagnosis":[diagnosis], "dbp_category":[dbp_cat], "glucose":[glucose], "bun":[bun], "hb":[hb],
                        "laxative":[lax], "nrs2002":[nrs], "pred_prob":[p], "risk_tier":[tier]})
    col1.download_button(label=TXT[lang]["download_csv"], data=out.to_csv(index=False).encode("utf-8-sig"),
                         file_name="prediction.csv", mime="text/csv")

    st.markdown("---")
    st.subheader(TXT[lang]["global_title"])
    imp = {
        "Serum_glucose (mmol/L)": abs(COEF["glucose"]),
        "Blood_urea_nitrogen (mmol/L)": abs(COEF["bun"]),
        "Hemoglobin (g/L)": abs(COEF["hb"]),
        "DBP: 90–100 mmHg": abs(COEF["dbp_cat2"]),
        "DBP: 101–110 mmHg": abs(COEF["dbp_cat3"]),
        "DBP: > 110 mmHg": abs(COEF["dbp_cat4"]),
        "Laxative use (Yes)": abs(COEF["lax_yes"]),
        "NRS-2002 ≥3 (Yes)": abs(COEF["nrs_yes"]),
        "Diagnosis: Colonic lesion": abs(COEF["dx_colon"]),
        "Diagnosis: Gastric neoplasm": abs(COEF["dx_gastric"]),
        "Diagnosis: Esophageal lesion": abs(COEF["dx_esophageal"]),
        "Diagnosis: Other diseases": abs(COEF["dx_other"]),
    }
    imp_df = pd.DataFrame(sorted(imp.items(), key=lambda x: x[1], reverse=True), columns=["Feature","|Coefficient| (proxy)"])
    fig2, ax2 = plt.subplots(figsize=(7,4))
    ax2.barh(imp_df["Feature"][::-1], imp_df["|Coefficient| (proxy)"][::-1])
    ax2.set_xlabel("|Coefficient| (proxy for importance)"); ax2.set_ylabel("Feature")
    st.pyplot(fig2)
else:
    st.info(TXT[lang]["hint"])
