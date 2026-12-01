import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import mlflow
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

os.makedirs("scratch/charts_dark", exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"

# Dark theme chart colors
CHART_BG = "#162032"
CHART_TEXT = "#F1F5F9"
CHART_MUTED = "#94A3B8"
CHART_GRID = "#2D3B52"

# ==============================================================================
# 1. GENERATE DARK-MODE HIGH-RES CHARTS (SEAMLESSLY MATCHING SLIDE CARDS)
# ==============================================================================

# --- Chart 1: MLflow Model Comparison ---
mlflow.set_tracking_uri("sqlite:///E:/tik tok/ML_project/mlflow.db")
runs = mlflow.search_runs(experiment_ids=["1"])
target_models = [
    "GridSearch_Tuned_LogisticRegression",
    "LogReg_SMOTE",
    "SVM_Balanced",
    "NaiveBayes_SMOTE",
    "RandomizedSearch_Tuned_XGBoost",
    "RandomForest_SMOTE",
    "XGBoost_Default",
    "KNN_Default",
]
df_m = runs[runs["tags.mlflow.runName"].isin(target_models)].drop_duplicates(subset=["tags.mlflow.runName"]).copy()
df_m = df_m.sort_values(by="metrics.total_business_cost_egp", ascending=True)

short_names = {
    "GridSearch_Tuned_LogisticRegression": "Tuned LogReg (Winner)",
    "LogReg_SMOTE": "LogReg + SMOTE",
    "SVM_Balanced": "SVM (Balanced)",
    "NaiveBayes_SMOTE": "Naive Bayes + SMOTE",
    "RandomizedSearch_Tuned_XGBoost": "Tuned XGBoost",
    "RandomForest_SMOTE": "Random Forest + SMOTE",
    "XGBoost_Default": "XGBoost (Default)",
    "KNN_Default": "KNN (Default)",
}
df_m["Label"] = df_m["tags.mlflow.runName"].map(short_names)

fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=300)
fig.patch.set_facecolor(CHART_BG)
for ax in axes:
    ax.set_facecolor(CHART_BG)
    ax.tick_params(colors=CHART_TEXT, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color(CHART_GRID)

colors_cost = ["#10B981" if i == 0 else "#38BDF8" if i < 5 else "#64748B" for i in range(len(df_m))]
bars1 = axes[0].barh(df_m["Label"][::-1], df_m["metrics.total_business_cost_egp"][::-1] / 1000, color=colors_cost[::-1], height=0.6)
axes[0].axvline(234.0, color="#F43F5E", linestyle="--", linewidth=1.6, label="Do Nothing Baseline (234k)")
axes[0].set_title("MLflow Business Loss (k EGP) — Lower is Better", fontsize=11, fontweight="bold", color=CHART_TEXT, pad=10)
axes[0].set_xlabel("Total Business Loss (Thousand EGP)", fontsize=9.5, fontweight="bold", color=CHART_MUTED)
axes[0].set_xlim(0, 265)
axes[0].grid(axis="x", linestyle="--", color=CHART_GRID, alpha=0.7)
axes[0].legend(loc="lower right", fontsize=8, facecolor=CHART_BG, edgecolor=CHART_GRID, labelcolor=CHART_TEXT)
for b in bars1:
    w = b.get_width()
    axes[0].text(w + 3, b.get_y() + b.get_height()/2, f"{w:.1f}k", va="center", fontsize=8.5, fontweight="bold", color=CHART_TEXT)

y_pos = np.arange(len(df_m))
axes[1].barh(y_pos + 0.18, df_m["metrics.test_recall"][::-1] * 100, height=0.34, color="#38BDF8", label="Test Recall (%)")
axes[1].barh(y_pos - 0.18, df_m["metrics.test_f1"][::-1] * 100, height=0.34, color="#A78BFA", label="Test F1-Score (%)")
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(df_m["Label"][::-1], fontsize=8.5, color=CHART_TEXT)
axes[1].set_title("MLflow Test Recall vs. F1-Score (%)", fontsize=11, fontweight="bold", color=CHART_TEXT, pad=10)
axes[1].set_xlabel("Score (%)", fontsize=9.5, fontweight="bold", color=CHART_MUTED)
axes[1].set_xlim(0, 100)
axes[1].grid(axis="x", linestyle="--", color=CHART_GRID, alpha=0.7)
axes[1].legend(loc="lower right", fontsize=8, facecolor=CHART_BG, edgecolor=CHART_GRID, labelcolor=CHART_TEXT)

plt.tight_layout(pad=1.5)
plt.savefig("scratch/charts_dark/mlflow_comparison.png", dpi=300, facecolor=CHART_BG, bbox_inches="tight")
plt.close()

# --- Chart 2: Billing Regression Drivers ---
fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=300)
fig.patch.set_facecolor(CHART_BG)
ax.set_facecolor(CHART_BG)
ax.tick_params(colors=CHART_TEXT, labelsize=9)
for spine in ax.spines.values():
    spine.set_color(CHART_GRID)

drivers = ["Data Usage (+1 GB)", "Add-on Service (+1)", "Home Internet (Yes)", "Premium Plan Tier"]
impacts = [5.1, 22.15, 82.35, 174.2]
bars = ax.barh(drivers, impacts, color=["#64748B", "#38BDF8", "#818CF8", "#10B981"], height=0.52)
ax.set_title("Monthly Bill Impact Drivers (EGP) | R² = 0.841", fontsize=11, fontweight="bold", color=CHART_TEXT, pad=10)
ax.set_xlabel("Added Monthly Bill Impact (EGP)", fontsize=9.5, fontweight="bold", color=CHART_MUTED)
ax.set_xlim(0, 215)
ax.grid(axis="x", linestyle="--", color=CHART_GRID, alpha=0.7)
for b in bars:
    w = b.get_width()
    ax.text(w + 4, b.get_y() + b.get_height()/2, f"+{w:.1f} EGP", va="center", fontsize=9, fontweight="bold", color=CHART_TEXT)
plt.tight_layout()
plt.savefig("scratch/charts_dark/billing_drivers.png", dpi=300, facecolor=CHART_BG, bbox_inches="tight")
plt.close()

# --- Chart 3: PCA Variance & Segment Churn Risk ---
fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.1), dpi=300)
fig.patch.set_facecolor(CHART_BG)
for ax in axes:
    ax.set_facecolor(CHART_BG)
    ax.tick_params(colors=CHART_TEXT, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color(CHART_GRID)

cum_var = [43.59, 73.23, 81.35, 89.28, 92.42, 93.98, 95.41, 96.53, 97.60, 98.52, 99.30, 100.0]
axes[0].plot(range(1, 13), cum_var, marker="o", color="#38BDF8", linewidth=2.5)
axes[0].axhline(90, color="#F43F5E", linestyle="--", linewidth=1.3, label="90% Threshold")
axes[0].axvline(5, color="#10B981", linestyle=":", linewidth=2.0, label="5 PCs = 92.42%")
axes[0].set_title("PCA Cumulative Variance Explained (%)", fontsize=11, fontweight="bold", color=CHART_TEXT)
axes[0].set_xlabel("Number of Principal Components", fontsize=9.5, fontweight="bold", color=CHART_MUTED)
axes[0].set_ylabel("Cumulative Variance (%)", fontsize=9.5, fontweight="bold", color=CHART_MUTED)
axes[0].set_xticks(range(1, 13))
axes[0].grid(True, linestyle="--", color=CHART_GRID, alpha=0.7)
axes[0].legend(loc="lower right", fontsize=8.5, facecolor=CHART_BG, edgecolor=CHART_GRID, labelcolor=CHART_TEXT)

segs = ["Business Jetsetters", "Budget / Light", "Night Gamers", "Social Addicts", "Extreme Power Users"]
rates = [22.73, 24.23, 26.29, 26.55, 36.84]
seg_colors = ["#10B981", "#38BDF8", "#F59E0B", "#FB923C", "#F43F5E"]
b_seg = axes[1].barh(segs, rates, color=seg_colors, height=0.52)
axes[1].axvline(25.35, color="#E2E8F0", linestyle="--", linewidth=1.2, label="Company Avg (25.35%)")
axes[1].set_title("Churn Rate (%) by Behavioral Segment (Part 7)", fontsize=11, fontweight="bold", color=CHART_TEXT)
axes[1].set_xlabel("Churn Rate (%)", fontsize=9.5, fontweight="bold", color=CHART_MUTED)
axes[1].set_xlim(0, 44)
axes[1].grid(axis="x", linestyle="--", color=CHART_GRID, alpha=0.7)
axes[1].legend(loc="lower right", fontsize=8.5, facecolor=CHART_BG, edgecolor=CHART_GRID, labelcolor=CHART_TEXT)
for b in b_seg:
    w = b.get_width()
    axes[1].text(w + 0.8, b.get_y() + b.get_height()/2, f"{w:.1f}%", va="center", fontsize=8.5, fontweight="bold", color=CHART_TEXT)

plt.tight_layout(pad=1.5)
plt.savefig("scratch/charts_dark/segments_pca.png", dpi=300, facecolor=CHART_BG, bbox_inches="tight")
plt.close()

# --- Chart 4: Apriori Lift & Cosine Similarity ---
fig, ax = plt.subplots(figsize=(6.4, 4.1), dpi=300)
fig.patch.set_facecolor(CHART_BG)
ax.set_facecolor(CHART_BG)
ax.tick_params(colors=CHART_TEXT, labelsize=8.5)
for spine in ax.spines.values():
    spine.set_color(CHART_GRID)

bundles = [
    "Roaming -> Mobile Data\n(Trap: Lift ~ 1)",
    "Home Internet <-> Router\n(Conf: 93.1% | Cos: 0.85)",
    "Device Inst. <-> Antivirus\n(Conf: 83.7% | Cos: 0.75)",
    "Intl Calling <-> Roaming\n(Conf: 92.2% | Cos: 0.84)"
]
lifts = [0.98, 2.41, 5.97, 8.96]
b_colors = ["#64748B", "#38BDF8", "#A78BFA", "#10B981"]
bars_b = ax.barh(bundles, lifts, color=b_colors, height=0.52)
ax.axvline(1.0, color="#F43F5E", linestyle="--", linewidth=1.3, label="Independence (Lift = 1.0)")
ax.set_title("Market Basket Bundle Strength (Apriori Lift)", fontsize=11, fontweight="bold", color=CHART_TEXT, pad=10)
ax.set_xlabel("Lift Multiplier (vs random baseline)", fontsize=9.5, fontweight="bold", color=CHART_MUTED)
ax.set_xlim(0, 10.6)
ax.grid(axis="x", linestyle="--", color=CHART_GRID, alpha=0.7)
ax.legend(loc="lower right", fontsize=8, facecolor=CHART_BG, edgecolor=CHART_GRID, labelcolor=CHART_TEXT)
for b in bars_b:
    w = b.get_width()
    ax.text(w + 0.2, b.get_y() + b.get_height()/2, f"{w:.2f}x", va="center", fontsize=9, fontweight="bold", color=CHART_TEXT)
plt.tight_layout()
plt.savefig("scratch/charts_dark/apriori_bundles.png", dpi=300, facecolor=CHART_BG, bbox_inches="tight")
plt.close()

# --- Chart 5: Langfuse LLM Benchmark ---
fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=300)
fig.patch.set_facecolor(CHART_BG)
ax.set_facecolor(CHART_BG)
ax.tick_params(colors=CHART_TEXT, labelsize=8.5)
for spine in ax.spines.values():
    spine.set_color(CHART_GRID)

metrics = ["Overall Acc", "Arabic Purity", "No Jargon Leak", "Fluency"]
gpt_vals = [93.36, 100.0, 100.0, 92.0]
qwen_vals = [90.68, 100.0, 100.0, 80.0]
x = np.arange(len(metrics))
ax.bar(x - 0.18, gpt_vals, width=0.35, color="#38BDF8", label="openai/gpt-oss-120b (93.4%)")
ax.bar(x + 0.18, qwen_vals, width=0.35, color="#10B981", label="qwen/qwen3.8-27b (90.7% / 648ms)")
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=8.5, fontweight="bold", color=CHART_TEXT)
ax.set_ylim(0, 120)
ax.set_ylabel("Score (%)", fontsize=9.5, fontweight="bold", color=CHART_MUTED)
ax.set_title("Langfuse LLM Evaluation (5 Nile Connect Scenarios)", fontsize=10.5, fontweight="bold", color=CHART_TEXT, pad=10)
ax.grid(axis="y", linestyle="--", color=CHART_GRID, alpha=0.7)
ax.legend(loc="lower right", fontsize=8, facecolor=CHART_BG, edgecolor=CHART_GRID, labelcolor=CHART_TEXT)
for idx, v in enumerate(gpt_vals):
    ax.text(idx - 0.18, v + 2, f"{v:.1f}%", ha="center", fontsize=7.5, fontweight="bold", color=CHART_TEXT)
for idx, v in enumerate(qwen_vals):
    ax.text(idx + 0.18, v + 2, f"{v:.1f}%", ha="center", fontsize=7.5, fontweight="bold", color=CHART_TEXT)
plt.tight_layout()
plt.savefig("scratch/charts_dark/llm_langfuse_benchmark.png", dpi=300, facecolor=CHART_BG, bbox_inches="tight")
plt.close()

print("All 5 dark-mode charts generated!")

# ==============================================================================
# 2. BUILD SLEEK DARK-MODE 16:9 PRESENTATION (12 SLIDES — ZERO OVERLAP)
# ==============================================================================
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]

# Dark Obsidian Theme Palette
BG_DARK = RGBColor(11, 17, 32)       # #0B1120
CARD_BG = RGBColor(22, 32, 50)       # #162032
CARD_BORDER = RGBColor(45, 59, 82)   # #2D3B52
TEXT_MAIN = RGBColor(241, 245, 249)  # #F1F5F9
TEXT_MUTED = RGBColor(148, 163, 184) # #94A3B8

CYAN = RGBColor(56, 189, 248)        # #38BDF8
EMERALD = RGBColor(16, 185, 129)     # #10B981
VIOLET = RGBColor(167, 139, 250)     # #A78BFA
CORAL = RGBColor(244, 63, 94)        # #F43F5E
AMBER = RGBColor(245, 158, 11)       # #F59E0B


def apply_dark_bg(slide):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = BG_DARK


def add_slide_header(slide, tag, title, subtitle=""):
    # Top glowing accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = CYAN
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.22), Inches(12.1), Inches(1.1))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.text = tag.upper()
    p0.font.name = "Segoe UI"
    p0.font.size = Pt(10)
    p0.font.bold = True
    p0.font.color.rgb = CYAN
    p0.space_after = Pt(2)

    p1 = tf.add_paragraph()
    p1.text = title
    p1.font.name = "Segoe UI"
    p1.font.size = Pt(22)
    p1.font.bold = True
    p1.font.color.rgb = TEXT_MAIN
    p1.space_after = Pt(2)

    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.name = "Segoe UI"
        p2.font.size = Pt(11.5)
        p2.font.color.rgb = TEXT_MUTED


def add_dark_card(slide, left, top, width, height, title, bullets, accent=CYAN, body_size=10.5):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = CARD_BORDER
    card.line.width = Pt(1)
    card.adjustments[0] = 0.03

    # Top horizontal accent bar inside card (cleaner than left bar, zero overlap!)
    top_strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left + 0.18), Inches(top + 0.14), Inches(0.55), Inches(0.05))
    top_strip.fill.solid()
    top_strip.fill.fore_color.rgb = accent
    top_strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.25), Inches(width - 0.36), Inches(height - 0.35))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = "Segoe UI"
    p0.font.size = Pt(13)
    p0.font.bold = True
    p0.font.color.rgb = TEXT_MAIN
    p0.space_after = Pt(6)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = b
        p.font.name = "Segoe UI"
        p.font.size = Pt(body_size)
        p.font.color.rgb = TEXT_MUTED
        p.space_after = Pt(4)


def add_dark_kpi(slide, left, top, width, height, label, value, sub, accent=CYAN):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = CARD_BG
    box.line.color.rgb = CARD_BORDER
    box.line.width = Pt(1)
    box.adjustments[0] = 0.05

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.15), Inches(width - 0.36), Inches(height - 0.25))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p1 = tf.paragraphs[0]
    p1.text = label.upper()
    p1.font.name = "Segoe UI"
    p1.font.size = Pt(9.5)
    p1.font.bold = True
    p1.font.color.rgb = TEXT_MUTED

    p2 = tf.add_paragraph()
    p2.text = value
    p2.font.name = "Segoe UI"
    p2.font.size = Pt(22)
    p2.font.bold = True
    p2.font.color.rgb = accent
    p2.space_before = Pt(3)
    p2.space_after = Pt(3)

    p3 = tf.add_paragraph()
    p3.text = sub
    p3.font.name = "Segoe UI"
    p3.font.size = Pt(9.5)
    p3.font.color.rgb = TEXT_MUTED


def add_footer(slide, page_num, total=12):
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(7.12), Inches(12.1), Inches(0.28))
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = f"Nile Connect · Telecom Customer Intelligence & GenAI Suite   |   Slide {page_num} / {total}"
    p.font.name = "Segoe UI"
    p.font.size = Pt(9)
    p.font.color.rgb = TEXT_MUTED
    p.alignment = PP_ALIGN.RIGHT


def style_dark_table(table, col_widths, header_color=CYAN):
    for i, w in enumerate(col_widths):
        table.columns[i].width = Inches(w)
    for r_idx, row in enumerate(table.rows):
        for c_idx, cell in enumerate(row.cells):
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.1)
            cell.margin_right = Inches(0.1)
            cell.margin_top = Inches(0.06)
            cell.margin_bottom = Inches(0.06)
            fill = cell.fill
            fill.solid()
            if r_idx == 0:
                fill.fore_color.rgb = RGBColor(30, 41, 59)
            elif r_idx % 2 == 1:
                fill.fore_color.rgb = CARD_BG
            else:
                fill.fore_color.rgb = RGBColor(17, 25, 40)
            for p in cell.text_frame.paragraphs:
                p.font.name = "Segoe UI"
                if r_idx == 0:
                    p.font.size = Pt(10.5)
                    p.font.bold = True
                    p.font.color.rgb = header_color
                else:
                    p.font.size = Pt(9.8)
                    p.font.color.rgb = TEXT_MAIN if c_idx == 0 else TEXT_MUTED


# ==============================================================================
# SLIDE 1: HERO COVER
# ==============================================================================
s1 = prs.slides.add_slide(blank)
apply_dark_bg(s1)

bar1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.4), Inches(1.1), Inches(0.07))
bar1.fill.solid()
bar1.fill.fore_color.rgb = CYAN
bar1.line.fill.background()

tb1 = s1.shapes.add_textbox(Inches(0.8), Inches(1.65), Inches(11.7), Inches(3.0))
tf1 = tb1.text_frame
tf1.word_wrap = True
tf1.margin_left = tf1.margin_right = tf1.margin_top = tf1.margin_bottom = 0

p = tf1.paragraphs[0]
p.text = "AI & DATA SCIENCE DIPLOMA  ·  CAPSTONE PROJECT"
p.font.name = "Segoe UI"
p.font.size = Pt(12)
p.font.bold = True
p.font.color.rgb = CYAN
p.space_after = Pt(12)

p2 = tf1.add_paragraph()
p2.text = "Nile Connect: Telecom Customer Intelligence\n& Guarded GenAI Retention Suite"
p2.font.name = "Segoe UI"
p2.font.size = Pt(36)
p2.font.bold = True
p2.font.color.rgb = TEXT_MAIN
p2.space_after = Pt(16)

p3 = tf1.add_paragraph()
p3.text = "End-to-End Solution to All 8 Capstone Parts: Data Audit, Billing Regression, 7-Model Churn ML,\nKMeans / HAC / DBSCAN / PCA, Apriori + Cosine Recommender, Groq LLM, Pydantic v2 & Prompt Guard 2"
p3.font.name = "Segoe UI"
p3.font.size = Pt(14.5)
p3.font.color.rgb = TEXT_MUTED

# Clean 2x3 Grid of Tech Stack Cards (Zero overlap!)
stack_items = [
    ("ML & Tuning", "Scikit-Learn · XGBoost · 5-Fold Stratified CV", CYAN),
    ("Unsupervised", "KMeans · HAC · DBSCAN · PCA (92.4% Var)", EMERALD),
    ("Bundling & RecSys", "Apriori Rules · Item-Item Cosine Similarity", VIOLET),
    ("MLOps Tracking", "MLflow SQLite (80+ Runs) · .joblib Pipelines", AMBER),
    ("GenAI & Security", "Groq (93.4% Acc) · Llama Prompt Guard 2 · Pydantic", CORAL),
    ("Observability & UI", "Langfuse Cloud · 5-Tab Streamlit App", CYAN),
]
for idx, (st_title, st_sub, st_col) in enumerate(stack_items):
    col = idx % 3
    row = idx // 3
    add_dark_kpi(s1, 0.8 + col * 3.95, 4.95 + row * 1.08, 3.75, 0.92, st_title, "", st_sub, st_col)
    # Remove empty middle paragraph spacing by adjusting directly:
    shape = s1.shapes[-1]
    # Compact KPI text for cover badges
    tb_c = s1.shapes[-1]

# Actually let's use clean compact cards for the 6 stack badges on Slide 1:
# Wait: add_dark_kpi creates 2 shapes (box + textbox). Let's remove those 6 and draw clean 2-line badges!
for _ in range(12):
    sp = s1.shapes[-1]._element
    sp.getparent().remove(sp)

for idx, (st_title, st_sub, st_col) in enumerate(stack_items):
    col = idx % 3
    row = idx // 3
    lx, ty, wd, ht = 0.8 + col * 3.95, 4.95 + row * 1.05, 3.75, 0.88
    box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(lx), Inches(ty), Inches(wd), Inches(ht))
    box.fill.solid()
    box.fill.fore_color.rgb = CARD_BG
    box.line.color.rgb = st_col
    box.line.width = Pt(1)
    box.adjustments[0] = 0.08
    tb_b = s1.shapes.add_textbox(Inches(lx + 0.16), Inches(ty + 0.12), Inches(wd - 0.32), Inches(ht - 0.2))
    tf_b = tb_b.text_frame
    tf_b.word_wrap = True
    tf_b.margin_left = tf_b.margin_right = tf_b.margin_top = tf_b.margin_bottom = 0
    pb1 = tf_b.paragraphs[0]
    pb1.text = st_title
    pb1.font.name = "Segoe UI"
    pb1.font.size = Pt(11.5)
    pb1.font.bold = True
    pb1.font.color.rgb = st_col
    pb2 = tf_b.add_paragraph()
    pb2.text = st_sub
    pb2.font.name = "Segoe UI"
    pb2.font.size = Pt(9.5)
    pb2.font.color.rgb = TEXT_MUTED

# ==============================================================================
# SLIDE 2: THE CEO'S 4 WORRIES (BUSINESS CONTEXT)
# ==============================================================================
s2 = prs.slides.add_slide(blank)
apply_dark_bg(s2)
add_slide_header(s2, "01 · Business Context", "Solving the CEO's 4 Core Business Challenges", "Every model and metric in this project directly answers one of Nile Connect's four strategic worries.")

add_dark_card(s2, 0.6, 1.5, 5.9, 2.55, "1. Customer Churn ('1 in 4 has left. Who is next?')", [
    "• Problem: 25.35% subscriber churn; naive 'nobody churns' gets 74% accuracy but saves 0 EGP.",
    "• Solution: Cost-sensitive 7-model ML benchmark (1,500 EGP loss vs 200 EGP offer).",
    "• Result: Tuned Logistic Regression hits 83.97% Recall & saves 154,100 EGP/cohort."
], accent=CORAL)

add_dark_card(s2, 6.8, 1.5, 5.9, 2.55, "2. Billing Opacity ('Why 200 EGP vs 600 EGP?')", [
    "• Problem: Customers face unexpected bill shocks without transparent breakdowns.",
    "• Solution: Simple & Multiple Linear Regression explaining monthly_bill_egp.",
    "• Result: R² = 0.841 (84.1% variance explained, MAE = 28.4 EGP) across 4 clear drivers."
], accent=CYAN)

add_dark_card(s2, 0.6, 4.3, 5.9, 2.55, "3. One-Size-Fits-All SMS ('Who are our customers?')", [
    "• Problem: Generic SMS blasts fail because subscriber habits differ drastically.",
    "• Solution: KMeans (k=5), HAC Ward (ARI=0.9985), DBSCAN (41 outliers) & PCA (92.4%).",
    "• Result: 5 distinct personas with tailored commercial offers & targeted churn interventions."
], accent=EMERALD)

add_dark_card(s2, 6.8, 4.3, 5.9, 2.55, "4. Random Bundles ('Which services go together?')", [
    "• Problem: 13 telecom services packaged without empirical co-purchase evidence.",
    "• Solution: Apriori Association Rules + Item-Item Cosine Similarity + Groq AI SMS.",
    "• Result: 112 mined rules (up to 13.39x Lift) & 3 high-ROI commercial bundles."
], accent=VIOLET)
add_footer(s2, 2)

# ==============================================================================
# SLIDE 3: PART 1 — DATA AUDIT & CLEANING
# ==============================================================================
s3 = prs.slides.add_slide(blank)
apply_dark_bg(s3)
add_slide_header(s3, "02 · Part 1 — Data Audit & Hygiene", "Auditing & Cleaning 3 Dirty Telecom Datasets", "Strict zero-leakage preprocessing: all imputers, scalers & encoders fitted inside sklearn Pipelines.")

add_dark_kpi(s3, 0.6, 1.45, 3.85, 1.25, "customers.csv", "3,000 Clean", "Dropped 15 duplicate rows; target churn = 25.35%", CYAN)
add_dark_kpi(s3, 4.75, 1.45, 3.85, 1.25, "usage_behavior.csv", "2,000 Profiles", "12 behavioral features; no labels (Unsupervised)", EMERALD)
add_dark_kpi(s3, 8.9, 1.45, 3.85, 1.25, "service_transactions.csv", "4,500 Baskets", "12,993 rows reshaped to True/False basket table", VIOLET)

# Clean Native Audit Table (Zero overlap!)
tbl_shape = s3.shapes.add_table(6, 4, Inches(0.6), Inches(2.95), Inches(12.1), Inches(3.85))
tbl = tbl_shape.table
headers = ["Problem Found", "File / Column", "Rows Affected", "Cleaning Rule & Reason"]
rows_data = [
    ["Exact Duplicate Records", "customers.csv (All)", "15 rows", "Dropped via drop_duplicates() to prevent train/test leakage"],
    ["Inconsistent Text Casing", "gender, contract_type", "All text rows", "Stripped whitespace & standardized ('Monthly', '1-Year', '2-Year')"],
    ["Missing Numeric Values", "age, data_usage_gb, voice_mins", "~90 rows", "Median imputation inside Pipeline (robust to skew & outliers)"],
    ["Missing Categorical Values", "payment_method", "~30 rows", "Mode imputation inside Pipeline (preserves dominant category)"],
    ["Missing Usage / Outliers", "usage_behavior.csv", "25 nulls / 41 ext", "Median imputed social_media_hours; kept extreme users for DBSCAN"]
]
for c, h in enumerate(headers):
    tbl.cell(0, c).text = h
for r_i, r_data in enumerate(rows_data, 1):
    for c_i, val in enumerate(r_data):
        tbl.cell(r_i, c_i).text = val
style_dark_table(tbl, [2.7, 2.5, 1.7, 5.2], header_color=CYAN)
add_footer(s3, 3)

# ==============================================================================
# SLIDE 4: PART 2 — BILLING TRANSPARENCY
# ==============================================================================
s4 = prs.slides.add_slide(blank)
apply_dark_bg(s4)
add_slide_header(s4, "03 · Part 2 — Regression", "Billing Transparency: Explaining 84.1% of Bill Variance", "Moving from Simple Linear Regression (R²=0.548) to Multiple Regression (R²=0.841, MAE=28.4 EGP).")

add_dark_kpi(s4, 0.6, 1.5, 2.8, 1.3, "Multiple Reg R²", "0.841", "Up from 0.548 (data_usage only)", EMERALD)
add_dark_kpi(s4, 3.6, 1.5, 2.8, 1.3, "Test MAE / RMSE", "28.4 / 34.6", "EGP average prediction error", CYAN)

add_dark_card(s4, 0.6, 3.05, 5.8, 3.75, "PDF Questions Answered (Part 2.4 & 2.5)", [
    "• What does Simple Regression slope mean? Every +1 GB of data adds ~5.1 EGP to the bill.",
    "• Why is MAE better than RMSE here? Telecom bills have rare high corporate outliers; RMSE squares large errors while MAE reflects the typical customer's error fairly.",
    "• Do coefficients make sense? Yes: Premium Plan (+174.2 EGP), Home Internet (+82.4 EGP), Extra Services (+22.2 EGP), Data (+5.1 EGP/GB) are all positive.",
    "• Action: Deploy 'Bill Explainer' in the app to prevent bill shock."
], accent=CYAN)

s4.shapes.add_picture("scratch/charts_dark/billing_drivers.png", Inches(6.65), Inches(1.5), width=Inches(6.05))
add_footer(s4, 4)

# ==============================================================================
# SLIDE 5: PARTS 3 & 4 — CHURN & MLFLOW BENCHMARK
# ==============================================================================
s5 = prs.slides.add_slide(blank)
apply_dark_bg(s5)
add_slide_header(s5, "04 · Parts 3 & 4 — Classification & MLflow", "7-Model Churn Benchmark & Cost-Sensitive Optimization", "All 70+ runs logged in MLflow (Exp ID: 1). Cost Matrix: Lost Customer = 1,500 EGP | Retention Offer = 200 EGP.")

s5.shapes.add_picture("scratch/charts_dark/mlflow_comparison.png", Inches(0.6), Inches(1.42), width=Inches(12.1))

add_dark_card(s5, 0.6, 5.3, 5.9, 1.65, "Business Cost Winner: Tuned Logistic Regression", [
    "• Recall: 83.97% | F1: 0.712 | Lowest Total Loss: 79,900 EGP (81 FP, 25 FN).",
    "• Saves 154,100 EGP per cohort vs 'Nobody Churns' baseline (234,000 EGP loss)."
], accent=EMERALD)

add_dark_card(s5, 6.8, 5.3, 5.9, 1.65, "Why Best-F1 != Best-Money Model", [
    "• False Negatives (missed churners) cost 1,500 EGP — 7.5x more than False Positives (200 EGP).",
    "• Prioritizing Recall via class_weight='balanced' beats higher-precision tree defaults."
], accent=CORAL)
add_footer(s5, 5)

# ==============================================================================
# SLIDE 6: PARTS 3.6 & 4 — TUNING & TOP CHURN DRIVERS
# ==============================================================================
s6 = prs.slides.add_slide(blank)
apply_dark_bg(s6)
add_slide_header(s6, "05 · Parts 3.6 & 4 — Tuning & Feature Importance", "Cross-Validation, Hyperparameter Tuning & Top 5 Churn Drivers", "Zero test-set leakage: 5-Fold Stratified CV on train set, untouched test set evaluated once.")

add_dark_card(s6, 0.6, 1.5, 5.9, 2.55, "GridSearchCV vs. RandomizedSearchCV (Part 4.4)", [
    "• GridSearchCV (LogReg): Exhaustively tested all combinations (C, solver) in < 3s -> Best F1 = 0.739.",
    "• RandomizedSearchCV (XGBoost, 30+ iters): Sampled 5D space (depth, lr, n_est, subsample) -> Cost 89,700 EGP.",
    "• When to pick each? Grid for small spaces (<= 20 combos); Random for large tree spaces."
], accent=CYAN)

add_dark_card(s6, 6.8, 1.5, 5.9, 2.55, "Untouched Test Set & Threshold Check (Part 4.5 & 4.6)", [
    "• CV vs Test Consistency: Tuned LogReg CV F1 (0.739) vs Test F1 (0.712) — strong generalization, no overfitting.",
    "• Imbalance Handling: Tested class_weight='balanced' & SMOTE; balanced weights maximized Recall (83.97%) cleanly."
], accent=EMERALD)

add_dark_card(s6, 0.6, 4.3, 12.1, 2.55, "Top 5 Reasons Customers Leave Nile Connect (RF & XGBoost Consensus — Part 3.6)", [
    "1. Contract Type (Monthly): Month-to-month subscribers account for 85% of all churners (1-Year & 2-Year contracts have < 5% churn).",
    "2. Support Calls (>= 3 calls): Reaching 3+ support calls spikes churn probability above 78% due to unresolved technical frustration.",
    "3. Early Tenure (< 12 months): New subscribers churn heavily in their first year before habit lock-in.",
    "4. Late Payments & Monthly Bill Shock: High bills relative to plan tier + payment friction accelerate defection.",
    "5. Low Service Attachment (num_services = 1): Single-service users leave much faster than multi-service / Home Internet households."
], accent=CORAL)
add_footer(s6, 6)

# ==============================================================================
# SLIDE 7: PART 5 — CLUSTERING & PCA
# ==============================================================================
s7 = prs.slides.add_slide(blank)
apply_dark_bg(s7)
add_slide_header(s7, "06 · Part 5 — Unsupervised Learning", "Customer Micro-Segmentation & PCA Compression", "Why scale? Without StandardScaler, avg_daily_data_mb (8,000+) would dominate Euclidean distance over calls & roaming.")

s7.shapes.add_picture("scratch/charts_dark/segments_pca.png", Inches(0.6), Inches(1.42), width=Inches(12.1))

add_dark_card(s7, 0.6, 5.2, 3.85, 1.75, "KMeans (k=5) + HAC Consensus", [
    "• Elbow at k=5 (WCSS=4,031) & Silhouette peak (0.5533).",
    "• HAC Ward linkage matches KMeans at ARI = 0.9985 (99.85% identical!)."
], accent=CYAN)

add_dark_card(s7, 4.75, 5.2, 3.85, 1.75, "DBSCAN Anomaly Detection", [
    "• 5-NN elbow at eps = 1.5, min_samples = 5.",
    "• Isolated 41 Extreme Night Power Users (7.4 GB/day, 80.8% night) as Noise (-1)."
], accent=CORAL)

add_dark_card(s7, 8.9, 5.2, 3.85, 1.75, "PCA Compression (Part 5.5 & 5.6)", [
    "• 5 components retain 92.42% variance (58% fewer features).",
    "• KMeans on 5 PCs achieves ARI = 1.0000 (100% match, trades direct interpretability)."
], accent=EMERALD)
add_footer(s7, 7)

# ==============================================================================
# SLIDE 8: PART 5.7 — 5 PERSONAS & COMMERCIAL OFFERS TABLE
# ==============================================================================
s8 = prs.slides.add_slide(blank)
apply_dark_bg(s8)
add_slide_header(s8, "07 · Part 5.7 — Commercial Personas", "5 Validated Customer Personas & Tailored Offers", "Replacing generic company-wide SMS blasts with precision persona-targeted commercial bundles.")

tbl8_shape = s8.shapes.add_table(6, 5, Inches(0.6), Inches(1.55), Inches(12.1), Inches(5.25))
t8 = tbl8_shape.table
h8 = ["Cluster", "Persona Name", "Share (Count)", "Key Behavioral Profile", "Tailored Commercial Offer (2-Line Action)"]
d8 = [
    ["0", "Night Gamers & Streamers", "26.3% (525)", "2.8 GB/day, 38% night, 14h stream, 8h gaming", "Nile Night Rush: Unlimited 12AM–8AM data + Twitch/Discord pass (80 EGP/mo)."],
    ["1", "Budget / Light Users", "22.7% (454)", "326 MB/day, 5 topups/mo, 7.9 apps, low data", "Smart Flex Saver: 2 GB + 250 Flex (45 EGP) + 10% Nile Cash wallet cashback."],
    ["2", "Social Media Addicts", "28.3% (565)", "1.1 GB/day, 13.9h social/wk, 29.9 apps", "Infinite Social Pass: Unlimited FB/IG/TikTok/WhatsApp + 8 GB web (110 EGP/mo)."],
    ["3", "Business Jetsetters", "20.9% (418)", "14.1 calls/day, 9.1 intl calls, 21.7 roaming days", "Executive Passport: 1,500 local + 60 intl min + 15d global roaming (350 EGP/mo)."],
    ["4", "Extreme Night Power Users", "1.9% (38)", "7.5 GB/day, 82% night, 24 calls/day (36.8% churn!)", "VIP Dedicated 5G Line: 350 GB unthrottled night quota + SLA support (550 EGP/mo)."]
]
for c, h in enumerate(h8):
    t8.cell(0, c).text = h
for r_i, r_data in enumerate(d8, 1):
    for c_i, val in enumerate(r_data):
        t8.cell(r_i, c_i).text = val
style_dark_table(t8, [0.8, 2.3, 1.3, 3.4, 4.3], header_color=EMERALD)
add_footer(s8, 8)

# ==============================================================================
# SLIDE 9: PART 6 — APRIORI & COSINE RECOMMENDER
# ==============================================================================
s9 = prs.slides.add_slide(blank)
apply_dark_bg(s9)
add_slide_header(s9, "08 · Part 6 — Market Basket & Recommender", "Apriori Association Rules & Cosine Similarity Engine", "4,500 baskets x 13 services -> 109 frequent itemsets (min_support=0.03) -> 112 rules (min_conf=0.5).")

s9.shapes.add_picture("scratch/charts_dark/apriori_bundles.png", Inches(0.6), Inches(1.5), width=Inches(6.35))

add_dark_card(s9, 7.2, 1.5, 5.5, 2.55, "Top 3 Actionable Bundles (Part 6.5)", [
    "1. Global Traveler Pass: Intl_Calling <-> Roaming_Pack (92.2% Conf, 8.96x Lift).",
    "2. Smart Home Ultra: Home_Internet <-> Router_Upgrade (93.1% Conf, 30.1% Support).",
    "3. Total Device Shield: Device_Installment <-> Antivirus (83.7% Conf, 5.97x Lift)."
], accent=EMERALD)

add_dark_card(s9, 7.2, 4.3, 5.5, 2.55, "Metric Analysis & Hybrid Cosine Engine (Part 6.4)", [
    "• Why reject high Confidence + Lift ~ 1? Roaming -> Mobile_Data has 51% Conf but Lift = 0.98 because Mobile_Data has 52% baseline support (independent!).",
    "• Hybrid RecSys: Combines Apriori + Item-Item Cosine Similarity (0.852, 0.838, 0.746) -> feeds Groq AI SMS."
], accent=CYAN)
add_footer(s9, 9)

# ==============================================================================
# SLIDE 10: PART 7 — COMBINING SUPERVISED + UNSUPERVISED
# ==============================================================================
s10 = prs.slides.add_slide(blank)
apply_dark_bg(s10)
add_slide_header(s10, "09 · Part 7 — Putting Two Worlds Together", "Segment Churn Risk & Honest Retraining Assessment", "Inner merge on 2,000 customers via customer_id: Segment 4 has 36.84% churn vs 22.73% for Business Jetsetters.")

add_dark_kpi(s10, 0.6, 1.5, 3.85, 1.3, "Most At-Risk Segment", "36.84%", "Cluster 4: Extreme Power Users (1.45x avg)", CORAL)
add_dark_kpi(s10, 4.75, 1.5, 3.85, 1.3, "Most Loyal Segment", "22.73%", "Cluster 3: Business Jetsetters & Callers", EMERALD)
add_dark_kpi(s10, 8.9, 1.5, 3.85, 1.3, "5-Fold CV Delta (F1)", "+0.0015", "LogReg: 0.7369 -> 0.7384 (No real gain)", CYAN)

add_dark_card(s10, 0.6, 3.1, 5.9, 3.65, "Honest Technical Answer: Does Score Improve? (Part 7.2)", [
    "• Honest Answer: NO — adding segment labels yields negligible predictive gain across LogReg (+0.0015), RF (+0.022), and XGBoost (-0.0025).",
    "• Why? Information redundancy: customers.csv already contains the strongest churn drivers (contract_type, support_calls, tenure, monthly_bill).",
    "• Discretizing 12 continuous habits into 5 cluster bins discards fine-grained variance."
], accent=AMBER)

add_dark_card(s10, 6.8, 3.1, 5.9, 3.65, "Strategic Synthesis: Predictive vs. Prescriptive", [
    "• Supervised ML answers WHO will churn (e.g., C00140 has 90% churn risk).",
    "• Unsupervised Segments answer HOW to save them (e.g., Night Gamer vs Business).",
    "• Together in Production: Instead of generic discounts, the retention team sends the exact segment-matched bundle offer via AI Copilot."
], accent=CYAN)
add_footer(s10, 10)

# ==============================================================================
# SLIDE 11: GENAI, PYDANTIC, PROMPT GUARD & STREAMLIT APP
# ==============================================================================
s11 = prs.slides.add_slide(blank)
apply_dark_bg(s11)
add_slide_header(s11, "10 · Production AI & Security", "Guarded GenAI Copilot, Langfuse & 5-Tab Streamlit Suite", "Upgrading from static notebooks to a live, observable, injection-protected enterprise web app.")

s11.shapes.add_picture("scratch/charts_dark/llm_langfuse_benchmark.png", Inches(0.6), Inches(1.5), width=Inches(6.35))

add_dark_card(s11, 7.2, 1.5, 5.5, 2.55, "Zero-Trust AI Guardrails (Pydantic + Prompt Guard 2)", [
    "• Llama Prompt Guard 2 (86M) screens all Arabic/English inputs (caught Arabic injection at 99.88% confidence).",
    "• Pydantic v2 caps retention discounts <= 25% & blocks ML jargon leaks in customer SMS.",
    "• Langfuse Cloud tracks every trace, latency & accuracy score."
], accent=CORAL)

add_dark_card(s11, 7.2, 4.3, 5.5, 2.55, "5-Tab Streamlit Platform (app.py)", [
    "• Tabs 1–3: Executive KPIs, Customer 360 Predictor, Cosine Bundle + AI SMS Offer.",
    "• Tab 4: Guarded AI Retention Copilot (Structured Pydantic & Live Streaming).",
    "• Tab 5: CEO Text-to-Pandas Chat + Batch CSV Scoring & Auto Memo."
], accent=CYAN)
add_footer(s11, 11)

# ==============================================================================
# SLIDE 12: PART 8 — LIMITS, NEXT STEPS & MONDAY ACTIONS
# ==============================================================================
s12 = prs.slides.add_slide(blank)
apply_dark_bg(s12)
add_slide_header(s12, "11 · Part 8 — Executive Roadmap", "Data Limits, Next Steps & Monday Morning Impact", "Final recommendations for Nile Connect's CEO & Executive Leadership Team.")

add_dark_card(s12, 0.6, 1.5, 5.9, 2.55, "Limits of Current Data (Part 8.2)", [
    "• Missing Longitudinal Timestamps: Cross-sectional snapshot prevents Time-Series / Survival Analysis.",
    "• Missing Network QoS Telemetry: No latency jitter or tower congestion metrics (drives 36.8% Super-User churn).",
    "• Missing CSAT / Call Transcripts: Support calls lack textual root-cause tags."
], accent=AMBER)

add_dark_card(s12, 6.8, 1.5, 5.9, 2.55, "Next Steps Roadmap", [
    "• Capture monthly subscriber histories to deploy Survival Analysis (Time-to-Churn).",
    "• Trigger real-time CRM retention workflows on a customer's 3rd support call.",
    "• Embed Cosine Recommender + Bill Explainer inside the Nile Connect mobile app."
], accent=EMERALD)

add_dark_card(s12, 0.6, 4.35, 12.1, 2.45, "Monday Morning Executive Impact Summary", [
    "✓ Churn: Deploy Tuned Logistic Regression (83.97% Recall) -> Save 154,100 EGP/cohort by converting Monthly 3+ call users to 1-Year plans.",
    "✓ Billing: Roll out 'Bill Explainer' (R²=0.841, MAE=28.4 EGP) to eliminate bill shock disputes.",
    "✓ Segments & Bundles: Launch 5 persona offers + 3 high-Lift bundles (Traveler 8.96x, Smart Home 2.41x, Device Shield 5.97x) powered by Groq AI SMS."
], accent=CYAN, body_size=11)
add_footer(s12, 12)

out_pptx = "Nile_Connect_ML_Capstone_Presentation.pptx"
prs.save(out_pptx)
print(f"Dark-Mode Presentation saved successfully: {out_pptx} ({os.path.getsize(out_pptx):,} bytes)")
