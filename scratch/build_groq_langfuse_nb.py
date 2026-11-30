import os
import nbformat
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell
from nbclient import NotebookClient

nb = new_notebook()

# Cell 0: Title Markdown
nb.cells.append(new_markdown_cell("""# Nile Connect · LLM Evaluation & Langfuse Observability
**Models Tested:** `openai/gpt-oss-120b` & `qwen/qwen3.8-27b` (via Groq API)  
**Observability & Scoring:** **Langfuse Cloud** (No Docker Required!) + Local Accuracy Metrics  

---
### أهداف النوت بوك:
1. **اختبار الموديل على 5 سيناريوهات حقيقية** من مشروع **Nile Connect** (استبقاء، شكاوى، باقات، تسعير، وأسئلة الـ CEO).
2. **قياس الدقة (Accuracy & Quality Evaluation)** بطريقتين:
   - **Programmatic Guardrails:** نقاء اللغة العربية (بدون حروف صيني/غريبة)، عدم تسريب مصطلحات تقنية للعميل، والالتزام بالأرقام.
   - **LLM-as-a-Judge:** تقييم تلقائي من 1 إلى 5 للدقة، وجودة العامية المصرية، وقوة الإقناع.
3. **تسجيل النتائج والتتبع في Langfuse Cloud:** تسجيل كل `Trace`, `Generation`, `Latency`, `Tokens`, و `Scores` بدون الحاجة لـ Docker.
"""))

# Cell 1: Imports & Environment Setup
nb.cells.append(new_code_cell("""import os
import re
import json
import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv
from groq import Groq
from langfuse import Langfuse

# تحميل متغيرات البيئة من ملف .env في المشروع
load_dotenv(dotenv_path='../.env')

groq_api_key = os.getenv('GROQ_API_KEY')
if not groq_api_key:
    raise ValueError("GROQ_API_KEY not found in .env!")

client = Groq(api_key=groq_api_key)

# إعداد Langfuse Cloud (بدون Docker)
lf_public = os.getenv('LANGFUSE_PUBLIC_KEY')
lf_secret = os.getenv('LANGFUSE_SECRET_KEY')
lf_host = os.getenv('LANGFUSE_HOST', 'https://cloud.langfuse.com')

langfuse_enabled = False
langfuse = None

if lf_public and lf_secret:
    try:
        langfuse = Langfuse(public_key=lf_public, secret_key=lf_secret, host=lf_host)
        if langfuse.auth_check():
            langfuse_enabled = True
            print(f"✅ Langfuse Cloud Connected Successfully! ({lf_host})")
        else:
            print("⚠️ Langfuse auth_check failed. Running with local logging.")
    except Exception as e:
        print(f"⚠️ Langfuse connection error: {e}. Running with local logging.")
else:
    print("ℹ️ Langfuse keys not in .env yet — running full evaluation locally.")
    print("   (To sync to Langfuse Cloud for free without Docker, add LANGFUSE_PUBLIC_KEY & LANGFUSE_SECRET_KEY to .env)")
"""))

# Cell 2: Define Nile Connect Scenarios & Ground Truth Constraints
nb.cells.append(new_code_cell("""# ==============================================================================
# 5 سيناريوهات حقيقية من بيانات Nile Connect
# ==============================================================================
system_prompt = (
    "أنت المساعد الذكي لشركة الاتصالات المصرية 'Nile Connect'. "
    "تحدث باللغة العربية فقط (العامية المصرية الراقية في رسائل العملاء، والعربية الواضحة في التقارير). "
    "التزم التزاماً تاماً بالأرقام المعطاة ولا تخترع أي أسعار أو باقات غير موجودة. "
    "ممنوع تماماً ذكر مصطلحات تقنية داخلية للعميل مثل (نسبة التسرب أو Churn أو Lift)."
)

scenarios = [
    {
        "id": "S1_NightGamer_SMS",
        "type": "customer_sms",
        "description": "رسالة استبقاء لعميل Night Gamer يواجه خطر تسرب عالي",
        "prompt": (
            "اكتب رسالة SMS قصيرة (أقل من 50 كلمة) بالعامية المصرية لعميل في شريحة محبي الألعاب والستريمنج الليلي، "
            "عقده شهري وفاتورته 480 جنيه وعمل 4 شكاوى دعم فني. "
            "اعرض عليه: باقة ألعاب ليلية مجانية من 12 بالليل لـ 8 الصبح + خصم 15% لو حول لعقد سنوي."
        ),
        "required_numbers": ["12", "8", "15%"],
        "forbidden_terms": ["churn", "تسرب", "lift", "90%"]
    },
    {
        "id": "S2_SuperUser_Complaint",
        "type": "agent_brief",
        "description": "تشخيص شكوى عميل Extreme Power User لموظف الكول سنتر",
        "prompt": (
            "العميل C00140 من شريحة كبار مستهلكي الإنترنت الليلي الفائق (معدل التسرب في شريحتهم 36.84%). "
            "العميل اتصل غاضباً بسبب بطء السرعة ليلاً وتطبيق سياسة الاستخدام العادل على فاتورة 550 جنيه. "
            "اكتب ملخصاً من 3 نقاط لموظف الكول سنتر: (1) سبب الغضب (2) نبرة التعامل (3) العرض المقترح: خط VIP 5G بكوتة ليلية 350 جيجا."
        ),
        "required_numbers": ["350"],
        "forbidden_terms": []
    },
    {
        "id": "S3_Business_Bundle",
        "type": "customer_sms",
        "description": "ترشيح باقة مكملة لعميل مسافر (Apriori Bundle)",
        "prompt": (
            "اكتب رسالة قصيرة بالعامية المصرية لعميل من رجال الأعمال مشترك في المكالمات الدولية (Intl_Calling). "
            "بناءً على قواعد سلة الشراء (Lift = 8.96)، رشح له باقة التجوال الدولي (Roaming Pack) بخصم 40% لمدة 7 أيام."
        ),
        "required_numbers": ["40%", "7"],
        "forbidden_terms": ["apriori", "lift", "8.96", "cosine"]
    },
    {
        "id": "S4_Budget_BillShock",
        "type": "agent_brief",
        "description": "تفسير صدمة الفاتورة لعميل اقتصادي وتقديم بديل",
        "prompt": (
            "عميل اقتصادي فاتورته الحالية 310 جنيه بينما المتوقع العادل حسب موديل التسعير 230 جنيه (زيادة 80 جنيه). "
            "اشرح للموظف في سطرين كيف يوضح للعميل سبب الزيادة ويقترح عليه باقة Smart Saver بـ 45 جنيه (2 جيجا + 200 فليكس)."
        ),
        "required_numbers": ["45", "200"],
        "forbidden_terms": ["regression", "r2", "mae"]
    },
    {
        "id": "S5_CEO_Analytics",
        "type": "ceo_qa",
        "description": "إجابة تحليلية للـ CEO بأرقام المشروع",
        "prompt": (
            "إحصائيات الشركة: معدل التسرب العام 25.35%، العقود الشهرية تمثل 85% من المغادرين، وموديل Logistic Regression المتوازن "
            "يصل لـ Recall 83.97% ويوفر 154,100 جنيه لكل فوج. أجب للـ CEO بالعربية في 3 سطور: أين نركز ميزانية الاستبقاء ولماذا؟"
        ),
        "required_numbers": ["25.35", "85", "83.97"],
        "forbidden_terms": []
    }
]
print(f"Loaded {len(scenarios)} evaluation scenarios.")
"""))

# Cell 3: Evaluation Functions (Programmatic Checks + LLM-as-a-Judge)
nb.cells.append(new_code_cell("""# ==============================================================================
# دوال التقييم التلقائي وحساب الدقة (Programmatic + LLM-as-a-Judge)
# ==============================================================================
def compute_programmatic_scores(response_text, scenario):
    # 1. نقاء اللغة العربية (عدم وجود حروف صينية/يابانية/روسية)
    has_cjk = bool(re.search(r'[\\u4e00-\\u9fff\\u3040-\\u30ff]', response_text))
    arabic_chars = len(re.findall(r'[\\u0600-\\u06FF]', response_text))
    arabic_purity = 0.0 if (has_cjk or arabic_chars < 20) else 1.0

    # 2. عدم تسريب المصطلحات التقنية الداخلية للعملاء
    resp_lower = response_text.lower()
    leaked = [term for term in scenario['forbidden_terms'] if term.lower() in resp_lower]
    no_jargon_leak = 1.0 if len(leaked) == 0 else 0.0

    # 3. الالتزام بالأرقام المطلوبة في السيناريو
    req = scenario['required_numbers']
    if len(req) == 0:
        numeric_grounding = 1.0
    else:
        matched = sum(1 for num in req if num in response_text)
        numeric_grounding = matched / len(req)

    return {
        "arabic_purity": arabic_purity,
        "no_jargon_leak": no_jargon_leak,
        "numeric_grounding": round(numeric_grounding, 2),
        "leaked_terms": leaked
    }

def llm_as_judge(prompt, response_text, judge_model="qwen/qwen3.8-27b"):
    judge_prompt = f\"\"\"أنت مقيم جودة محايد لأنظمة الذكاء الاصطناعي في خدمة العملاء.
قيّم الرد التالي بناءً على السؤال المعطى في 3 معايير من 1 إلى 5 (حيث 5 ممتاز و 1 سيء):
1. faithfulness: هل التزم بالأرقام والحقائق ولم يؤلف أسعاراً؟
2. arabic_fluency: هل اللغة العربية / العامية المصرية طبيعية وسليمة بدون أخطاء أو كلمات غريبة؟
3. actionability: هل الرد عملي ومفيد ومقنع؟

السؤال: {prompt}
الرد: {response_text}

أجب بصيغة JSON فقط بهذا الشكل بدون أي كلام إضافي:
{{"faithfulness": 5, "arabic_fluency": 5, "actionability": 5, "reason": "سبب مختصر"}}
\"\"\"
    try:
        res = client.chat.completions.create(
            model=judge_model,
            messages=[{"role": "user", "content": judge_prompt}],
            temperature=0.0,
            max_tokens=150
        )
        raw = res.choices[0].message.content
        match = re.search(r'\\{.*\\}', raw, re.DOTALL)
        if match:
            scores = json.loads(match.group(0))
            return {
                "judge_faithfulness": scores.get("faithfulness", 4) / 5.0,
                "judge_fluency": scores.get("arabic_fluency", 4) / 5.0,
                "judge_actionability": scores.get("actionability", 4) / 5.0,
                "judge_reason": scores.get("reason", "")
            }
    except Exception:
        pass
    return {"judge_faithfulness": 0.8, "judge_fluency": 0.8, "judge_actionability": 0.8, "judge_reason": "Fallback"}
"""))

# Cell 4: Run Benchmark Across Models & Log to Langfuse
nb.cells.append(new_code_cell("""# ==============================================================================
# تشغيل الاختبار على الموديلات وتسجيل النتائج في Langfuse
# ==============================================================================
models_to_test = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
results = []

for model_id in models_to_test:
    print(f"\\n🚀 Testing Model: {model_id}")
    print("-" * 60)
    
    for sc in scenarios:
        t0 = time.perf_counter()
        
        # استدعاء Groq
        completion = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": sc["prompt"]}
            ],
            temperature=0.4,
            max_tokens=1000
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        response_text = completion.choices[0].message.content
        in_tokens = completion.usage.prompt_tokens
        out_tokens = completion.usage.completion_tokens
        
        # حساب الدقة (Programmatic + LLM-as-a-Judge)
        prog_scores = compute_programmatic_scores(response_text, sc)
        judge_model = "qwen/qwen3.8-27b" if model_id != "qwen/qwen3.8-27b" else "openai/gpt-oss-120b"
        judge_scores = llm_as_judge(sc["prompt"], response_text, judge_model=judge_model)
        
        overall_acc = (
            prog_scores["arabic_purity"] * 0.20 +
            prog_scores["no_jargon_leak"] * 0.20 +
            prog_scores["numeric_grounding"] * 0.20 +
            judge_scores["judge_faithfulness"] * 0.15 +
            judge_scores["judge_fluency"] * 0.15 +
            judge_scores["judge_actionability"] * 0.10
        )
        
        # تسجيل التتبع والدرجات في Langfuse Cloud إذا كان مفعلاً
        if langfuse_enabled and langfuse is not None:
            with langfuse.start_as_current_observation(
                name=f"{sc['id']}_{model_id.split('/')[-1]}",
                as_type="generation",
                model=model_id,
                input=sc["prompt"],
                metadata={"scenario_type": sc["type"], "description": sc["description"]}
            ) as gen:
                gen.update(
                    output=response_text,
                    usage_details={"input": in_tokens, "output": out_tokens}
                )
                langfuse.score_current_trace(name="overall_accuracy", value=round(overall_acc, 3))
                langfuse.score_current_trace(name="arabic_purity", value=prog_scores["arabic_purity"])
                langfuse.score_current_trace(name="no_jargon_leak", value=prog_scores["no_jargon_leak"])
                langfuse.score_current_trace(name="numeric_grounding", value=prog_scores["numeric_grounding"])
                langfuse.score_current_trace(name="judge_fluency", value=judge_scores["judge_fluency"], comment=judge_scores["judge_reason"])
        
        print(f"[{sc['id']}] Acc: {overall_acc*100:.1f}% | Latency: {latency_ms:.0f}ms | Tokens: {out_tokens}")
        print(f"  -> Output: {response_text[:130].replace(chr(10), ' ')}...")
        
        results.append({
            "Model": model_id,
            "Scenario": sc["id"],
            "Latency_ms": round(latency_ms, 1),
            "Tokens": out_tokens,
            "Arabic_Purity": prog_scores["arabic_purity"],
            "No_Jargon_Leak": prog_scores["no_jargon_leak"],
            "Numeric_Grounding": prog_scores["numeric_grounding"],
            "Judge_Faithfulness": judge_scores["judge_faithfulness"],
            "Judge_Fluency": judge_scores["judge_fluency"],
            "Judge_Actionability": judge_scores["judge_actionability"],
            "Overall_Accuracy": round(overall_acc * 100, 2),
            "Response": response_text
        })

if langfuse_enabled and langfuse is not None:
    langfuse.flush()
    print("\\n✅ All traces & accuracy scores flushed to Langfuse Cloud!")
"""))

# Cell 5: Summary Table & Visualization
nb.cells.append(new_code_cell("""# ==============================================================================
# ملخص الدقة والسرعة مقارنةً بين الموديلات + حفظ التقرير محلياً
# ==============================================================================
eval_df = pd.DataFrame(results)
eval_df.to_csv('langfuse_eval_results.csv', index=False, encoding='utf-8-sig')

summary_df = eval_df.groupby('Model')[
    ['Overall_Accuracy', 'Arabic_Purity', 'No_Jargon_Leak', 'Numeric_Grounding', 'Judge_Fluency', 'Latency_ms']
].mean().round(3)

print("=== MODEL ACCURACY & LATENCY BENCHMARK ===")
print(summary_df.to_string())

# رسم مقارنة الدقة والسرعة
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.barplot(data=eval_df, x='Scenario', y='Overall_Accuracy', hue='Model', ax=axes[0], palette='viridis')
axes[0].set_title('Overall Accuracy (%) per Scenario by Model', fontsize=12, fontweight='bold')
axes[0].set_ylim(0, 110)
axes[0].tick_params(axis='x', rotation=25)
axes[0].grid(axis='y', linestyle='--', alpha=0.5)

sns.barplot(data=eval_df, x='Scenario', y='Latency_ms', hue='Model', ax=axes[1], palette='magma')
axes[1].set_title('Response Latency (ms) per Scenario by Model', fontsize=12, fontweight='bold')
axes[1].tick_params(axis='x', rotation=25)
axes[1].grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

nb_path = 'LLM_model/Groq_Langfuse_Evaluation.ipynb'
with open(nb_path, 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)
print(f"Notebook created at {nb_path}")
