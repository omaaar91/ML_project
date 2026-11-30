import os
import re
import time
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from groq import Groq

try:
    from langfuse import Langfuse
    LANGFUSE_AVAILABLE = True
except ImportError:
    LANGFUSE_AVAILABLE = False

load_dotenv()


def get_groq_client():
    """Initialize and return Groq client from environment."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing in .env")
    return Groq(api_key=api_key)


def get_langfuse_client():
    """Initialize Langfuse Cloud client if keys are configured in .env."""
    if not LANGFUSE_AVAILABLE:
        return None
    pk = os.getenv("LANGFUSE_PUBLIC_KEY")
    sk = os.getenv("LANGFUSE_SECRET_KEY")
    host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
    if pk and sk:
        try:
            lf = Langfuse(public_key=pk, secret_key=sk, host=host)
            if lf.auth_check():
                return lf
        except Exception:
            return None
    return None


def stream_retention_copilot(customer_ctx: dict, complaint_text: str = "", model_id: str = "openai/gpt-oss-120b", lang: str = "Arabic"):
    """
    Generator that streams retention talking track, complaint triage, and personalized SMS
    from Groq API while logging the full trace to Langfuse Cloud.
    """
    client = get_groq_client()
    lf = get_langfuse_client()

    if lang == "Arabic":
        system_prompt = (
            "أنت المساعد الذكي لشركة الاتصالات المصرية 'Nile Connect'. "
            "مهمتك مساعدة موظف الكول سنتر باللغة العربية فقط (توجيه احترافي للموظف + رسالة SMS بالعامية المصرية الراقية للعميل). "
            "التزم التزاماً تاماً بالأرقام المعطاة ولا تخترع أسعاراً أو باقات، وممنوع تماماً ذكر كلمة (Churn أو نسبة تسرب أو Lift) داخل رسالة العميل."
        )
        complaint_block = f"\n- نص شكوى العميل الحية: \"{complaint_text}\"" if complaint_text.strip() else "\n- لا توجد شكوى نصية إضافية."
        user_prompt = f"""بيانات العميل الحالية من نماذج الـ ML:
- الكود: {customer_ctx.get('customer_id', 'عميل جديد')} | المحافظة: {customer_ctx.get('governorate')}
- العقد: {customer_ctx.get('contract_type')} | الباقة: {customer_ctx.get('plan')} | مدة الاشتراك: {customer_ctx.get('tenure_months')} شهر
- الفاتورة الحالية: {customer_ctx.get('monthly_bill_egp')} جنيه (المتوقع العادل: {customer_ctx.get('expected_bill'):.1f} جنيه)
- شكاوى الدعم: {customer_ctx.get('support_calls')} | التأخير في السداد: {customer_ctx.get('late_payments')}
- احتمالية المغادرة (Churn): {customer_ctx.get('churn_prob')*100:.1f}%
- الشريحة السلوكية: {customer_ctx.get('persona', 'غير محدد')}
- الباقة المكملة المرشحة: {customer_ctx.get('recommended_bundle', 'ترقية الباقة المناسبة')}{complaint_block}

المطلوب كتابته بوضوح في 3 أقسام:
1. **تشخيص سريع للموظف (Agent Brief & Sentiment):** تحليل سبب الخطر ونبرة العميل وكيفية بدء المكالمة.
2. **رسالة SMS مخصصة للعميل (بالعامية المصرية):** رسالة جذابة (أقل من 55 كلمة) تعالج مشكلته وتعرض عليه الحل المناسب (خصم 15% عند التحويل لعقد سنوي أو الباقة المرشحة).
3. **الإجراء الأفضل التالي (Next-Best-Action):** خطوة عملية واحدة في الـ CRM."""
    else:
        system_prompt = (
            "You are an expert Telecom Customer Retention Copilot for 'Nile Connect' in Egypt. "
            "Use ONLY the provided numbers. Never mention internal terms like 'Churn Probability' or 'Lift' inside customer-facing messages."
        )
        complaint_block = f"\n- Live Complaint: \"{complaint_text}\"" if complaint_text.strip() else ""
        user_prompt = f"""Customer ML Profile:
- ID: {customer_ctx.get('customer_id', 'Simulated')} | Governorate: {customer_ctx.get('governorate')}
- Contract: {customer_ctx.get('contract_type')} | Plan: {customer_ctx.get('plan')} | Tenure: {customer_ctx.get('tenure_months')} months
- Bill: {customer_ctx.get('monthly_bill_egp')} EGP (Expected Fair Bill: {customer_ctx.get('expected_bill'):.1f} EGP)
- Support Calls: {customer_ctx.get('support_calls')} | Late Payments: {customer_ctx.get('late_payments')}
- Churn Risk: {customer_ctx.get('churn_prob')*100:.1f}% | Segment: {customer_ctx.get('persona', 'N/A')}
- Recommended Bundle: {customer_ctx.get('recommended_bundle', 'Loyalty Plan')}{complaint_block}

Provide:
1. **Agent Talking Track & Sentiment:** Root causes and tone guidance.
2. **Personalized Retention SMS/Email:** Under 60 words, empathetic and persuasive.
3. **Next-Best-Action:** Immediate CRM step."""

    full_response = []
    t0 = time.perf_counter()

    stream = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.4,
        max_tokens=1000,
        stream=True,
    )

    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            full_response.append(delta)
            yield delta

    latency_ms = (time.perf_counter() - t0) * 1000
    final_text = "".join(full_response)

    if lf is not None:
        try:
            with lf.start_as_current_observation(
                name="streamlit_retention_copilot",
                as_type="generation",
                model=model_id,
                input=user_prompt,
                metadata={
                    "customer_id": str(customer_ctx.get("customer_id", "Simulated")),
                    "churn_prob": round(float(customer_ctx.get("churn_prob", 0)), 3),
                    "latency_ms": round(latency_ms, 1),
                    "language": lang,
                },
            ) as gen:
                gen.update(output=final_text)
            lf.flush()
        except Exception:
            pass


def run_text_to_pandas_ceo(question: str, df_customers: pd.DataFrame, model_id: str = "qwen/qwen3.8-27b"):
    """
    Translates a CEO question into a safe Pandas expression on df_customers,
    executes it to get exact grounded numbers, and returns (code, raw_result, arabic_answer).
    """
    client = get_groq_client()
    lf = get_langfuse_client()

    schema_info = (
        "DataFrame `df` columns: "
        "customer_id (str), age (int), gender ('Male'/'Female'), governorate (str: Cairo, Giza, Alexandria, ...), "
        "tenure_months (int), contract_type ('Monthly', '1-Year', '2-Year'), plan ('Basic', 'Standard', 'Premium'), "
        "payment_method (str), device_type (str), has_home_internet ('Yes'/'No'), "
        "data_usage_gb (float), voice_minutes (float), sms_count (int), num_services (int), "
        "support_calls (int), late_payments (int), monthly_bill_egp (float), churn (int: 1=Left, 0=Retained)."
    )

    code_prompt = f"""You are a Python Pandas expert. Given a question about Nile Connect's telecom dataframe `df`, write ONLY a single valid Python expression (or 1-line assignment to `result`) that answers the question.
{schema_info}
Rules:
- Use `df` directly. Do NOT import anything or read files.
- Always handle case/whitespace safely if needed, though `df` is already cleaned.
- Return ONLY the Python expression inside ```python ... ``` with no explanation.

Question: {question}"""

    code_resp = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": code_prompt}],
        temperature=0.0,
        max_tokens=300,
    )
    raw_code_msg = code_resp.choices[0].message.content
    match = re.search(r"```python\s*(.*?)\s*```", raw_code_msg, re.DOTALL)
    expr = match.group(1).strip() if match else raw_code_msg.strip().strip("`")

    # Clean potential "result =" prefix
    if expr.startswith("result ="):
        expr = expr.replace("result =", "", 1).strip()

    # Safe restricted evaluation
    safe_globals = {"__builtins__": {"len": len, "round": round, "sum": sum, "min": min, "max": max, "int": int, "float": float}}
    safe_locals = {"df": df_customers, "pd": pd, "np": np}

    try:
        # Block dangerous keywords
        forbidden = ["import", "open(", "exec", "eval", "os.", "sys.", "__", "subprocess"]
        if any(bad in expr for bad in forbidden):
            raise ValueError("Unsafe expression blocked.")
        raw_result = eval(expr, safe_globals, safe_locals)
    except Exception as e:
        raw_result = f"Error executing query: {e}"

    # Format result string for LLM explanation
    if isinstance(raw_result, (pd.DataFrame, pd.Series)):
        result_str = raw_result.head(10).to_string()
    else:
        result_str = str(raw_result)

    explain_prompt = f"""أنت مستشار بيانات تنفيذي لـ CEO شركة Nile Connect.
سؤال المدير: {question}
الكود المنفذ على البيانات الحقيقية: `{expr}`
النتيجة الرقمية الدقيقة من قاعدة البيانات:
{result_str}

اكتب إجابة تنفيذية واضحة ومباشرة بالعربية في 2-3 سطور تشرح النتيجة بالأرقام الدقيقة وتقدم توصية عملية سريعة."""

    ans_resp = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": explain_prompt}],
        temperature=0.3,
        max_tokens=500,
    )
    arabic_answer = ans_resp.choices[0].message.content

    if lf is not None:
        try:
            with lf.start_as_current_observation(
                name="ceo_text_to_pandas",
                as_type="generation",
                model=model_id,
                input=question,
                metadata={"pandas_expr": expr, "raw_result": result_str[:300]},
            ) as gen:
                gen.update(output=arabic_answer)
            lf.flush()
        except Exception:
            pass

    return expr, raw_result, arabic_answer


def stream_batch_ceo_memo(summary_stats: dict, model_id: str = "openai/gpt-oss-120b"):
    """Streams an automated executive memo summarizing batch CSV churn predictions."""
    client = get_groq_client()
    lf = get_langfuse_client()

    prompt = f"""أنت كبير محللي البيانات في شركة Nile Connect. تم فحص ملف عملاء جديد بالذكاء الاصطناعي وكانت النتائج:
- إجمالي العملاء المفحوصين: {summary_stats['total_customers']:,}
- عدد العملاء في خطر حرج (>= 60%): {summary_stats['high_risk_count']:,} ({summary_stats['high_risk_pct']:.1f}%)
- الخسارة المالية المحتملة (1,500 جنيه/عميل): {summary_stats['financial_exposure_egp']:,.0f} جنيه
- أكثر محافظة معرضة للخطر: {summary_stats['top_gov']}
- أكثر نوع عقد معرض للخطر: {summary_stats['top_contract']}

اكتب مذكرة تنفيذية موجزة بالعربية للـ CEO من 4 نقاط: (الملخص، حجم الخطر المالي، بؤرة الخطر، وخطوة التحرك الفوري غداً)."""

    full_resp = []
    stream = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4,
        max_tokens=800,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            full_resp.append(delta)
            yield delta

    if lf is not None:
        try:
            with lf.start_as_current_observation(
                name="batch_ceo_memo",
                as_type="generation",
                model=model_id,
                input=prompt,
                metadata=summary_stats,
            ) as gen:
                gen.update(output="".join(full_resp))
            lf.flush()
        except Exception:
            pass
