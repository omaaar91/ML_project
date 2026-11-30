import os
import json
import random
import joblib
import pandas as pd
import numpy as np

random.seed(42)
np.random.seed(42)

print("=== GENERATING GROUNDED ARABIC TRAINING DATASET FOR NILE CONNECT ===")

# 1. Load production models & datasets
models_dir = 'models'
churn_model = joblib.load(os.path.join(models_dir, 'churn_logistic_pipeline.joblib'))
bill_model = joblib.load(os.path.join(models_dir, 'bill_regression_pipeline.joblib'))
seg_bundle = joblib.load(os.path.join(models_dir, 'customer_segmentation_bundle.joblib'))

df_cust = pd.read_csv('Original_Data/customers.csv').drop_duplicates(subset=['customer_id']).copy()
df_usage = pd.read_csv('Original_Data/usage_behavior.csv').copy()

# Standardize text columns cleanly
df_cust['gender'] = df_cust['gender'].astype(str).str.strip().str.capitalize()
df_cust['contract_type'] = df_cust['contract_type'].astype(str).str.strip().replace({
    '1-year': '1-Year', '2-year': '2-Year', 'monthly': 'Monthly'
})
df_cust['payment_method'] = df_cust['payment_method'].astype(str).str.strip()
df_cust['device_type'] = df_cust['device_type'].astype(str).str.strip()
df_cust['plan'] = df_cust['plan'].astype(str).str.strip()
df_cust['governorate'] = df_cust['governorate'].astype(str).str.strip()
df_cust['has_home_internet'] = df_cust['has_home_internet'].astype(str).str.strip()

# Merge with usage_behavior (2,000 customers)
df_merged = pd.merge(df_cust, df_usage, on='customer_id', how='inner')

# Predict segments
usage_cols = seg_bundle['features']
df_merged['cluster_id'] = seg_bundle['pipeline'].predict(df_merged[usage_cols])
df_merged['persona'] = df_merged['cluster_id'].map(seg_bundle['persona_map'])

# Predict churn probability & expected bill
feature_cols = [
    'age', 'gender', 'governorate', 'tenure_months', 'contract_type', 'plan',
    'payment_method', 'device_type', 'has_home_internet', 'data_usage_gb',
    'voice_minutes', 'sms_count', 'num_services', 'support_calls',
    'late_payments', 'monthly_bill_egp'
]
df_merged['churn_prob'] = churn_model.predict_proba(df_merged[feature_cols])[:, 1]
df_merged['expected_bill'] = bill_model.predict(df_merged[feature_cols].drop(columns=['monthly_bill_egp']))

# Arabic mappings
persona_ar = {
    'Night Gamers & Heavy Streamers': 'محبي الألعاب والستريمنج الليلي',
    'Budget / Light Users': 'أصحاب الاستهلاك الاقتصادي والخفيف',
    'Social Media Addicts': 'مستخدمي السوشيال ميديا بكثافة',
    'Business Jetsetters & Callers': 'رجال الأعمال والمسافرين',
    'Extreme Night Power Users': 'كبار مستهلكي الإنترنت الليلي الفائق'
}

contract_ar = {
    'Monthly': 'عقد شهري',
    '1-Year': 'عقد سنوي (سنة)',
    '2-Year': 'عقد سنتين'
}

offers_by_persona = {
    'Night Gamers & Heavy Streamers': (
        "باقة Nile Night Rush الليلية (إنترنت فائق السرعة غير محدود من 12 منتصف الليل لـ 8 صباحاً + خصم 30% على راوتر WiFi-6)",
        "جهزنا لك باقة ألعاب ليلية مفتوحة من 12 بالليل لـ 8 الصبح بدون خصم من باقتك الأساسية، عشان تلعب وتستمتع بأقل Ping!"
    ),
    'Budget / Light Users': (
        "باقة Nile Smart Saver الاقتصادية (2 جيجا + 200 فليكس بـ 45 جنيه + كاش باك 10% على شحن المحفظة)",
        "وفر أكتر مع باقة سمارت الجديدة: 2 جيجا و200 فليكس بـ 45 جنيه بس، وكمان ليك كاش باك 10% لما تشحن من محفظة Nile Cash."
    ),
    'Social Media Addicts': (
        "باقة Nile Infinite Social (فيسبوك وإنستجرام وتيك توك وواتساب بلا حدود + 8 جيجا تصفح بـ 110 جنيه)",
        "خليك أونلاين طول الوقت! باقة السوشيال المفتوحة بتديك فيسبوك وتيك توك وإنستجرام وواتساب بلا حدود، ومعاهم 8 جيجا لأي تصفح تاني."
    ),
    'Business Jetsetters & Callers': (
        "باقة Nile Executive Passport (1500 دقيقة محلية + 60 دقيقة دولية + 15 يوم تجوال دولي بـ 350 جنيه)",
        "لأن وقتك وشغلك يهمنا، وفرنا لك باقة رجال الأعمال: 1500 دقيقة محلية و60 دقيقة دولية مع 15 يوم تجوال عشان تفضل متواصل في كل مكان."
    ),
    'Extreme Night Power Users': (
        "خط Nile VIP Dedicated 5G (كوتة ليلية 350 جيجا بدون تحديد سرعة + دعم فني مخصص بـ 550 جنيه)",
        "تقديراً لاستخدامك المميز، وفرنا لك خط VIP بأولوية قصوى على الشبكة وكوتة ليلية 350 جيجا بدون أي تقليل للسرعة مع دعم فني مباشر."
    )
}

system_prompt = (
    "أنت المساعد الذكي لشركة الاتصالات المصرية 'Nile Connect'. "
    "مهمتك مساعدة فريق خدمة العملاء والتسويق باللغة العربية فقط (العامية المصرية الراقية في رسائل العملاء، والعربية الواضحة في التقارير). "
    "التزم التزاماً تاماً بالأرقام والبيانات المعطاة ولا تخترع أي أرقام أو عروض إضافية، ولا تذكر مصطلحات تقنية مثل (نسبة تسرب أو Churn) للعميل مباشرة."
)

examples = []

# Sample 250 diverse customers across all 5 clusters
sampled_df = df_merged.groupby('cluster_id', group_keys=False).apply(
    lambda x: x.sample(min(len(x), 55), random_state=42)
).head(250).reset_index(drop=True)

for idx, row in sampled_df.iterrows():
    cid = row['customer_id']
    tenure = int(row['tenure_months'])
    contract = row['contract_type']
    c_ar = contract_ar.get(contract, contract)
    plan = row['plan']
    bill = round(float(row['monthly_bill_egp']), 1)
    exp_bill = round(float(row['expected_bill']), 1)
    calls = int(row['support_calls'])
    late = int(row['late_payments'])
    prob = round(float(row['churn_prob']) * 100, 1)
    persona = row['persona']
    p_ar = persona_ar[persona]
    offer_desc, sms_offer = offers_by_persona[persona]
    gov = row['governorate']

    risk_level = "مرتفع جداً" if prob >= 60 else ("متوسط" if prob >= 30 else "منخفض")

    # Task A: Agent Brief (ملخص لموظف الكول سنتر)
    if idx % 3 == 0:
        user_msg = (
            f"اعمل ملخص تشخيصي سريع لموظف الكول سنتر للعميل {cid} من {gov}:\n"
            f"- مدة الاشتراك: {tenure} شهر | العقد: {c_ar} | الباقة: {plan}\n"
            f"- الفاتورة الحالية: {bill} جنيه (المتوقع العادل: {exp_bill} جنيه)\n"
            f"- شكاوى الدعم: {calls} مكالمات | التأخير في السداد: {late} مرات\n"
            f"- الشريحة: {p_ar} | احتمالية المغادرة: {prob}%"
        )
        
        reasons = []
        if contract == 'Monthly':
            reasons.append("العقد الشهري سهل الإلغاء")
        if calls >= 3:
            reasons.append(f"تكرار شكاوى الدعم ({calls} مرات)")
        if bill - exp_bill > 40:
            reasons.append(f"ارتفاع الفاتورة عن المتوسط العادل بـ {round(bill - exp_bill)} جنيه")
        if late >= 2:
            reasons.append(f"التأخر في السداد ({late} مرات)")
        if not reasons:
            reasons.append("الحالة مستقرة ولا توجد شكاوى مؤثرة")
        reasons_str = " و".join(reasons)

        advice = (
            "ابدأ بالاعتذار اللبق عن أي إزعاج تقني، وتجنب لوم العميل على التأخير، واعرض عليه التحويل لعقد سنوي مع باقة مخصصة."
            if prob >= 40 else
            "اشكر العميل على ولائه المستمر، واعرض عليه مراجعة دورية لباقته لضمان أفضل قيمة مقابل الفاتورة."
        )

        assistant_msg = (
            f"**تشخيص حالة العميل {cid}:**\n"
            f"• **مستوى الخطر:** {risk_level} ({prob}%) — ينتمي لشريحة {p_ar}.\n"
            f"• **أبرز الأسباب:** {reasons_str}.\n"
            f"• **توجيه للموظف:** {advice}\n"
            f"• **العرض الأنسب:** {offer_desc}."
        )
        examples.append({"messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg}
        ]})

    # Task B: Egyptian Arabic Retention SMS (رسالة SMS بالعامية المصرية)
    elif idx % 3 == 1:
        user_msg = (
            f"اكتب رسالة SMS قصيرة وجذابة بالعامية المصرية لعميل في شريحة ({p_ar}) "
            f"فاتورته {bill} جنيه وعقده ({c_ar})، وعدد شكاواه {calls}. "
            f"قدّم له العرض ده: {offer_desc}."
        )

        greetings = [
            "مساء الخير يا فندم، راحتك في Nile Connect دايماً أولويتنا!",
            "أهلاً بحضرتك من عيلة Nile Connect، دايماً بنهتم نقدم لك أفضل تجربة!",
            "عميلنا العزيز، في Nile Connect بنقدّر وجودك معانا جداً!"
        ]
        g = greetings[idx % len(greetings)]
        
        extra = ""
        if contract == 'Monthly' and prob >= 50:
            extra = " وكمان لو حوّلت لعقد سنوي دلوقتي هتاخد خصم 15% إضافي على فاتورتك."
        elif calls >= 3:
            extra = " وعشان نعتذر لك عن أي بطء واجهته مؤخراً، فعلنا لك أولوية الدعم الفني السريع."

        assistant_msg = (
            f"{g} {sms_offer}{extra} "
            f"للتفعيل فوراً كلم 111 مجاناً أو رد بـ 'موافق'."
        )
        examples.append({"messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg}
        ]})

    # Task C: Bundle Cross-Sell Recommendation (ترشيح باقة مكملة)
    else:
        bundle_scenarios = [
            (
                "Home_Internet", "Router_Upgrade (Lift=2.41)",
                "لأنك مشترك في الإنترنت المنزلي من Nile Connect، بنرشح لك ترقية الراوتر لـ Dual-Band WiFi-6 بدون مقدم في حال التجديد السنوي، عشان تستمتع بتغطية أقوى في البيت كله."
            ),
            (
                "Intl_Calling", "Roaming_Pack (Lift=8.96)",
                "بما إنك بتستخدم المكالمات الدولية، تقدر تضيف دلوقتي باقة التجوال الدولي (Roaming Pack) بخصم 40% لمدة 7 أيام عشان تفضل متواصل أثناء سفرك بأقل تكلفة."
            ),
            (
                "Device_Installment", "Antivirus (Lift=5.97)",
                "مبروك موبايلك الجديد بالتقسيط من Nile Connect! عشان تحافظ على جهازك وبياناتك، بنقدملك باقة الحماية الشاملة (Antivirus) وتأمين الشاشة مجاناً لمدة 6 شهور."
            ),
            (
                "Streaming_Bundle", "Home_Internet & Cloud_Storage (Lift=2.73)",
                "عشان تستمتع بمشاهدة أفلامك ومسلسلاتك بأعلى جودة بدون تقطيع، بنرشح لك باقة الإنترنت المنزلي مع مساحة تخزين سحابية 100 جيجا بسعر مخفض."
            )
        ]
        svc, rec, pitch = bundle_scenarios[idx % len(bundle_scenarios)]
        user_msg = (
            f"العميل {cid} (شريحة {p_ar}) مشترك حالياً في خدمة ({svc}). "
            f"بناءً على قواعد سلة الشراء، الخدمة المكملة الأنسب هي ({rec}). "
            f"اكتب ترشيح مقنع بالعربية للعميل."
        )
        examples.append({"messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": pitch}
        ]})

# Add a few CEO Analytical Q&A examples in Arabic
ceo_qas = [
    (
        "ما هي أكبر أسباب تسرب العملاء في Nile Connect وكيف نعالجها؟",
        "بناءً على تحليل بيانات 3,000 عميل، يبلغ معدل التسرب العام 25.35%. تتركز المغادرة في العقود الشهرية (تمثل 85% من المغادرين) والعملاء الذين سجلوا 3 شكاوى دعم فني فأكثر. الحل الفوري هو تفعيل تنبيه تلقائي عند الشكوى الثالثة وتقديم خصم 15% لتحويلهم إلى عقود سنوية."
    ),
    (
        "ما هي الشريحة الأكثر خطورة من حيث تسرب العملاء؟",
        "الشريحة الأكثر خطورة هي شريحة كبار مستهلكي الإنترنت الليلي الفائق (Extreme Night Power Users)، حيث يصل معدل التسرب فيها إلى 36.84% (أعلى بـ 45% من متوسط الشركة) بسبب تأثرهم بسياسات الاستخدام العادل وتقليل السرعة ليلاً."
    ),
    (
        "لماذا تختلف فواتير العملاء بين 200 و600 جنيه؟",
        "أظهر نموذج الانحدار الخطي بدقة 84.1% أن الفاتورة تتحدد بأربعة عوامل واضحة: نوع الباقة (+174 جنيه لباقة Premium)، واستهلاك الداتا (+5.1 جنيه لكل جيجابايت)، والاشتراك في الإنترنت المنزلي (+82 جنيه)، وعدد الخدمات الإضافية (+22 جنيه لكل خدمة)."
    )
]
for q, a in ceo_qas:
    examples.append({"messages": [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": q},
        {"role": "assistant", "content": a}
    ]})

os.makedirs('LLM_model', exist_ok=True)
out_path = 'LLM_model/nile_connect_arabic_train.jsonl'
with open(out_path, 'w', encoding='utf-8') as f:
    for ex in examples:
        f.write(json.dumps(ex, ensure_ascii=False) + '\n')

print(f"Generated {len(examples)} clean Arabic training examples!")
print(f"Saved to: {out_path}")
