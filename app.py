import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from src.llm_copilot import (
    get_langfuse_client,
    stream_retention_copilot,
    generate_structured_retention_playbook,
    generate_bundle_offer_message,
    run_text_to_pandas_ceo,
    stream_batch_ceo_memo,
)

# ==============================================================================
# 1. STREAMLIT APP CONFIGURATION & THEMING
# ==============================================================================
st.set_page_config(
    page_title="Nile Connect · Telecom Customer Intelligence",
    page_icon="📶",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main { background-color: #F8FAFC; }
    .stApp { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
    .brand-header {
        background: linear-gradient(135deg, #1A365D 0%, #2B6CB0 100%);
        padding: 24px;
        border-radius: 12px;
        color: white;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    .brand-title { font-size: 28px; font-weight: 800; margin-bottom: 4px; letter-spacing: -0.5px; }
    .brand-subtitle { font-size: 14px; color: #E2E8F0; font-weight: 400; }
    .metric-card {
        background-color: white;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 16px 20px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        margin-bottom: 12px;
    }
    .metric-title { font-size: 12px; font-weight: 700; color: #718096; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 6px; }
    .metric-val { font-size: 26px; font-weight: 800; color: #1A202C; }
    .metric-desc { font-size: 11px; color: #4A5568; margin-top: 4px; }
    .badge-danger { background-color: #FED7D7; color: #9B2C2C; padding: 4px 10px; border-radius: 9999px; font-weight: 700; font-size: 12px; display: inline-block; }
    .badge-warning { background-color: #FEEBC8; color: #9C4221; padding: 4px 10px; border-radius: 9999px; font-weight: 700; font-size: 12px; display: inline-block; }
    .badge-success { background-color: #C6F6D5; color: #22543D; padding: 4px 10px; border-radius: 9999px; font-weight: 700; font-size: 12px; display: inline-block; }
    .badge-persona { background-color: #EBF8FF; color: #2B6CB0; padding: 6px 14px; border-radius: 8px; font-weight: 700; font-size: 13px; border: 1px solid #BEE3F8; display: inline-block; }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. CACHED ASSET LOADING (MODELS, DATA, LANGFUSE)
# ==============================================================================
@st.cache_resource
def load_production_models():
    models_dir = 'models'
    churn_logreg = joblib.load(os.path.join(models_dir, 'churn_logistic_pipeline.joblib'))
    churn_xgb = joblib.load(os.path.join(models_dir, 'churn_xgboost_pipeline.joblib'))
    bill_reg = joblib.load(os.path.join(models_dir, 'bill_regression_pipeline.joblib'))
    seg_bundle = joblib.load(os.path.join(models_dir, 'customer_segmentation_bundle.joblib'))
    rec_bundle = joblib.load(os.path.join(models_dir, 'service_recommender_bundle.joblib'))
    with open(os.path.join(models_dir, 'model_metadata.json'), 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    return churn_logreg, churn_xgb, bill_reg, seg_bundle, rec_bundle, metadata


@st.cache_data
def load_datasets():
    df_c = pd.read_csv('Original_Data/customers.csv').drop_duplicates(subset=['customer_id']).copy()
    df_c['gender'] = df_c['gender'].astype(str).str.strip().str.capitalize()
    df_c['contract_type'] = df_c['contract_type'].astype(str).str.strip().replace({
        '1-year': '1-Year', '2-year': '2-Year', 'monthly': 'Monthly'
    })
    df_c['churn'] = df_c['churn'].apply(lambda x: 1 if str(x).lower().strip() in ['1', 'yes', 'true'] else 0)
    df_u = pd.read_csv('Original_Data/usage_behavior.csv').copy()
    return df_c, df_u


@st.cache_resource
def init_langfuse():
    return get_langfuse_client()


churn_logreg, churn_xgb, bill_reg, seg_bundle, rec_bundle, metadata = load_production_models()
df_customers, df_usage = load_datasets()
langfuse_client = init_langfuse()

# ==============================================================================
# 3. SIDEBAR NAVIGATION & MODEL SETTINGS
# ==============================================================================
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/satellite-in-orbit.png", width=64)
    st.title("Nile Connect AI")
    st.caption("Telecom Customer Intelligence Platform · v3.0")
    st.markdown("---")

    st.subheader("⚙️ ML Model Settings")
    model_choice = st.radio(
        "Churn Classifier Engine:",
        ["Logistic Regression (Cost-Optimized / Recall 84%)", "XGBoost Classifier (Tree Ensemble)"],
        index=0
    )
    active_churn_model = churn_logreg if "Logistic" in model_choice else churn_xgb

    st.subheader("🤖 Groq LLM Engine")
    llm_choice = st.selectbox(
        "Active LLM Model:",
        ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"],
        index=0,
        help="gpt-oss-120b: 93.4% Acc (Highest Fluency) | qwen3.8-27b: 90.7% Acc (Fastest)"
    )

    st.markdown("---")
    st.subheader("📌 System Status")
    st.success("● ML Models: Production Ready")
    st.success("● Groq API: Connected (.env)")
    if langfuse_client is not None:
        st.success("● Langfuse Cloud: Live Tracking")
        st.markdown("[🔗 View Langfuse Traces](https://cloud.langfuse.com/project/cmx3ncwnn01abad0fdxs2t0ci/traces)")
    else:
        st.warning("● Langfuse: Offline")

    st.markdown("---")
    st.caption("AI & Data Science Diploma Capstone Project")

# ==============================================================================
# 4. HEADER BANNER
# ==============================================================================
st.markdown("""
<div class="brand-header">
    <div class="brand-title">📶 Nile Connect Customer Intelligence & GenAI Suite</div>
    <div class="brand-subtitle">Predictive Churn Modeling · Behavioral Micro-Segmentation · Apriori Bundling · Groq + Langfuse AI Copilot</div>
</div>
""", unsafe_allow_html=True)

tab_kpi, tab_customer, tab_recommender, tab_copilot, tab_ceo = st.tabs([
    "📊 Executive KPI Dashboard",
    "🎯 Customer 360 & Churn Predictor",
    "🛒 Smart Bundle Recommender",
    "🤖 AI Retention Copilot (Groq Live)",
    "💬 CEO Data Chat & Batch Scoring"
])

# ==============================================================================
# TAB 1: EXECUTIVE KPI DASHBOARD
# ==============================================================================
with tab_kpi:
    st.subheader("Executive Overview & Macro Performance Indicators")
    st.caption("Live pulse on Nile Connect's subscriber base, billing predictability, and defection risks.")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Total Active Subscribers</div>
            <div class="metric-val">{len(df_customers):,}</div>
            <div class="metric-desc">Across 10 Egyptian Governorates</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Overall Churn Rate</div>
            <div class="metric-val" style="color: #E53E3E;">{df_customers['churn'].mean()*100:.2f}%</div>
            <div class="metric-desc">Target: Reduce to &lt; 18% via ML retention</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Average Monthly Bill</div>
            <div class="metric-val">{df_customers['monthly_bill_egp'].mean():.2f} EGP</div>
            <div class="metric-desc">Regression Explained Variance: 84.1%</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-title">Financial Savings / Cohort</div>
            <div class="metric-val" style="color: #38A169;">154,100 EGP</div>
            <div class="metric-desc">Tuned Model vs 'Do Nothing' Baseline</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 📉 Churn Distribution by Contract Type")
        fig, ax = plt.subplots(figsize=(7, 4.2))
        contract_churn = df_customers.groupby('contract_type')['churn'].mean().sort_values(ascending=False) * 100
        bars = ax.bar(contract_churn.index, contract_churn.values, color=['#E53E3E', '#3182CE', '#38A169'], edgecolor='black', alpha=0.85)
        ax.set_ylabel("Churn Rate (%)", fontweight='bold')
        ax.set_ylim(0, 50)
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 1, f"{h:.1f}%", ha='center', fontweight='bold', fontsize=9)
        st.pyplot(fig)
        st.info("💡 **Insight:** Month-to-Month contracts represent 85% of all churners. 1-Year and 2-Year contracts create strong retention lock-in.")

    with c2:
        st.markdown("#### 👥 Customer Base Breakdown by Behavioral Persona")
        fig, ax = plt.subplots(figsize=(7, 4.2))
        persona_shares = [28.3, 26.3, 22.7, 20.9, 1.9]
        persona_labels = [
            'Social Media Addicts\n(28.3%)',
            'Night Gamers\n(26.3%)',
            'Budget Users\n(22.7%)',
            'Business Travelers\n(20.9%)',
            'Super Users\n(1.9%)'
        ]
        colors = ['#4299E1', '#805AD5', '#ECC94B', '#48BB78', '#F56565']
        ax.pie(persona_shares, labels=persona_labels, autopct='%1.1f%%', startangle=140, colors=colors,
               textprops={'fontsize': 8, 'fontweight': 'bold'}, wedgeprops={'edgecolor': 'white', 'linewidth': 1.5})
        st.pyplot(fig)
        st.info("💡 **Insight:** Over 54% of Nile Connect's base are heavy digital consumers (Social Media & Night Gamers).")

# ==============================================================================
# TAB 2: CUSTOMER 360 & CHURN PREDICTOR
# ==============================================================================
with tab_customer:
    st.subheader("Individual Customer Risk Profiler & Diagnostic Engine")
    st.caption("Inspect existing subscribers or simulate new profiles to compute real-time defection probabilities.")

    col_input, col_results = st.columns([1.1, 1.3])

    with col_input:
        st.markdown("#### 👤 Subscriber Identification & Input Mode")
        input_mode = st.radio("Input Method:", ["Select Existing Customer by ID", "Simulate Custom Customer Profile"], horizontal=True)

        default_data = {
            'age': 35, 'gender': 'Male', 'governorate': 'Cairo', 'tenure_months': 6,
            'contract_type': 'Monthly', 'plan': 'Standard', 'payment_method': 'Credit card',
            'device_type': 'Android', 'has_home_internet': 'Yes', 'data_usage_gb': 35.0,
            'voice_minutes': 300.0, 'sms_count': 30, 'num_services': 2,
            'support_calls': 3, 'late_payments': 1, 'monthly_bill_egp': 450.0
        }
        selected_id = "Simulated"
        detected_persona = "Night Gamers & Heavy Streamers"

        if input_mode == "Select Existing Customer by ID":
            cust_id_list = df_customers['customer_id'].tolist()
            selected_id = st.selectbox("Search Customer ID (C00001 - C03000):", cust_id_list, index=cust_id_list.index('C00045') if 'C00045' in cust_id_list else 0)
            cust_row = df_customers[df_customers['customer_id'] == selected_id].iloc[0]
            for k in default_data.keys():
                if k in cust_row and pd.notna(cust_row[k]):
                    default_data[k] = cust_row[k]

            # Lookup Part 5 persona if in first 2,000 customers
            u_match = df_usage[df_usage['customer_id'] == selected_id]
            if len(u_match) > 0:
                cluster_id = seg_bundle['pipeline'].predict(u_match[seg_bundle['features']])[0]
                detected_persona = seg_bundle['persona_map'][cluster_id]
            else:
                detected_persona = "General Consumer (Outside first 2,000 usage sample)"

        st.markdown("##### Account & Contract Attributes")
        c_a1, c_a2 = st.columns(2)
        with c_a1:
            contract_type = st.selectbox("Contract Type", metadata['categorical_options']['contract_type'],
                                         index=metadata['categorical_options']['contract_type'].index(default_data['contract_type']) if default_data['contract_type'] in metadata['categorical_options']['contract_type'] else 0)
            plan = st.selectbox("Plan Tier", metadata['categorical_options']['plan'],
                                index=metadata['categorical_options']['plan'].index(default_data['plan']) if default_data['plan'] in metadata['categorical_options']['plan'] else 1)
            tenure_months = st.slider("Tenure (Months with Nile Connect)", 1, 72, int(default_data['tenure_months']))
        with c_a2:
            governorate = st.selectbox("Governorate", metadata['categorical_options']['governorate'],
                                       index=metadata['categorical_options']['governorate'].index(default_data['governorate']) if default_data['governorate'] in metadata['categorical_options']['governorate'] else 0)
            payment_method = st.selectbox("Payment Method", metadata['categorical_options']['payment_method'],
                                          index=metadata['categorical_options']['payment_method'].index(default_data['payment_method']) if default_data['payment_method'] in metadata['categorical_options']['payment_method'] else 0)
            has_home_internet = st.selectbox("Home Internet Subscriber?", ["Yes", "No"],
                                             index=0 if default_data['has_home_internet'] == 'Yes' else 1)

        st.markdown("##### Friction & Usage Indicators")
        c_u1, c_u2 = st.columns(2)
        with c_u1:
            support_calls = st.slider("Support Calls Logged", 0, 10, int(default_data['support_calls']))
            late_payments = st.slider("Late Payments Count", 0, 8, int(default_data['late_payments']))
            monthly_bill = st.number_input("Current Monthly Bill (EGP)", 50.0, 1500.0, float(default_data['monthly_bill_egp']), step=25.0)
        with c_u2:
            data_usage = st.number_input("Monthly Data Usage (GB)", 0.0, 500.0, float(default_data['data_usage_gb']), step=5.0)
            voice_mins = st.number_input("Monthly Voice Minutes", 0.0, 3000.0, float(default_data['voice_minutes']), step=50.0)
            num_services = st.slider("Number of Active Services", 1, 8, int(default_data['num_services']))

        age = int(default_data.get('age', 35))
        gender = str(default_data.get('gender', 'Male'))
        device_type = str(default_data.get('device_type', 'Android'))
        sms_count = int(default_data.get('sms_count', 30))

    current_customer_df = pd.DataFrame([{
        'age': age, 'gender': gender, 'governorate': governorate, 'tenure_months': tenure_months,
        'contract_type': contract_type, 'plan': plan, 'payment_method': payment_method,
        'device_type': device_type, 'has_home_internet': has_home_internet,
        'data_usage_gb': data_usage, 'voice_minutes': voice_mins, 'sms_count': sms_count,
        'num_services': num_services, 'support_calls': support_calls,
        'late_payments': late_payments, 'monthly_bill_egp': monthly_bill
    }])

    with col_results:
        st.markdown("#### 🔍 Real-Time Model Diagnosis")
        churn_prob = float(active_churn_model.predict_proba(current_customer_df)[0, 1])
        expected_bill = float(bill_reg.predict(current_customer_df.drop(columns=['monthly_bill_egp']))[0])
        bill_diff = monthly_bill - expected_bill

        if churn_prob >= 0.60:
            risk_badge = '<span class="badge-danger">🚨 CRITICAL CHURN RISK</span>'
        elif churn_prob >= 0.30:
            risk_badge = '<span class="badge-warning">⚠️ MODERATE RISK</span>'
        else:
            risk_badge = '<span class="badge-success">✅ HEALTHY RETENTION</span>'

        st.markdown(f"""
        <div class="metric-card" style="border-left: 6px solid {'#E53E3E' if churn_prob>=0.6 else '#DD6B20' if churn_prob>=0.3 else '#38A169'};">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div class="metric-title">Defection Probability (Churn Score)</div>
                <div>{risk_badge}</div>
            </div>
            <div class="metric-val" style="font-size: 38px;">{churn_prob*100:.1f}%</div>
            <div class="metric-desc">Engine: <b>{model_choice.split('(')[0]}</b> | Persona: <span class="badge-persona">{detected_persona}</span></div>
        </div>
        """, unsafe_allow_html=True)
        st.progress(churn_prob)

        r_col1, r_col2 = st.columns(2)
        with r_col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Customer Lifetime at Risk</div>
                <div class="metric-val">{'1,500 EGP' if churn_prob>=0.5 else '0 EGP'}</div>
                <div class="metric-desc">Potential revenue lost if defection occurs</div>
            </div>
            """, unsafe_allow_html=True)
        with r_col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Expected Monthly Bill</div>
                <div class="metric-val">{expected_bill:.1f} EGP</div>
                <div class="metric-desc">{'⚠️ Overpaying by +' + f'{bill_diff:.1f} EGP (Bill Shock)' if bill_diff > 40 else 'Fair Bill Alignment'}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("##### 📌 Primary Risk Factors Identified:")
        risk_factors = []
        if contract_type == 'Monthly':
            risk_factors.append("• **Month-to-Month Contract:** No long-term lock-in (highest churn probability group).")
        if support_calls >= 3:
            risk_factors.append(f"• **High Customer Friction:** {support_calls} support calls logged (exceeds 3-call churn threshold).")
        if late_payments >= 2:
            risk_factors.append(f"• **Billing Delinquency:** {late_payments} late payment cycles indicating payment fatigue.")
        if tenure_months <= 6:
            risk_factors.append("• **Early Onboarding Vulnerability:** Customer has been with Nile Connect under 6 months.")
        if bill_diff > 50:
            risk_factors.append(f"• **Bill Shock:** Paying {bill_diff:.0f} EGP above model's fair expected price.")

        if not risk_factors:
            st.success("No critical friction points detected. Subscriber exhibits healthy engagement.")
        else:
            for rf in risk_factors:
                st.write(rf)

# ==============================================================================
# TAB 3: SMART BUNDLE RECOMMENDER
# ==============================================================================
with tab_recommender:
    st.subheader("Market Basket Cross-Sell & Next-Best-Offer Engine")
    st.caption("Empowered by Apriori Association Rules & Item-Item Cosine Similarity across 4,500 transaction baskets.")

    rec_c1, rec_c2 = st.columns([1, 1.2])
    top_rec_service = "Router_Upgrade"

    with rec_c1:
        st.markdown("#### 📦 Select Active or Inquired Services")
        selected_services = st.multiselect(
            "Which services does the customer currently hold or intend to buy?",
            rec_bundle['all_services'],
            default=['Home_Internet']
        )

        st.markdown("##### Top Strategic Bundles from Capstone Brief:")
        st.markdown("""
        1. **Nile Global Traveler Pass:** `Intl_Calling` + `Roaming_Pack` *(Lift = 8.96x)*
        2. **Smart Home Ultra Connect:** `Home_Internet` + `Router_Upgrade` *(Lift = 2.41x)*
        3. **Total Device Shield:** `Device_Installment` + `Antivirus` *(Lift = 5.97x)*
        """)

    with rec_c2:
        st.markdown("#### 🎯 Next-Best-Offer Recommendations")
        if not selected_services:
            st.warning("Please select at least one service on the left to generate recommendations.")
        else:
            sim_df = rec_bundle['similarity_df']
            combined_affinity = sim_df[selected_services].mean(axis=1).drop(selected_services, errors='ignore').sort_values(ascending=False)
            if len(combined_affinity) > 0:
                top_rec_service = combined_affinity.index[0]

            st.markdown(f"**Top Recommended Services based on {', '.join(selected_services)}:**")
            for rank, (svc, score) in enumerate(combined_affinity.head(3).items(), 1):
                st.markdown(f"""
                <div class="metric-card" style="margin-bottom: 8px;">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <span style="font-size: 16px; font-weight: 700; color: #1A365D;">#{rank} Recommend: {svc}</span>
                        <span class="badge-success">Affinity Score: {score:.3f}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("##### 📜 Matching Mined Association Rules:")
            rules_df = rec_bundle['rules_df']
            matched_rules = []
            for _, r in rules_df.iterrows():
                if set(r['antecedents_list']).issubset(set(selected_services)):
                    matched_rules.append(r)
                    if len(matched_rules) >= 2:
                        break
            if matched_rules:
                for mr in matched_rules:
                    st.info(f"**Rule:** `{' + '.join(mr['antecedents_list'])}` → `{' + '.join(mr['consequents_list'])}` | "
                            f"**Confidence:** {mr['confidence']*100:.1f}% | **Lift:** {mr['lift']:.2f}x")
            else:
                st.caption("No direct multi-item rule triggered; recommendations served via Cosine Affinity matrix.")

    # AI Personalized Bundle Offer Generator (Based on Cosine Similarity + Customer Profile)
    if selected_services:
        st.markdown("---")
        st.markdown("#### ✉️ تجهيز رسالة العرض المخصصة للعميل (AI Offer Generator via Cosine Similarity)")
        st.caption(f"العميل الحالي: `{selected_id}` | الشريحة: `{detected_persona}` | الخدمات المرشحة: `{', '.join(combined_affinity.head(2).index.tolist())}`")

        if st.button("✨ جهّز رسالة العرض بالـ AI عشان تتبعت", type="primary"):
            bundle_ctx = {
                "customer_id": selected_id,
                "governorate": governorate,
                "contract_type": contract_type,
                "plan": plan,
                "persona": detected_persona,
            }
            top_recs = list(combined_affinity.head(2).items())
            with st.spinner("🤖 الموديل بيصمم عرض مخصص بناءً على تشابه الخدمات (Cosine Similarity) وبيدققه بـ Pydantic..."):
                try:
                    offer_res = generate_bundle_offer_message(
                        customer_ctx=bundle_ctx,
                        current_services=selected_services,
                        top_recommendations=top_recs,
                        model_id=llm_choice,
                    )
                    st.session_state["last_bundle_offer"] = offer_res
                    st.session_state["bundle_sms_editor"] = offer_res.sms_offer_message
                    st.success("✅ تم توليد العرض والتحقق منه بـ Pydantic وتسجيله في Langfuse!")
                except Exception as e:
                    st.error(f"Error generating bundle offer: {e}")

        if "last_bundle_offer" in st.session_state:
            off = st.session_state["last_bundle_offer"]
            o1, o2 = st.columns([1.4, 0.6])
            o1.info(f"**🎁 اسم العرض:** {off.bundle_title}\n\n**💡 القيمة للعميل:** {off.value_proposition}")
            o2.metric("الخصم المعتمد (Capped ≤25%)", f"{off.discount_pct:.0f}%")
            final_offer_sms = st.text_area(
                "📱 رسالة الـ SMS الجاهزة للإرسال (قابلة للتعديل):",
                height=100,
                key="bundle_sms_editor"
            )
            if st.button("🚀 اعتماد وإرسال العرض للعميل الآن", key="send_bundle_sms_btn"):
                st.toast(f"تم إرسال عرض '{off.bundle_title}' للعميل {selected_id} بنجاح!", icon="✉️")

# ==============================================================================
# TAB 4: AI RETENTION COPILOT (GROQ + LANGFUSE LIVE STREAMING)
# ==============================================================================
with tab_copilot:
    st.subheader("Autonomous AI Retention Copilot · Powered by Groq & Langfuse")
    st.caption(f"Active Engine: `{llm_choice}` | Real-time streaming with Complaint Triage & Human-in-the-Loop CRM Dispatch.")

    cp_left, cp_right = st.columns([1, 1.25])

    with cp_left:
        st.markdown("#### 📋 Target Customer & Complaint Input")
        st.markdown(f"""
        - **Subscriber:** `{selected_id}` ({gender}, {age} yrs, {governorate})
        - **Contract:** {contract_type} | **Plan:** {plan} | **Tenure:** {tenure_months}m
        - **Bill:** {monthly_bill:.1f} EGP (Fair: {expected_bill:.1f} EGP)
        - **Support Calls:** {support_calls} | **Late Payments:** {late_payments}
        - **Defection Risk:** **{churn_prob*100:.1f}%** | **Persona:** `{detected_persona}`
        - **Top Bundle Match:** `{top_rec_service}`
        """)

        complaint_text = st.text_area(
            "🎧 Live Customer Complaint / Call Note (Protected by Llama Prompt Guard 2):",
            placeholder="مثال: العميل متعصب جداً بسبب بطء الإنترنت بالليل وتقطيع الألعاب وهيلغي الخط بكرة...",
            height=90
        )
        output_mode = st.radio(
            "Response Mode:",
            ["Structured Pydantic Playbook (JSON Guarded)", "Live Streaming Narrative"],
            horizontal=True
        )
        target_lang = st.radio("Output Language (Streaming):", ["Arabic", "English"], horizontal=True)
        generate_btn = st.button("🚀 Generate AI Retention Playbook (Groq + Guard)", type="primary", use_container_width=True)

    with cp_right:
        st.markdown("#### 💬 AI Copilot Output & Security Guardrails")

        customer_ctx = {
            "customer_id": selected_id,
            "governorate": governorate,
            "contract_type": contract_type,
            "plan": plan,
            "tenure_months": tenure_months,
            "monthly_bill_egp": monthly_bill,
            "expected_bill": expected_bill,
            "support_calls": support_calls,
            "late_payments": late_payments,
            "churn_prob": churn_prob,
            "persona": detected_persona,
            "recommended_bundle": top_rec_service,
        }

        if generate_btn:
            try:
                if output_mode.startswith("Structured"):
                    with st.spinner("🛡️ Running Llama Prompt Guard 2 & Validating Pydantic Schema..."):
                        guard, playbook = generate_structured_retention_playbook(
                            customer_ctx=customer_ctx,
                            complaint_text=complaint_text,
                            model_id=llm_choice
                        )
                    if not guard.is_safe:
                        st.error(f"🚫 {guard.blocked_reason}")
                    elif playbook is not None:
                        st.success(f"🛡️ Prompt Guard: Safe (Injection Score: {guard.injection_score*100:.2f}%) | ✅ Pydantic Validated & Logged to Langfuse!")
                        g1, g2, g3 = st.columns(3)
                        g1.metric("Customer Sentiment", playbook.sentiment)
                        g2.metric("Urgency Level", f"{playbook.urgency_level} / 5")
                        g3.metric("Max Capped Discount", f"{playbook.recommended_discount_pct:.0f}%")
                        st.markdown(f"**🔍 Root Cause:** {playbook.root_cause}")
                        st.markdown(f"**🎧 Agent Talking Track:** {playbook.agent_talking_track}")
                        st.markdown(f"**📌 CRM Next Action:** `{playbook.crm_next_action}`")
                        st.session_state["last_copilot_output"] = playbook.sms_message
                        st.session_state["copilot_sms_editor"] = playbook.sms_message
                else:
                    stream_gen = stream_retention_copilot(
                        customer_ctx=customer_ctx,
                        complaint_text=complaint_text,
                        model_id=llm_choice,
                        lang=target_lang
                    )
                    full_output = st.write_stream(stream_gen)
                    st.session_state["last_copilot_output"] = full_output
                    st.session_state["copilot_sms_editor"] = full_output
                    st.success("✅ Streamed & Logged to Langfuse Cloud!")
            except Exception as e:
                st.error(f"AI Copilot / Validation Error: {e}")

        if "last_copilot_output" in st.session_state:
            st.markdown("---")
            st.markdown("##### ✍️ Human-in-the-Loop CRM Approval")
            if "copilot_sms_editor" not in st.session_state:
                st.session_state["copilot_sms_editor"] = st.session_state["last_copilot_output"]
            edited_msg = st.text_area("Review & Edit Final Message Before Dispatch:", height=120, key="copilot_sms_editor")
            if st.button("Approve & Send to CRM ✅"):
                st.toast(f"Retention campaign approved & queued for {selected_id}!", icon="🚀")
        else:
            st.info("👈 Click **'Generate AI Retention Playbook'** to run Prompt Guard + Pydantic/Streaming intelligence.")

# ==============================================================================
# TAB 5: CEO DATA CHAT (TEXT-TO-PANDAS) & BATCH SCORING
# ==============================================================================
with tab_ceo:
    st.subheader("💬 CEO Data Chat (Text-to-Pandas) & Batch CSV Scoring")
    st.caption("Ask natural language questions directly against Nile Connect's 3,000-customer database, or score new customer files in bulk.")

    ceo_col1, ceo_col2 = st.columns([1.1, 1])

    with ceo_col1:
        st.markdown("#### 🧠 Chat with Your Customer Data (Text-to-Pandas)")
        preset_q = st.selectbox(
            "Quick Example Questions (or type your own below):",
            [
                "-- اختر سؤالاً جاهزاً أو اكتب سؤالك بالأسفل --",
                "كم عميل في القاهرة عقدهم Monthly وفاتورتهم أعلى من 400 جنيه؟",
                "ما هي المحافظة التي لديها أعلى متوسط لشكاوى الدعم الفني؟",
                "قارن معدل التسرب (churn) بين أصحاب العقود الشهرية والسنوية"
            ]
        )
        custom_q = st.text_input("اسأل سؤالاً عن البيانات بالعربية أو الإنجليزية:", value="" if preset_q.startswith("--") else preset_q)
        if st.button("🔍 Execute Query & Explain", type="primary"):
            if custom_q.strip():
                with st.spinner("🛡️ Checking Prompt Guard & querying database..."):
                    try:
                        ceo_res = run_text_to_pandas_ceo(custom_q, df_customers, model_id=llm_choice)
                        if not ceo_res.is_safe:
                            st.error(ceo_res.executive_answer)
                        else:
                            st.caption(f"🛡️ Prompt Guard: Safe (Injection Score: {ceo_res.injection_score*100:.2f}%)")
                            st.markdown("**1. Generated Pandas Query:**")
                            st.code(ceo_res.pandas_expression, language="python")
                            st.markdown("**2. Exact Database Result:**")
                            st.info(f"**Result:**\n```\n{ceo_res.raw_result}\n```")
                            st.markdown("**3. Executive Summary:**")
                            st.success(ceo_res.executive_answer)
                    except Exception as e:
                        st.error(f"Query Error: {e}")
            else:
                st.warning("Please enter or select a question.")

    with ceo_col2:
        st.markdown("#### 📂 Batch CSV Scoring & Automated CEO Memo")
        uploaded_file = st.file_uploader("Upload New Customer Cohort CSV (Optional):", type=["csv"])
        use_demo_batch = st.button("⚡ Run Demo Batch on 200 Customers")

        batch_df = None
        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)
        elif use_demo_batch:
            batch_df = df_customers.sample(200, random_state=42).copy()

        if batch_df is not None:
            req_cols = [
                'age', 'gender', 'governorate', 'tenure_months', 'contract_type', 'plan',
                'payment_method', 'device_type', 'has_home_internet', 'data_usage_gb',
                'voice_minutes', 'sms_count', 'num_services', 'support_calls',
                'late_payments', 'monthly_bill_egp'
            ]
            missing = [c for c in req_cols if c not in batch_df.columns]
            if missing:
                st.error(f"Missing required columns: {missing}")
            else:
                probs = active_churn_model.predict_proba(batch_df[req_cols])[:, 1]
                batch_df['Churn_Probability_%'] = (probs * 100).round(1)
                high_risk_df = batch_df[batch_df['Churn_Probability_%'] >= 60].sort_values(by='Churn_Probability_%', ascending=False)

                stats = {
                    "total_customers": len(batch_df),
                    "high_risk_count": len(high_risk_df),
                    "high_risk_pct": (len(high_risk_df) / len(batch_df)) * 100 if len(batch_df) > 0 else 0,
                    "financial_exposure_egp": len(high_risk_df) * 1500,
                    "top_gov": high_risk_df['governorate'].mode()[0] if len(high_risk_df) > 0 else "N/A",
                    "top_contract": high_risk_df['contract_type'].mode()[0] if len(high_risk_df) > 0 else "N/A",
                }
                st.metric("High-Risk Customers Flagged (>=60%)", f"{stats['high_risk_count']} / {stats['total_customers']}", f"{stats['financial_exposure_egp']:,.0f} EGP at risk", delta_color="inverse")
                st.dataframe(high_risk_df[['customer_id', 'governorate', 'contract_type', 'monthly_bill_egp', 'support_calls', 'Churn_Probability_%']].head(10) if 'customer_id' in high_risk_df.columns else high_risk_df.head(10))

                st.markdown("##### 📝 Automated Executive Memo (Groq Streaming):")
                st.write_stream(stream_batch_ceo_memo(stats, model_id=llm_choice))
