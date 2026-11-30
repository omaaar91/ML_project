import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

model_name = "Qwen/Qwen2.5-0.5B-Instruct"
print(f"Device check -> CUDA available: {torch.cuda.is_available()}")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading {model_name} on {device}...")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)

system_prompt = (
    "You are an expert Telecom Customer Retention Copilot for 'Nile Connect' in Egypt. "
    "Be concise, practical, and persuasive. Use Egyptian Arabic when asked for Arabic, and clear English otherwise."
)

test_prompts = [
    (
        "Q1: Agent Brief (English)",
        "Customer C00045: Tenure 4 months, Monthly contract, 4 support calls, 2 late payments, "
        "Bill 480 EGP (expected 410 EGP), Churn Risk 90.7%, Persona: Night Gamers & Heavy Streamers. "
        "Write a 2-sentence talking track for the call center agent."
    ),
    (
        "Q2: Retention SMS (Egyptian Arabic)",
        "اكتب رسالة SMS قصيرة بالعامية المصرية لعميل في شريحة Night Gamers زعلان من بطء النت بالليل واحتمال يسيب الشركة، واعرض عليه باقة ألعاب ليلية مجانية وخصم 20% لو جدد سنوي."
    ),
    (
        "Q3: Bundle Cross-Sell",
        "Customer has Home_Internet and wants Intl_Calling. Based on our Apriori rules (Router_Upgrade Lift=2.41, Roaming_Pack Lift=8.96), "
        "suggest the best bundle in 2 short bullet points."
    )
]

for title, prompt in test_prompts:
    print(f"\n==================== {title} ====================")
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    t0 = time.perf_counter()
    out_ids = model.generate(**inputs, max_new_tokens=180, do_sample=True, temperature=0.7)
    elapsed = time.perf_counter() - t0
    
    gen_ids = out_ids[0][len(inputs.input_ids[0]):]
    resp = tokenizer.decode(gen_ids, skip_special_tokens=True)
    print(f"[Time: {elapsed:.2f}s | Tokens: {len(gen_ids)} | Speed: {len(gen_ids)/elapsed:.1f} tok/s]")
    print(resp)
