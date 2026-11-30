import nbformat
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell

nb = new_notebook()

nb.cells.append(new_markdown_cell("""# Nile Connect - Arabic Telecom Retention Copilot (LoRA Fine-Tuning on Colab)
**Base Model:** `Qwen/Qwen2.5-1.5B-Instruct`  
**Dataset:** `nile_connect_arabic_train.jsonl` (253 grounded Arabic examples from Nile Connect ML models)  
**Hardware:** Google Colab Free T4 GPU (16GB VRAM)  

### خطوات التشغيل على Google Colab:
1. تأكد من تفعيل **GPU (T4)** من `Runtime -> Change runtime type -> T4 GPU`.
2. ارفع ملف `nile_connect_arabic_train.jsonl` إلى ملفات Colab (في المسار الرئيسي `/content/`).
3. شغّل الخلايا بالترتيب.
"""))

nb.cells.append(new_code_cell("""# 1. تثبيت المكتبات المطلوبة على Colab
!pip install -q -U transformers datasets accelerate peft trl bitsandbytes
"""))

nb.cells.append(new_code_cell("""# 2. التحقق من الـ GPU وتحميل البيانات
import torch
from datasets import load_dataset

print("CUDA Available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

dataset = load_dataset("json", data_files="nile_connect_arabic_train.jsonl", split="train")
print(f"Loaded {len(dataset)} Arabic training examples.")
print("Sample:", dataset[0]["messages"])
"""))

nb.cells.append(new_code_cell("""# 3. تحميل الموديل الأساسي وتجهيز إعدادات QLoRA
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig

model_name = "Qwen/Qwen2.5-1.5B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto"
)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
print("Model & LoRA config ready!")
"""))

nb.cells.append(new_code_cell("""# 4. التدريب باستخدام SFTTrainer (يستغرق ~3 إلى 5 دقائق على T4)
from trl import SFTTrainer, SFTConfig

training_args = SFTConfig(
    output_dir="./nile_connect_qwen_arabic_lora",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=4,
    logging_steps=10,
    fp16=True,
    save_strategy="epoch",
    report_to="none",
    max_length=512
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    peft_config=lora_config,
    processing_class=tokenizer
)

trainer.train()
"""))

nb.cells.append(new_code_cell("""# 5. حفظ الـ LoRA Adapter ودمجه واختباره بالـ Streaming!
save_path = "./nile_connect_arabic_adapter"
trainer.model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)
print(f"Adapter saved to {save_path}")

# اختبار سريع بالـ Streaming على سؤال مصري!
from transformers import TextStreamer

system_prompt = (
    "أنت المساعد الذكي لشركة الاتصالات المصرية 'Nile Connect'. "
    "مهمتك مساعدة فريق خدمة العملاء والتسويق باللغة العربية فقط (العامية المصرية الراقية في رسائل العملاء، والعربية الواضحة في التقارير). "
    "التزم التزاماً تاماً بالأرقام والبيانات المعطاة ولا تخترع أي أرقام أو عروض إضافية، ولا تذكر مصطلحات تقنية مثل (نسبة تسرب أو Churn) للعميل مباشرة."
)

test_prompt = (
    "اكتب رسالة SMS قصيرة وجذابة بالعامية المصرية لعميل في شريحة (محبي الألعاب والستريمنج الليلي) "
    "فاتورته 480 جنيه وعقده (عقد شهري)، وعدد شكاواه 4. "
    "قدّم له العرض ده: باقة Nile Night Rush الليلية (إنترنت فائق السرعة غير محدود من 12 منتصف الليل لـ 8 صباحاً + خصم 30% على راوتر WiFi-6)."
)

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": test_prompt}
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer([text], return_tensors="pt").to(model.device)

streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
print("\\n--- رد الموديل بعد الـ Fine-Tuning (Streaming) ---")
model.generate(**inputs, max_new_tokens=200, temperature=0.4, do_sample=True, streamer=streamer)
"""))

nbformat.write(nb, 'LLM_model/Colab_LoRA_Arabic_Finetune.ipynb')
print("Created LLM_model/Colab_LoRA_Arabic_Finetune.ipynb successfully!")
