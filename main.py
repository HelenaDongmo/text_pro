import easyocr
from pdf2image import convert_from_path
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import json
import numpy as np

# -----------------------------
# 1️⃣ Convert PDF page to image
# -----------------------------
pdf_path = r'C:\Users\Naomie\PycharmProjects\text_pro\DICTIONNAIRE_GHOMALA.pdf'
poppler_path = r"C:\Users\Naomie\Downloads\Release-25.07.0-0\poppler-25.07.0\Library\bin"

# Convert only page 2
pages = convert_from_path(
    pdf_path,
    dpi=300,
    first_page=2,
    last_page=2,
    poppler_path=poppler_path
)

# Convert PIL image to numpy array for EasyOCR
page_img = np.array(pages[0])

# -----------------------------
# 2️⃣ OCR with EasyOCR
# -----------------------------
reader = easyocr.Reader(['fr'], gpu=False)
ocr_results = reader.readtext(page_img, detail=0)  # detail=0 returns just the text
ocr_text = "\n".join(ocr_results)

print("🔹 OCR Extracted Text (preview):\n", ocr_text[:500], "...")

# -----------------------------
# 3️⃣ Local LLM parsing
# -----------------------------
model_name = "Nous-Hermes-Llama-2-7b"  # smaller model if RAM is limited
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", torch_dtype=torch.float16)

prompt = f"""
You are an expert linguist. Extract dictionary entries from the following text.
Each entry has these fields:
- French word
- Ghomala translation
- Part of speech (Noun, Verb, Adjective)
- French example sentence (if present)
- Ghomala example sentence (if present)

Return the result as a JSON array. If an example is missing, leave it as an empty string.

Text:
{ocr_text}
"""

# Tokenize safely
inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)

# Generate response from LLM
outputs = model.generate(**inputs, max_new_tokens=1000)
generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

# -----------------------------
# 4️⃣ Save JSON
# -----------------------------
try:
    entries = json.loads(generated_text)
    with open("page2_output.json", "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)
    print("✅ JSON saved to page2_output.json")
except Exception as e:
    print("⚠️ Could not parse JSON. LLM output:\n", generated_text)
    print(e)