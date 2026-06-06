"""Extract text from .docx using python-docx"""
import os, sys
from docx import Document

# Try the .docx version first
docx_path = r"C:\Users\29708\Desktop\毕业论文\历史版本\毕业论文_徐堉钦_25号版.docx"
out_path = r"C:\Users\29708\Desktop\simulation_v2\_thesis_text.txt"

doc = Document(docx_path)
lines = []
for para in doc.paragraphs:
    if para.text.strip():
        lines.append(para.text)

text = "\n".join(lines)
with open(out_path, "w", encoding="utf-8") as f:
    f.write(text)

chinese_chars = sum(1 for c in text if '一' <= c <= '鿿')
print(f"SUCCESS: {len(text)} chars, {chinese_chars} Chinese chars")
print(f"Saved to: {out_path}")
