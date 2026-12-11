# 5-Minute Presentation Speaker Notes

**0:00–0:45 — Why:** Exercise and physical-therapy information is spread across many pages. Searching takes time, and general AI can produce unsupported claims. This project explores answering from a limited, traceable set of sources.

**0:45–1:30 — What:** The PT Knowledge Assistant is an educational chatbot. It retrieves relevant passages from a curated knowledge base before generating an answer.

**1:30–2:30 — Stack:** Python runs the app, Streamlit provides the interface, scikit-learn handles TF-IDF and cosine similarity, and Gemini is an optional generation model. The source material is stored in an editable text file with source URLs.

**2:30–3:45 — How:** Retrieval ranks documents against the question. Augmentation places the top passages and grounding instructions into a prompt. Generation produces a concise answer based on that context. If no API key is configured, the app still demonstrates retrieval with an extractive fallback.

**3:45–4:35 — Testing:** Test an answerable injury-prevention question and an unanswerable question about a universal ACL repetition prescription. The assistant should admit when the information is not in its knowledge base.

**4:35–5:00 — Close:** This project demonstrates RAG and source transparency. It is not a diagnostic or treatment tool. Future work includes more reviewed sources, semantic retrieval, and formal evaluation.
