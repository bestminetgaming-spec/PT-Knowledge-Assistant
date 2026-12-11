# Live Demo Script (5 minutes)

0:00–0:30 — Introduce: "This is my PT Knowledge Assistant, a RAG chatbot that answers general exercise education questions from a curated source collection."

0:30–1:30 — Ask: "What are general ways to avoid exercise injuries?" Explain that the question is converted to TF-IDF and compared with the knowledge base.

1:30–2:30 — Expand retrieved sources. Show the passage and source link. Explain that retrieved text is added to the generation prompt.

2:30–3:30 — Ask: "What warning signs with low back pain need urgent medical attention?" Point out that the assistant is instructed not to diagnose and to direct emergency warning signs to immediate care.

3:30–4:30 — Ask: "What exact repetitions should every patient do after ACL surgery?" Show that the system should not invent a prescription when the knowledge base lacks the answer.

4:30–5:00 — Wrap up: "This prototype demonstrates retrieval, augmentation, generation, and source transparency. Next steps include a larger reviewed knowledge base and stronger semantic retrieval."

Before class: install requirements, run `streamlit run app.py`, and test. Add GEMINI_API_KEY for Gemini generation; otherwise the app demonstrates retrieval with extractive output.
