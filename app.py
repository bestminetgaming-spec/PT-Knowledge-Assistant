import os, re
from pathlib import Path
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="PT Knowledge Assistant", page_icon="🩺")
st.title("🩺 PT Knowledge Assistant")
st.caption("A student RAG prototype for general exercise and physical-therapy education.")
st.warning("Educational demonstration only — not medical advice or a substitute for a licensed clinician.")

KB = Path(__file__).parent / "data" / "knowledge_base.txt"
raw = KB.read_text(encoding="utf-8")
sections = [s.strip() for s in re.split(r"(?=DOCUMENT \\d+ —)", raw) if s.strip().startswith("DOCUMENT")]
docs = []
for s in sections:
    title = s.splitlines()[0]
    m = re.search(r"URL:\\s*(https?://\\S+)", s)
    docs.append({"title": title, "url": m.group(1) if m else "", "text": s})
vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1,2))
matrix = vectorizer.fit_transform([d["text"] for d in docs])

def retrieve(q):
    scores = cosine_similarity(vectorizer.transform([q]), matrix).flatten()
    ids = scores.argsort()[::-1][:3]
    return [(docs[i], float(scores[i])) for i in ids if scores[i] > 0.02]

def answer(q, hits):
    if not hits:
        return "I couldn't find that information in the project's knowledge base."
    context = "\\n\\n".join(d["text"] + "\\nSource: " + d["url"] for d, score in hits)
    key = os.getenv("GEMINI_API_KEY", "")
    if not key:
        points = [line for d,score in hits for line in d["text"].splitlines() if line.startswith("- ")]
        return "Retrieved information (extractive mode):\\n\\n" + "\\n".join(points) + "\\n\\nAdd GEMINI_API_KEY to enable generated answers."
    try:
        from google import genai
        client = genai.Client(api_key=key)
        prompt = f"""Answer only from the CONTEXT. If it does not answer the question, say exactly: I couldn't find that information in the project's knowledge base. Do not diagnose or prescribe individualized care. Never invent sets, reps, or timelines. Cite source title and URL. Emergency warning signs require immediate medical attention.
CONTEXT:
{context}
QUESTION: {q}"""
        return client.models.generate_content(model="gemini-2.5-flash", contents=prompt).text
    except Exception as e:
        return "Generation unavailable. Please inspect the retrieved source passages below. (" + type(e).__name__ + ")"

q = st.text_input("Ask a question", placeholder="What are general ways to avoid exercise injuries?")
if st.button("Ask assistant") and q.strip():
    hits = retrieve(q)
    st.subheader("Answer")
    st.write(answer(q, hits))
    st.subheader("Retrieved sources")
    if not hits: st.info("No sufficiently relevant source found.")
    for d,score in hits:
        with st.expander(f"{d['title']} | relevance {score:.2f}"):
            st.write(d["text"])
            st.markdown(f"[Open source]({d['url']})")
st.divider()
st.write("Try: What are ways to avoid exercise injuries? | What warning signs with low back pain need urgent care? | What exact repetitions should every patient do after ACL surgery?")
