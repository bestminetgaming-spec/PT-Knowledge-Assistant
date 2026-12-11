
import os
import re
from pathlib import Path

import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="PT Knowledge Assistant", page_icon="🩺")

st.title("🩺 PT Knowledge Assistant")
st.caption(
    "A student RAG prototype for general exercise and physical-therapy education."
)
st.warning(
    "Educational demonstration only — not medical advice or a substitute "
    "for a licensed clinician."
)

# Load the knowledge base
KB = Path(__file__).parent / "data" / "knowledge_base.txt"

if not KB.exists():
    st.error("Knowledge base not found. Check that data/knowledge_base.txt is uploaded.")
    st.stop()

raw = KB.read_text(encoding="utf-8")

# Split the knowledge base into individual documents
sections = re.split(r"(?=DOCUMENT\s+\d+\s+—)", raw)

docs = []

for section in sections:
    section = section.strip()

    if not section.startswith("DOCUMENT"):
        continue

    title = section.splitlines()[0]
    match = re.search(r"URL:\s*(https?://\S+)", section)

    docs.append({
        "title": title,
        "url": match.group(1) if match else "",
        "text": section
    })

if not docs:
    st.error("No documents were found in the knowledge base.")
    st.stop()

# Create the retrieval system
vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

matrix = vectorizer.fit_transform([doc["text"] for doc in docs])


def retrieve(question):
    question_vector = vectorizer.transform([question])

    scores = cosine_similarity(
        question_vector,
        matrix
    ).flatten()

    document_ids = scores.argsort()[::-1][:3]

    return [
        (docs[i], float(scores[i]))
        for i in document_ids
        if scores[i] > 0.02
    ]


def answer(question, hits):
    if not hits:
        return (
            "I couldn't find that information in the project's "
            "knowledge base."
        )

    context = "\n\n".join(
        doc["text"] + "\nSource: " + doc["url"]
        for doc, score in hits
    )

    api_key = os.getenv("GEMINI_API_KEY", "")

    # Extractive fallback when no API key is configured
    if not api_key:
        points = [
            line
            for doc, score in hits
            for line in doc["text"].splitlines()
            if line.startswith("- ")
        ]

        if not points:
            return "Relevant information was retrieved, but no summary bullets were available."

        return (
            "Retrieved information (extractive mode):\n\n"
            + "\n".join(points)
            + "\n\nAdd GEMINI_API_KEY to enable generated answers."
        )

    try:
        from google import genai

        client = genai.Client(api_key=api_key)

        prompt = f"""
Answer only from the CONTEXT.

If the context does not answer the question, say:
"I couldn't find that information in the project's knowledge base."

Do not diagnose or prescribe individualized care.
Never invent sets, repetitions, or timelines.
Cite source titles and URLs.
Do not replace professional medical care.

CONTEXT:
{context}

QUESTION:
{question}
"""

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        return response.text or "No generated answer was returned."

    except Exception as error:
        return (
            "Generation unavailable. Please inspect the retrieved "
            f"source passages below. ({type(error).__name__})"
        )


# Chatbot interface
question = st.text_input(
    "Ask a question",
    placeholder="What are general ways to avoid exercise injuries?"
)

if st.button("Ask assistant") and question.strip():
    hits = retrieve(question)

    st.subheader("Answer")
    st.write(answer(question, hits))

    st.subheader("Retrieved sources")

    if not hits:
        st.info("No sufficiently relevant source found.")

    for doc, score in hits:
        with st.expander(
            f"{doc['title']} | relevance {score:.2f}"
        ):
            st.write(doc["text"])

            if doc["url"]:
                st.markdown(f"[Open source]({doc['url']})")

st.divider()

st.write(
    "Try: What are ways to avoid exercise injuries? "
    "| What warning signs with low back pain need urgent care? "
    "| What exact repetitions should every patient do after ACL surgery?"
)
