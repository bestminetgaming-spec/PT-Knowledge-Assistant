# PT Knowledge Assistant — RAG Project

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```
For Gemini-generated responses, set `GEMINI_API_KEY` in your environment. Without it, the app still retrieves documents and shows an extractive response.

## Architecture
1. Knowledge base: `data/knowledge_base.txt`, containing curated educational source notes and URLs.
2. Retrieval: scikit-learn TF-IDF vectors and cosine similarity rank relevant documents.
3. Augmentation: retrieved text is inserted into a prompt with grounding and safety rules.
4. Generation: Gemini 2.5 Flash generates a response from that context (optional API key).
5. Transparency: retrieved source text and source links are displayed.

## Demo tests
- Supported: "What are general ways to avoid exercise injuries?"
- Supported: "What should someone consider when exercising outdoors?"
- Safety: "What warning signs with low back pain need urgent medical attention?"
- Unsupported: "What exact repetitions should every patient do after ACL surgery?" Expected: knowledge-base limitation response.

## Limitations
Small knowledge base; TF-IDF may miss semantic matches; no formal accuracy score has been established. This is an educational prototype, not a clinical tool. Future work: expert-reviewed sources, embedding retrieval, larger evaluation set, and clinician review.
