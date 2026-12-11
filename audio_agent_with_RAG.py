import streamlit as st  # application layer
from openai import OpenAI  # OpenAI-compatible SDK for OpenRouter ASR, Embeddings, and LLM calls
from gtts import gTTS  # TTS service
import os  # operating-system access (used here to read the API key)
import time  # module with timing functions for latency measurements
import hashlib  # audio & document fingerprinting
import numpy as np  # lightweight vector similarity math
from pypdf import PdfReader  # PDF text extraction (pip install pypdf numpy)

# This project implements a chained voice-RAG pipeline:
# documents -> chunk & embed -> audio input -> ASR -> vector retrieval -> LLM -> TTS.


# 1. SETUP: Configuration & API Keys
st.set_page_config(page_title="Chained Audio RAG Bot 2026", layout="wide")

api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    st.error("OPENROUTER_API_KEY is not set. Set it in your environment and restart the app.")
    st.stop()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
)

st.title("🎙️ Conversational Audio RAG Bot")
st.caption("Architecture: Chained Pipeline (Whisper + OpenRouter Embeddings RAG + GPT-6 Luna + gTTS)")


# --- RAG HELPER FUNCTIONS ---
def extract_text(uploaded_file) -> str:
    """Extract raw text from PDF, TXT, or Markdown uploads."""
    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return uploaded_file.getvalue().decode("utf-8", errors="ignore")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping character chunks for retrieval."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def get_embeddings(texts: list[str], model: str = "openai/text-embedding-3-small") -> np.ndarray:
    """Fetch normalized embeddings via OpenRouter for fast cosine similarity."""
    response = client.embeddings.create(model=model, input=texts)
    vectors = np.array([item.embedding for item in response.data], dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-10, None)


def retrieve_context(query: str, index: dict, top_k: int = 3) -> list[tuple[str, float, str]]:
    """Return top-k (chunk_text, similarity_score, source_name) tuples."""
    if not index or len(index["chunks"]) == 0:
        return []
    query_vec = get_embeddings([query])[0]
    scores = index["embeddings"] @ query_vec
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [
        (index["chunks"][i], float(scores[i]), index["sources"][i])
        for i in top_indices
    ]


# Initialize RAG state
if "rag_index" not in st.session_state:
    st.session_state.rag_index = {"chunks": [], "sources": [], "embeddings": None}
if "indexed_files_hash" not in st.session_state:
    st.session_state.indexed_files_hash = None


# 2. SIDEBAR: SYSTEM & RAG CONFIGURATION
with st.sidebar:
    st.header("⚙️ System Configuration")

    reasoning_effort = st.select_slider(
        "Reasoning Effort",
        options=["low", "medium", "high"],
        value="low",
        help="""
Controls how much internal reasoning the model does before it answers.

- **low:** Fastest and cheapest. Good for short, conversational replies.
- **medium:** More deliberate answers with moderate extra latency.
- **high:** Most thorough reasoning, but noticeably slower and more expensive.

Higher effort adds latency to this voice pipeline, and does **not**
guarantee that an answer is grounded or factually correct.
""",
    )

    st.divider()
    st.header("📚 Knowledge Base (RAG)")
    uploaded_files = st.file_uploader(
        "Upload reference documents",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    top_k = st.slider("Retrieved Chunks (Top-K)", min_value=1, max_value=5, value=3)

    if uploaded_files:
        # Fingerprint the uploaded file set so we only re-embed when files change
        files_fingerprint = hashlib.sha256(
            b"".join(f.name.encode() + f.getvalue() for f in uploaded_files)
        ).hexdigest()

        if files_fingerprint != st.session_state.indexed_files_hash:
            with st.spinner("Indexing documents into vector store..."):
                all_chunks, all_sources = [], []
                for f in uploaded_files:
                    raw_text = extract_text(f)
                    file_chunks = chunk_text(raw_text)
                    all_chunks.extend(file_chunks)
                    all_sources.extend([f.name] * len(file_chunks))

                if all_chunks:
                    embeddings = get_embeddings(all_chunks)
                    st.session_state.rag_index = {
                        "chunks": all_chunks,
                        "sources": all_sources,
                        "embeddings": embeddings,
                    }
                    st.session_state.indexed_files_hash = files_fingerprint
                    st.success(f"Indexed {len(all_chunks)} chunks from {len(uploaded_files)} file(s).")
        else:
            st.caption(f"✅ Ready: {len(st.session_state.rag_index['chunks'])} chunks indexed.")
    else:
        st.session_state.rag_index = {"chunks": [], "sources": [], "embeddings": None}
        st.session_state.indexed_files_hash = None


# 3. AUDIO INPUT: THE ASR STAGE
audio_value = st.audio_input(
    "Speak to the AI Assistant",
    key="audio_input",
)

if "last_processed_audio_hash" not in st.session_state:
    st.session_state.last_processed_audio_hash = None

if audio_value:
    audio_bytes = audio_value.getvalue()
    audio_hash = hashlib.sha256(audio_bytes).hexdigest()

    if audio_hash != st.session_state.last_processed_audio_hash:
        st.session_state.last_processed_audio_hash = audio_hash
        start_time = time.time()

        # A. ASR STAGE: WHISPER TRANSCRIPTION
        with st.status("👂 Listening and Transcribing...", expanded=True):
            with open("temp_input.wav", "wb") as audio_file:
                audio_file.write(audio_bytes)

            with open("temp_input.wav", "rb") as audio_file:
                transcript_response = client.audio.transcriptions.create(
                    model="openai/whisper-large-v3",
                    file=audio_file,
                )

            user_text = transcript_response.text
            st.write(f"**User said:** {user_text}")

        # B. RETRIEVAL STAGE: VECTOR SEARCH
        retrieved_docs = []
        if st.session_state.rag_index["chunks"]:
            with st.status("🔍 Searching Knowledge Base...", expanded=True):
                retrieved_docs = retrieve_context(
                    user_text, st.session_state.rag_index, top_k=top_k
                )
                for idx, (chunk, score, source) in enumerate(retrieved_docs, 1):
                    st.markdown(f"**Chunk {idx}** (`{source}`, score: `{score:.2f}`): {chunk[:200]}...")

        # Build context-aware system prompt
        if retrieved_docs:
            context_block = "\n\n---\n\n".join(
                f"[Source: {src}]\n{chunk}" for chunk, _, src in retrieved_docs
            )
            system_prompt = (
                "You are a professional voice assistant. Be concise and natural for speech. "
                "Answer the user's question using ONLY the provided reference context below. "
                "If the answer is not in the context, clearly say you don't have that information.\n\n"
                f"Reference Context:\n{context_block}"
            )
        else:
            system_prompt = "You are a professional voice assistant. Be concise."

        # C. LLM STAGE: GPT REASONING
        with st.status("🧠 Reasoning...", expanded=True):
            response = client.chat.completions.create(
                model="openai/gpt-6-luna",
                reasoning_effort=reasoning_effort,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_text,
                    },
                ],
            )

            ai_text = response.choices[0].message.content
            st.write(f"**AI Response:** {ai_text}")

        # D. TTS STAGE: gTTS VOCALIZATION
        with st.status("🗣️ Synthesizing Voice...", expanded=True):
            time_to_tts_start = round(time.time() - start_time, 2)

            tts = gTTS(
                text=ai_text,
                lang="en",
            )
            tts.save("ai_response.mp3")
            st.audio("ai_response.mp3", autoplay=True)

            st.divider()
            st.header("📊 Performance Metrics")
            st.metric("Time to TTS Start", f"{time_to_tts_start}s")

        # 4. Low latency warning
        if time_to_tts_start > 1.0:
            st.warning(
                "⚠️ This batch chained architecture is slower than a streaming "
                "or native realtime speech-to-speech implementation."
            )
