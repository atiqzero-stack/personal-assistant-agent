"""External-service adapters for the chained audio assistant.

This module owns all calls to OpenRouter/OpenAI and gTTS.  Keeping provider-specific
code here means the pipeline can be tested or swapped for another ASR, LLM, or TTS
provider without changing the Streamlit UI.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from gtts import gTTS
from openai import OpenAI
import numpy as np


class OpenRouterVoiceServices:
    """Small service adapter for ASR and chat completions through OpenRouter."""

    ASR_MODEL = "openai/whisper-large-v3"
    CHAT_MODEL = "openai/gpt-6-luna"
    EMBEDDING_MODEL = "openai/text-embedding-3-small"
    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(self, api_key: str) -> None:
        """Create one OpenAI-compatible client for all OpenRouter API calls."""
        self._client = OpenAI(
            base_url=self.BASE_URL,
            api_key=api_key,
        )

    def transcribe(self, audio_bytes: bytes) -> str:
        """Convert browser audio bytes into text using Whisper through OpenRouter.

        The OpenAI audio API accepts a binary file object, so write the recording to
        a temporary WAV file rather than changing or decoding the original bytes.
        """
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_file.write(audio_bytes)
            temp_path = Path(temp_file.name)

        try:
            with temp_path.open("rb") as audio_file:
                response = self._client.audio.transcriptions.create(
                    model=self.ASR_MODEL,
                    file=audio_file,
                )
            return response.text.strip()
        finally:
            # The API call is complete and no code in this process needs the file.
            temp_path.unlink(missing_ok=True)

    def generate_answer(
        self,
        user_text: str,
        reasoning_effort: str,
        system_prompt: str | None = None,
    ) -> str:
        """Send a prompt and transcript to the chat model and return its answer.

        ``system_prompt`` lets the RAG entry point provide retrieved reference
        material while the simple voice app continues to use the default behavior.
        """
        response = self._client.chat.completions.create(
            model=self.CHAT_MODEL,
            reasoning_effort=reasoning_effort,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                    or "You are a professional assistant. Be concise.",
                },
                {
                    "role": "user",
                    "content": user_text,
                },
            ],
        )

        answer = response.choices[0].message.content
        return answer.strip() if answer else ""

    def create_embeddings(self, texts: list[str]) -> np.ndarray:
        """Request normalized float32 vectors for document or query text."""
        if not texts:
            raise ValueError("At least one text is required to create embeddings.")

        response = self._client.embeddings.create(
            model=self.EMBEDDING_MODEL,
            input=texts,
        )
        vectors = np.asarray(
            [item.embedding for item in response.data],
            dtype=np.float32,
        )
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.clip(norms, 1e-10, None)


class GoogleTextToSpeech:
    """Text-to-speech adapter that saves gTTS output as an MP3 file."""

    def __init__(self, language: str = "en") -> None:
        self.language = language

    def synthesize(self, text: str, output_path: Path) -> Path:
        """Synthesize text and persist an MP3 at ``output_path``."""
        if not text:
            raise ValueError("Text-to-speech requires a non-empty response.")

        # Creating the parent directory also makes this service usable outside
        # Streamlit, where the app's working directory may not be writable.
        output_path.parent.mkdir(parents=True, exist_ok=True)
        speech = gTTS(text=text, lang=self.language)
        speech.save(str(output_path))
        return output_path
