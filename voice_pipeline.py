"""Provider-independent orchestration for the ASR -> LLM -> TTS pipeline."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class SpeechRecognitionService(Protocol):
    """Minimum interface required by the transcription stage."""

    def transcribe(self, audio_bytes: bytes) -> str:
        """Return text for an audio recording."""
        ...


class ReasoningService(Protocol):
    """Minimum interface required by the language-model stage."""

    def generate_answer(
        self,
        user_text: str,
        reasoning_effort: str,
        system_prompt: str | None = None,
    ) -> str:
        """Return a model-generated answer for one transcript."""
        ...


class SpeechSynthesisService(Protocol):
    """Minimum interface required by the speech-synthesis stage."""

    def synthesize(self, text: str, output_path: Path) -> Path:
        """Persist synthesized speech and return the output path."""
        ...


@dataclass(frozen=True)
class PipelineResult:
    """Immutable value returned after all three pipeline stages complete."""

    audio_hash: str
    transcript: str
    answer: str
    audio_path: Path
    elapsed_seconds: float


def fingerprint_audio(audio_bytes: bytes) -> str:
    """Fingerprint a recording so Streamlit reruns do not process it twice."""
    return hashlib.sha256(audio_bytes).hexdigest()


class VoicePipeline:
    """Coordinate ASR, language reasoning, and text-to-speech stages."""

    def __init__(
        self,
        recognition: SpeechRecognitionService,
        reasoning: ReasoningService,
        synthesis: SpeechSynthesisService,
        output_directory: Path,
    ) -> None:
        self.recognition = recognition
        self.reasoning = reasoning
        self.synthesis = synthesis
        self.output_directory = output_directory

    def transcribe(self, audio_bytes: bytes) -> str:
        """Run only the speech-recognition stage."""
        return self.recognition.transcribe(audio_bytes)

    def reason(
        self,
        transcript: str,
        reasoning_effort: str,
        system_prompt: str | None = None,
    ) -> str:
        """Run only the language-model reasoning stage."""
        return self.reasoning.generate_answer(
            transcript,
            reasoning_effort,
            system_prompt=system_prompt,
        )

    def synthesize(self, answer: str, audio_hash: str) -> Path:
        """Run only the text-to-speech stage for a stable audio file name."""
        output_path = self.output_directory / f"response-{audio_hash[:12]}.mp3"
        return self.synthesis.synthesize(answer, output_path)

    def run(self, audio_bytes: bytes, reasoning_effort: str) -> PipelineResult:
        """Execute the complete pipeline and collect end-to-end timing."""
        start_time = time.perf_counter()
        audio_hash = fingerprint_audio(audio_bytes)

        # Each method represents one replaceable stage and keeps the orchestration
        # explicit: recording -> transcript -> model answer -> spoken MP3.
        transcript = self.transcribe(audio_bytes)
        answer = self.reason(transcript, reasoning_effort)
        audio_path = self.synthesize(answer, audio_hash)

        elapsed_seconds = round(time.perf_counter() - start_time, 2)
        return PipelineResult(
            audio_hash=audio_hash,
            transcript=transcript,
            answer=answer,
            audio_path=audio_path,
            elapsed_seconds=elapsed_seconds,
        )
