"""Streamlit presentation layer for the chained voice assistant.

This file deliberately contains UI orchestration rather than provider SDK details.
The ASR, LLM, and TTS implementations live in audio_services.py, while stage
sequencing and timing live in voice_pipeline.py.
"""

from pathlib import Path
import os
import tempfile
import time

import streamlit as st
from gtts import gTTSError
from openai import APIError

from audio_services import GoogleTextToSpeech, OpenRouterVoiceServices
from voice_pipeline import PipelineResult, VoicePipeline, fingerprint_audio


st.set_page_config(
    page_title="Chained audio assistant",
    page_icon=":material/mic:",
    layout="wide",
)

st.title("Conversational audio assistant")
st.caption("Whisper speech recognition, GPT-6 Luna reasoning, and gTTS voice output")


def get_api_key() -> str | None:
    """Read the provider credential from the process environment."""
    return os.getenv("OPENROUTER_API_KEY")


@st.cache_resource
def create_pipeline(api_key: str) -> VoicePipeline:
    """Create one cached pipeline instance for repeated reruns in a process.

    Streamlit reruns this script whenever a widget changes.  Caching avoids creating
    a new HTTP client and losing reusable provider configuration on every rerun.
    """
    recognition = OpenRouterVoiceServices(api_key)
    reasoning = recognition
    synthesis = GoogleTextToSpeech(language="en")
    output_directory = Path(tempfile.gettempdir()) / "personal-assistance-agent"
    return VoicePipeline(
        recognition=recognition,
        reasoning=reasoning,
        synthesis=synthesis,
        output_directory=output_directory,
    )


def render_sidebar() -> str:
    """Render configuration controls and return the selected reasoning effort."""
    with st.sidebar:
        st.header("System configuration")
        return st.select_slider(
            "Reasoning effort",
            options=["low", "medium", "high"],
            value="low",
            help=(
                "Low is fastest, medium balances speed and depth, and high allows "
                "more internal reasoning. Higher effort can increase cost and latency "
                "and does not guarantee factual accuracy."
            ),
        )


def initialize_session_state() -> None:
    """Create session values once for each browser session."""
    st.session_state.setdefault("last_processed_audio_hash", None)


def run_pipeline(audio_bytes: bytes, reasoning_effort: str, pipeline: VoicePipeline) -> PipelineResult:
    """Run the provider stages behind descriptive Streamlit status panels.

    The status panels are UI feedback only.  The provider calls and timing remain
    in reusable pipeline modules, so this function can be replaced or tested separately.
    """
    start_time = time.perf_counter()
    audio_hash = fingerprint_audio(audio_bytes)

    with st.status("Listening and transcribing", expanded=True):
        transcript = pipeline.transcribe(audio_bytes)
        st.write(f"**User said:** {transcript}")

    with st.status("Reasoning", expanded=True):
        answer = pipeline.reason(transcript, reasoning_effort)
        st.write(f"**AI response:** {answer}")

    with st.status("Synthesizing voice", expanded=True):
        # Synthesize directly here so the caller can show a stable stage status.
        audio_path = pipeline.synthesize(answer, audio_hash)

    elapsed_seconds = round(time.perf_counter() - start_time, 2)
    return PipelineResult(
        audio_hash=audio_hash,
        transcript=transcript,
        answer=answer,
        audio_path=audio_path,
        elapsed_seconds=elapsed_seconds,
    )


api_key = get_api_key()
if not api_key:
    st.error(
        "OPENROUTER_API_KEY is not set.",
        icon=":material/error:",
    )
    st.info("Set the environment variable and restart the app.")
    st.stop()

initialize_session_state()
reasoning_effort = render_sidebar()
pipeline = create_pipeline(api_key)

audio_value = st.audio_input(
    "Speak to the AI assistant",
    key="audio_input",
)

if audio_value:
    audio_bytes = audio_value.getvalue()
    audio_hash = fingerprint_audio(audio_bytes)

    # Streamlit reruns can be caused by the sidebar or by unrelated UI updates.
    # This guard ensures only a genuinely new recording is sent through the API.
    if audio_hash != st.session_state.last_processed_audio_hash:
        st.session_state.last_processed_audio_hash = audio_hash

        try:
            result = run_pipeline(audio_bytes, reasoning_effort, pipeline)
        except (APIError, gTTSError, OSError, ValueError) as error:
            st.error(
                f"The voice pipeline could not complete: {error}",
                icon=":material/error:",
            )
            st.stop()

        st.audio(str(result.audio_path), autoplay=True)
        st.divider()
        st.header("Performance metrics")
        st.metric(
            "End-to-end stage time",
            f"{result.elapsed_seconds}s",
            help="Elapsed time through transcription, reasoning, and MP3 synthesis.",
        )

        if result.elapsed_seconds > 1.0:
            st.warning(
                "This batch chained pipeline is slower than a streaming or native "
                "speech-to-speech implementation.",
                icon=":material/schedule:",
            )
