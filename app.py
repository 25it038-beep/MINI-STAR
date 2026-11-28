"""
HS AI Solutions — Premium Online AI Chatbot
Frontend application built on Streamlit with custom Obsidian Black & Champagne Gold styling.
Powered by mini Star 1.7B GGUF running purely on free cloud CPU.
"""

import time
import os
import streamlit as st
import config
from model_loader import download_or_get_model_path, get_cached_model, inspect_gguf_metadata
from inference import InferenceEngine
from conversation import ConversationManager, sanitize_input, clean_response_text
from diagnostics import get_system_metrics, is_memory_safe

# --- Page Configuration ---
st.set_page_config(
    page_title="HS AI Solutions — mini Star",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- Premium Obsidian & Champagne Gold Theme CSS ---
st.markdown("""
<style>
    /* Global Reset & Theme */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        background-color: #07090E !important;
        color: #E2E8F0 !important;
    }
    
    .stApp {
        background-color: #07090E !important;
    }

    /* Main Container Padding */
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 3rem !important;
        max-width: 900px !important;
    }

    /* Header Bar */
    .hs-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 1rem 1.5rem;
        background: #0D111A;
        border: 1px solid #1E2638;
        border-radius: 12px;
        margin-bottom: 1.5rem;
    }
    .hs-brand {
        display: flex;
        align-items: center;
        gap: 0.85rem;
    }
    .hs-logo-box {
        width: 38px;
        height: 38px;
        background: linear-gradient(135deg, #D4AF37 0%, #AA820A 100%);
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        color: #07090E;
        font-size: 1.15rem;
    }
    .hs-title-text h1 {
        margin: 0;
        font-size: 1.1rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        color: #F8FAFC;
    }
    .hs-title-text p {
        margin: 0;
        font-size: 0.75rem;
        color: #94A3B8;
    }
    .hs-badge {
        font-size: 0.72rem;
        padding: 0.25rem 0.65rem;
        border-radius: 20px;
        background: rgba(212, 175, 55, 0.1);
        border: 1px solid rgba(212, 175, 55, 0.3);
        color: #D4AF37;
        font-weight: 500;
        letter-spacing: 0.03em;
    }

    /* Chat Messages Styling */
    .stChatMessage {
        background-color: transparent !important;
        padding: 0.5rem 0 !important;
    }
    [data-testid="stChatMessageContent"] {
        padding: 0.85rem 1.15rem !important;
        border-radius: 12px !important;
        line-height: 1.55 !important;
        font-size: 0.94rem !important;
    }
    /* User Message Bubble */
    [data-testid="stChatMessage"][data-testid*="user"] [data-testid="stChatMessageContent"] {
        background: #171E2E !important;
        border: 1px solid #232D42 !important;
        color: #F1F5F9 !important;
    }
    /* Assistant Message Bubble */
    [data-testid="stChatMessage"][data-testid*="assistant"] [data-testid="stChatMessageContent"] {
        background: #0E131E !important;
        border: 1px solid #1C2436 !important;
        color: #E2E8F0 !important;
    }

    /* Thought / Reasoning Section */
    .hs-reasoning-box {
        background: rgba(15, 23, 42, 0.6);
        border-left: 2px solid #D4AF37;
        padding: 0.6rem 0.9rem;
        margin-bottom: 0.75rem;
        font-size: 0.82rem;
        color: #94A3B8;
        font-style: italic;
        border-radius: 0 6px 6px 0;
    }

    /* Metrics Bar */
    .hs-metrics-pill {
        display: inline-flex;
        gap: 0.75rem;
        font-size: 0.72rem;
        color: #64748B;
        margin-top: 0.4rem;
    }

    /* Button Styling */
    .stButton>button {
        background: #0E131E !important;
        color: #CBD5E1 !important;
        border: 1px solid #1E2638 !important;
        border-radius: 8px !important;
        font-size: 0.8rem !important;
        font-weight: 500 !important;
        transition: all 0.15s ease !important;
    }
    .stButton>button:hover {
        border-color: #D4AF37 !important;
        color: #D4AF37 !important;
    }

    /* Input Box */
    .stChatInputContainer {
        border-color: #1E2638 !important;
        background-color: #0E131E !important;
        border-radius: 12px !important;
    }
    .stChatInputContainer textarea {
        color: #F8FAFC !important;
        font-size: 0.92rem !important;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #090C12 !important;
        border-right: 1px solid #161C28 !important;
    }
</style>
""", unsafe_allow_html=True)


# --- Session State Initialization ---
if "conversation" not in st.session_state:
    st.session_state.conversation = ConversationManager()

if "metrics_history" not in st.session_state:
    st.session_state.metrics_history = []

if "model_loaded" not in st.session_state:
    st.session_state.model_loaded = False

if "last_request_time" not in st.session_state:
    st.session_state.last_request_time = 0.0

if "temperature" not in st.session_state:
    st.session_state.temperature = config.DEFAULT_TEMPERATURE

if "max_tokens" not in st.session_state or st.session_state.max_tokens < 1024:
    st.session_state.max_tokens = config.DEFAULT_MAX_OUTPUT_TOKENS

if "context_size" not in st.session_state or st.session_state.context_size < 2048:
    st.session_state.context_size = config.CONTEXT_SIZE

if "enable_thinking" not in st.session_state:
    st.session_state.enable_thinking = False


# --- Sidebar: Diagnostics & Controls ---
with st.sidebar:
    st.markdown("### HS AI Solutions")
    st.caption("Free Cloud CPU Inference Engine")
    
    st.markdown("---")
    st.markdown("#### Model Parameters")
    st.session_state.enable_thinking = st.toggle(
        "🧠 Deep Reasoning Mode",
        value=st.session_state.enable_thinking,
        help="Enable internal step-by-step thinking. Keep disabled for instant, full-length answers and code generation without cut-offs."
    )
    st.session_state.temperature = st.slider("Temperature", 0.1, 1.2, st.session_state.temperature, 0.05)
    st.session_state.max_tokens = st.slider("Max Output Tokens", 512, 3072, st.session_state.max_tokens, 128)
    st.session_state.context_size = st.select_slider("Context Window", options=[2048, 4096], value=st.session_state.context_size)

    st.markdown("---")
    st.markdown("#### System Telemetry")
    metrics = get_system_metrics()
    st.text(f"Process RAM: {metrics['process_ram_mb']} MB")
    st.text(f"System RAM:  {metrics['ram_percent']}% used")
    st.text(f"CPU Threads: {config.CPU_THREADS}")
    st.text(f"Architecture: qwen3 (1.7B)")
    st.text(f"Hosting:     Streamlit Cloud (₹0)")

    st.markdown("---")
    if st.button("Clear Chat Session", use_container_width=True):
        st.session_state.conversation.clear()
        st.rerun()


# --- Header Display ---
st.markdown(f"""
<div class="hs-header">
    <div class="hs-brand">
        <div class="hs-logo-box">HS</div>
        <div class="hs-title-text">
            <h1>{config.APP_TITLE}</h1>
            <p>{config.APP_SUBTITLE} • Created by {config.CREATOR_NAME}</p>
        </div>
    </div>
    <div class="hs-badge">STANDALONE CPU • v{config.APP_VERSION}</div>
</div>
""", unsafe_allow_html=True)


# --- Model Loading & Verification Pipeline ---
@st.cache_resource(show_spinner=False)
def load_and_initialize_engine(ctx_size: int):
    status_placeholder = st.empty()
    status_placeholder.info("Resolving model binary from storage...")
    
    def on_progress(msg: str):
        status_placeholder.info(f"✦ {msg}")

    model_path = download_or_get_model_path(progress_callback=on_progress)
    status_placeholder.info("✦ Initializing CPU llama.cpp inference engine...")
    
    llm = get_cached_model(model_path, context_size=ctx_size, cpu_threads=config.CPU_THREADS)
    metadata = inspect_gguf_metadata(model_path)
    status_placeholder.empty()
    return llm, metadata, model_path

try:
    with st.spinner("Connecting to model repository..."):
        llm, model_meta, actual_model_path = load_and_initialize_engine(st.session_state.context_size)
    engine = InferenceEngine(llm)
    st.session_state.model_loaded = True
except Exception as e:
    st.error(f"Failed to initialize model: {str(e)}")
    st.stop()


# --- Render Conversation History ---
for i, msg in enumerate(st.session_state.conversation.messages):
    with st.chat_message(msg["role"]):
        if msg.get("reasoning"):
            with st.expander("✦ Thought Process", expanded=False):
                st.markdown(msg["reasoning"])
        st.markdown(msg["content"])


# --- Chat Input & Generation Pipeline ---
user_prompt = st.chat_input("Ask mini Star anything...")

if user_prompt:
    # Rate limiting check
    now = time.time()
    if now - st.session_state.last_request_time < config.RATE_LIMIT_SECONDS:
        st.warning("Please wait a moment before sending another message.")
        st.stop()
    st.session_state.last_request_time = now

    # Memory health check
    if not is_memory_safe():
        st.error("Free cloud CPU memory is constrained. Please clear the session history to continue safely.")
        st.stop()

    sanitized = sanitize_input(user_prompt)
    if not sanitized:
        st.stop()

    # Append and render user message
    st.session_state.conversation.add_user_message(sanitized)
    with st.chat_message("user"):
        st.markdown(sanitized)

    # Prepare assistant response container
    with st.chat_message("assistant"):
        thought_placeholder = st.empty()
        response_placeholder = st.empty()
        metrics_placeholder = st.empty()

        full_raw = ""
        last_metrics = None

        messages_for_llm = st.session_state.conversation.get_messages_for_inference(
            max_output_tokens=st.session_state.max_tokens
        )

        # Stream generation
        for chunk in engine.stream_chat(
            messages=messages_for_llm,
            max_tokens=st.session_state.max_tokens,
            temperature=st.session_state.temperature,
            enable_thinking=st.session_state.enable_thinking
        ):
            if chunk["type"] == "token":
                token = chunk.get("content", "") or chunk.get("token", "")
                full_raw += token

                # Parse thinking vs final response in real-time
                if "<think>" in full_raw:
                    if "</think>" in full_raw:
                        parts = full_raw.split("</think>", 1)
                        current_thought = parts[0].replace("<think>", "").strip()
                        current_content = parts[1].strip()
                        thought_placeholder.markdown(
                            f"""<div class="hs-reasoning-box">✦ Thought Process:\n\n{current_thought}</div>""",
                            unsafe_allow_html=True
                        )
                        response_placeholder.markdown(current_content + "▌")
                    else:
                        current_thought = full_raw.replace("<think>", "").strip()
                        thought_placeholder.markdown(
                            f"""<div class="hs-reasoning-box">✦ Thinking...\n\n{current_thought}▌</div>""",
                            unsafe_allow_html=True
                        )
                else:
                    response_placeholder.markdown(full_raw + "▌")

            elif chunk["type"] == "done":
                last_metrics = chunk
            elif chunk["type"] == "error":
                st.error(chunk["error"])
                st.stop()

        # Clean and finalize display
        clean_content, clean_reasoning = clean_response_text(full_raw)
        if not clean_content and clean_reasoning:
            clean_content = clean_reasoning

        if clean_reasoning and clean_reasoning != clean_content:
            thought_placeholder.markdown(
                f"""<div class="hs-reasoning-box">✦ Thought Process:\n\n{clean_reasoning}</div>""",
                unsafe_allow_html=True
            )
        else:
            thought_placeholder.empty()

        response_placeholder.markdown(clean_content)
        if last_metrics:
            metrics_placeholder.markdown(
                f"""<div class="hs-metrics-pill">
                    <span>Speed: {last_metrics['tokens_per_second']} tok/s</span>
                    <span>•</span>
                    <span>Tokens: {last_metrics['total_tokens']}</span>
                    <span>•</span>
                    <span>Latency: {last_metrics['ttft']}s</span>
                </div>""",
                unsafe_allow_html=True
            )

        # Store in conversation manager
        st.session_state.conversation.add_assistant_message(clean_content, reasoning=clean_reasoning)
        st.rerun()
