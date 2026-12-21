import html
import json
import base64
import binascii
import hashlib
import os
import sys
from pathlib import Path
from datetime import date

import pandas as pd
import plotly.express as px
import streamlit as st
from document_utils import list_indexed_documents
from crop_assets import get_crop_image, normalize_crop_name, split_crop_names
from subject_assets import get_subject_image
from agrisage_reasoning import generate_advisor_answer

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

st.set_page_config(
    page_title="AgriSage | AI-Powered Smart Agriculture",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

from agrisage_backend import load_resources, agrisage_unified_answer
from dashboard_components import (
    category_chart,
    document_chart,
    knowledge_stats,
    language_chart,
    load_chunks,
    load_evaluation,
    load_ingestion_report,
)
from voice_utils import (
    audio_fingerprint,
    detect_spoken_language,
    recognize_speech,
    text_to_speech,
    get_audio_duration_seconds,
)


AGRISAGE_RECORDER_COMPONENT = st.components.v2.component(
    "agrisage_microphone_recorder",
    html="""
<div class="recorder">
  <button type="button" id="mic" aria-label="Toggle voice assistant">🎙️</button>
  <div class="status" id="status">Click microphone to start</div>
</div>
""",
    css="""
.recorder {
  display:flex;
  gap:14px;
  align-items:center;
  justify-content:center;
  flex-direction:column;
  padding:14px;
  min-height:150px;
}
.status {
  width:100%;
  color:var(--st-text-color, #17251d);
  font-size:14px;
  font-weight:600;
  text-align:center;
}
button {
  width:84px;
  height:84px;
  border-radius:50%;
  border:1px solid var(--st-primary-color, #15803d);
  background:var(--st-primary-color, #15803d);
  color:white;
  font-size:30px;
  cursor:pointer;
  box-shadow:0 14px 34px rgba(21,128,61,.22);
}
""",
    js="""
export default function(component) {
  const { data, parentElement, setStateValue, setTriggerValue } = component
  const micButton = parentElement.querySelector("#mic")
  const statusElement = parentElement.querySelector("#status")

  let stream = null
  let audioContext = null
  let processor = null
  let source = null
  let analyser = null
  let chunks = []
  let preBuffer = []
  let startedAt = 0
  let speaking = false
  let silenceFrames = 0
  let speechFrames = 0
  let sessionActive = data?.active === true
  let pauseMs = Number(data?.pause_ms || 0)
  let startedAtActive = 0
  let vadTimer = null
  const initialStatus = data?.status || "Click microphone to start"

  const silenceThreshold = 0.008
  const silenceRequiredFrames = 12
  const speechRequiredFrames = 3
  const maxDurationSeconds = 30

  function setStatus(text) {
    statusElement.textContent = text
    setStateValue("status", text)
  }

  function floatTo16BitPCM(samples) {
    const buffer = new ArrayBuffer(samples.length * 2)
    const view = new DataView(buffer)
    let offset = 0
    for (let i = 0; i < samples.length; i++, offset += 2) {
      let value = Math.max(-1, Math.min(1, samples[i]))
      view.setInt16(offset, value < 0 ? value * 32768 : value * 32767, true)
    }
    return view
  }

  function encodeWav(samples, sampleRate) {
    const pcm = floatTo16BitPCM(samples)
    const wavBuffer = new ArrayBuffer(44 + pcm.byteLength)
    const view = new DataView(wavBuffer)
    function writeString(offset, text) {
      for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i))
    }
    writeString(0, "RIFF")
    view.setUint32(4, 36 + pcm.byteLength, true)
    writeString(8, "WAVE")
    writeString(12, "fmt ")
    view.setUint32(16, 16, true)
    view.setUint16(20, 1, true)
    view.setUint16(22, 1, true)
    view.setUint32(24, sampleRate, true)
    view.setUint32(28, sampleRate * 2, true)
    view.setUint16(32, 2, true)
    view.setUint16(34, 16, true)
    writeString(36, "data")
    view.setUint32(40, pcm.byteLength, true)
    new Uint8Array(wavBuffer, 44).set(new Uint8Array(pcm.buffer))
    return new Blob([wavBuffer], { type: "audio/wav" })
  }

  function resample(input, inputRate, outputRate) {
    if (inputRate === outputRate) return input
    const ratio = inputRate / outputRate
    const length = Math.round(input.length / ratio)
    const result = new Float32Array(length)
    for (let i = 0; i < length; i++) {
      const position = i * ratio
      const index = Math.floor(position)
      const next = Math.min(index + 1, input.length - 1)
      const fraction = position - index
      result[i] = input[index] * (1 - fraction) + input[next] * fraction
    }
    return result
  }

  function bytesToBase64(bytes) {
    let binary = ""
    const chunkSize = 0x8000
    for (let i = 0; i < bytes.length; i += chunkSize) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize))
    }
    return btoa(binary)
  }

  function cleanupResources() {
    if (processor) processor.disconnect()
    if (source) source.disconnect()
    if (stream) stream.getTracks().forEach(track => track.stop())
    if (audioContext) audioContext.close()
    processor = null
    source = null
    stream = null
  }

  function finalizeSegment(reason) {
    if (!audioContext || !processor) return
    const duration = Math.max(0, (performance.now() - startedAt) / 1000)
    processor.disconnect()
    source.disconnect()
    if (stream) stream.getTracks().forEach(track => track.stop())
    const totalLength = chunks.reduce((sum, chunk) => sum + chunk.length, 0)
    if (duration < 0.8 || totalLength < 8000) {
      chunks = []
      preBuffer = []
      speaking = false
      silenceFrames = 0
      speechFrames = 0
      setStatus("Listening...")
      if (sessionActive) window.setTimeout(() => startListening(), 300)
      return
    }
    const merged = new Float32Array(totalLength)
    let offset = 0
    for (const chunk of chunks) {
      merged.set(chunk, offset)
      offset += chunk.length
    }
    const sampleRate = 16000
    const resampled = resample(merged, audioContext.sampleRate, sampleRate)
    const wav = encodeWav(resampled, sampleRate)
    wav.arrayBuffer().then(buffer => {
      const base64 = bytesToBase64(new Uint8Array(buffer))
      setStatus("Processing your question...")
      setTriggerValue("recording_complete", {
        base64,
        duration,
        format: "audio/wav",
        reason,
        error: ""
      })
    })
  }

  async function startListening() {
    if (!sessionActive) return
    if (pauseMs > 0 && performance.now() - startedAtActive < pauseMs) {
      window.setTimeout(startListening, 500)
      return
    }
    try {
      setStatus("Listening...")
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          sampleRate: 16000
        }
      })
      const AudioContextClass = window.AudioContext || window.webkitAudioContext
      audioContext = new AudioContextClass()
      await audioContext.resume()
      source = audioContext.createMediaStreamSource(stream)
      analyser = audioContext.createAnalyser()
      analyser.fftSize = 2048
      source.connect(analyser)
      processor = audioContext.createScriptProcessor(4096, 1, 1)
      chunks = []
      preBuffer = []
      startedAt = performance.now()
      speaking = false
      silenceFrames = 0
      speechFrames = 0

      processor.onaudioprocess = (event) => {
        const input = new Float32Array(event.inputBuffer.getChannelData(0))
        const samples = analyser.fftSize ? input : new Float32Array(0)
        let sum = 0
        for (let i = 0; i < input.length; i++) sum += input[i] * input[i]
        const rms = Math.sqrt(sum / input.length)
        const elapsed = (performance.now() - startedAt) / 1000

        if (!speaking) {
          preBuffer.push(input)
          if (preBuffer.length > 24) preBuffer.shift()
          if (rms >= silenceThreshold) {
            speechFrames += 1
            if (speechFrames >= speechRequiredFrames) {
              speaking = true
              chunks = preBuffer.slice()
              preBuffer = []
              setStatus("Voice detected...")
              silenceFrames = 0
            }
          } else {
            speechFrames = 0
          }
        } else {
          chunks.push(input)
          if (rms < silenceThreshold) {
            silenceFrames += 1
            if (silenceFrames >= silenceRequiredFrames) finalizeSegment("silence")
          } else {
            silenceFrames = 0
          }
        }

        if (elapsed >= maxDurationSeconds && speaking) finalizeSegment("maximum duration")
      }
      source.connect(processor)
      processor.connect(audioContext.destination)
    } catch (error) {
      setStatus("Failed: " + (error.name === "NotAllowedError"
        ? "microphone permission was denied"
        : error.message || "microphone is unavailable"))
    }
  }

  micButton.onclick = () => {
    const nextActive = !sessionActive
    setTriggerValue("session_toggle", { active: nextActive })
  }

  if (sessionActive) {
    startedAtActive = performance.now()
    setStatus(initialStatus === "Click microphone to start" ? "Listening..." : initialStatus)
    window.setTimeout(startListening, pauseMs > 0 ? pauseMs : 300)
  } else {
    cleanupResources()
    setStatus(initialStatus)
  }

  return () => {
    cleanupResources()
  }
}
""",
)


def mount_agrisage_recorder(*, key, active=False, pause_ms=0, status="Click microphone to start"):
    return AGRISAGE_RECORDER_COMPONENT(
        data={
            "active": active,
            "pause_ms": pause_ms,
            "status": status,
        },
        key=key,
        on_recording_complete_change=lambda: None,
        on_session_toggle_change=lambda: None,
    )


CSS_PATH = os.path.join(PROJECT_DIR, "assets", "style.css")
LOGO_PATH = os.path.join(PROJECT_DIR, "assets", "agrisage-logo.svg")
GEOJSON_PATH = os.path.join(PROJECT_DIR, "assets", "india_states.geojson")

if os.path.exists(CSS_PATH):
    with open(CSS_PATH, "r", encoding="utf-8") as file:
        st.markdown(f"<style>{file.read()}</style>", unsafe_allow_html=True)


def initialize_state():
    defaults = {
        "agrisage_question_text": "",
        "agrisage_chat_history": [],
        "agrisage_query_history": [],
        "agrisage_result": None,
        "agrisage_selected_crop": None,
        "agrisage_open_document": None,
        "agrisage_conversation_context": {},
        "agrisage_voice_result": None,
        "agrisage_voice_language": "English",
        "agrisage_voice_audio": None,
        "agrisage_voice_session_active": False,
        "agrisage_voice_listening_pause_ms": 0,
        "agrisage_voice_status": "Click microphone to start",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_state()
chunks = load_chunks()
ingestion_report = load_ingestion_report()
stats = knowledge_stats(chunks, st.session_state["agrisage_query_history"])


with st.sidebar:
    with open(LOGO_PATH, "rb") as logo_file:
        logo_data = base64.b64encode(logo_file.read()).decode("ascii")
    st.markdown(
        f"""
        <div class="brand">
            <img class="brand-logo" src="data:image/svg+xml;base64,{logo_data}" alt="AgriSage">
            <div>
                <div class="brand-name">AgriSage</div>
                <div class="brand-caption">AI-Powered Smart Agriculture Platform</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="nav-label">WORKSPACE</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        [
            "Overview",
            "India Agriculture Map",
            "Crop Explorer",
            "Agricultural Knowledge",
            "AI Assistant",
            "Voice Assistant",
            "Disease and Pest Explorer",
            "Document Library",
            "Analytics",
            "About AgriSage",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown(
        """
        <div class="sidebar-status">
            <div class="status-dot"></div>
            <div><strong>Knowledge base</strong><br>Indexed and available</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_header(title, subtitle):
    left, right = st.columns([4, 1])
    with left:
        st.markdown(
            f'<div class="page-eyebrow">AGRISAGE WORKSPACE</div>'
            f'<h1 class="page-title">{html.escape(title)}</h1>'
            f'<p class="page-subtitle">{html.escape(subtitle)}</p>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f'<div class="date-card"><span>Today</span><strong>{date.today().strftime("%d %b %Y")}</strong></div>',
            unsafe_allow_html=True,
        )


def render_metric(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{html.escape(label)}</div>
            <div class="metric-value">{html.escape(str(value))}</div>
            <div class="metric-note">{html.escape(note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


if page == "Overview":
    render_header("Agricultural Intelligence Overview", "Real-time insight from the AgriSage indexed knowledge base.")
    st.markdown(
        """
        <div class="welcome-banner">
            <div>
                <span>AgriSage workspace</span>
                <h2>Welcome to your agricultural intelligence hub</h2>
                <p>Explore indexed knowledge, crop information, sources, and grounded AI insights.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_values = [
        ("Documents Indexed", stats["documents"], "PDF sources"),
        ("Knowledge Chunks", stats["chunks"], "Retrievable passages"),
        ("Crop Categories", stats["categories"], "Metadata categories"),
        ("Agricultural Topics", stats["topics"], "Distinct topic labels"),
        ("Supported Languages", stats["languages"], "Detected document languages"),
        ("Farmer Queries", len(st.session_state["agrisage_query_history"]), "Current session"),
    ]
    columns = st.columns(6)
    for column, item in zip(columns, metric_values):
        with column:
            render_metric(*item)

    left, right = st.columns([1.35, 1])
    with left:
        fig = category_chart(chunks)
        fig.update_layout(height=350, margin=dict(l=20, r=20, t=55, b=20), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with right:
        fig = language_chart(chunks)
        fig.update_layout(height=350, margin=dict(l=20, r=20, t=55, b=20), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    st.markdown('<div class="section-heading">Knowledge Base Activity</div>', unsafe_allow_html=True)
    history = st.session_state["agrisage_query_history"]
    if history:
        frame = pd.DataFrame(history)
        activity = frame.groupby(frame["timestamp"].str[:10]).size().reset_index(name="Queries")
        activity.columns = ["Date", "Queries"]
        fig = px.line(activity, x="Date", y="Queries", markers=True, color_discrete_sequence=["#15803D"], title="Questions in this session")
        fig.update_layout(height=300, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    else:
        st.info("Query activity will appear here after questions are submitted in this session.")


elif page == "India Agriculture Map":
    render_header("India Agriculture Map", "Explore geographic coverage from the currently indexed knowledge base.")
    if not os.path.exists(GEOJSON_PATH):
        st.error("India state boundary map is unavailable.")
    else:
        with open(GEOJSON_PATH, "r", encoding="utf-8") as file:
            geojson = json.load(file)

        region_chunks = [
            chunk for chunk in chunks
            if str(chunk.get("region") or "Unknown") != "Unknown"
        ]
        region_counts = pd.Series([
            str(chunk.get("region"))
            for chunk in region_chunks
        ]).value_counts().rename_axis("State").reset_index(name="Chunks")

        state_names = sorted({
            feature["properties"].get("NAME_1")
            for feature in geojson["features"]
            if feature["properties"].get("NAME_1")
        })
        selected_state = st.selectbox("Select state", ["All India"] + state_names)

        frame = pd.DataFrame({"State": state_names, "Chunks": 0})
        if not region_counts.empty:
            frame = frame.merge(region_counts, on="State", how="left", suffixes=("", "_Actual"))
            frame["Chunks"] = frame["Chunks_Actual"].fillna(0).astype(int)
            frame = frame.drop(columns=["Chunks_Actual"])

        fig = px.choropleth(
            frame,
            geojson=geojson,
            locations="State",
            featureidkey="properties.NAME_1",
            color="Chunks",
            color_continuous_scale=["#E8F5E9", "#15803D"],
            range_color=(0, max(1, int(frame["Chunks"].max()))),
            labels={"Chunks": "Indexed passages"},
        )
        fig.update_geos(fitbounds="locations", visible=False)
        fig.update_layout(height=540, margin=dict(l=0, r=0, t=20, b=0), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        st.markdown('<div class="section-heading">Selected State</div>', unsafe_allow_html=True)
        if selected_state == "All India":
            st.info("State-specific information is not available in the current knowledge base.")
        else:
            state_documents = sorted({
                str(chunk.get("source_name") or chunk.get("source") or "Unknown")
                for chunk in chunks
                if str(chunk.get("region") or "Unknown").lower() == selected_state.lower()
            })
            if state_documents:
                for name in state_documents:
                    st.markdown(f'<div class="source-card"><strong>📄 {html.escape(name)}</strong></div>', unsafe_allow_html=True)
            else:
                st.info("State-specific information is not available in the current knowledge base.")


elif page == "Crop Explorer":
    render_header("Crop Explorer", "Explore crops represented in the indexed agricultural documents.")
    categories = ["All Categories"] + stats["category_names"]
    category = st.selectbox("Category", categories)
    search = st.text_input("Search crops")

    crop_chunks_by_name = {}
    for chunk in chunks:
        for crop_name in split_crop_names(chunk.get("crop_name")):
            crop_chunks_by_name.setdefault(crop_name, []).append(chunk)

    selected_crops = []
    for crop_name, crop_chunks in crop_chunks_by_name.items():
        crop_categories = sorted({
            str(chunk.get("crop_category") or "General Agriculture")
            for chunk in crop_chunks
        })
        if category != "All Categories" and category not in crop_categories:
            continue
        if search.strip().lower() not in crop_name.lower():
            continue
        document_count = len({
            str(chunk.get("source_name") or chunk.get("source") or "")
            for chunk in crop_chunks
        })
        topics = sorted({
            str(chunk.get("topic"))
            for chunk in crop_chunks
            if chunk.get("topic") and chunk.get("topic") != "Unknown"
        })
        selected_crops.append((
            crop_name,
            len(crop_chunks),
            document_count,
            crop_categories,
            topics,
        ))

    selected_crop = st.session_state.get("agrisage_selected_crop")
    if selected_crop:
        crop_name, _, _, crop_categories, topics = next(
            (item for item in selected_crops if item[0] == selected_crop),
            (selected_crop, 0, 0, [], []),
        )
        crop_columns = st.columns([1, 3])
        with crop_columns[0]:
            image_path = get_crop_image(crop_name)
            if image_path:
                st.image(str(image_path), width="stretch")
            else:
                st.info("Crop image unavailable.")
        with crop_columns[1]:
            st.markdown(
                f'<div class="section-heading">{html.escape(crop_name)}</div>'
                f'<p>{html.escape(", ".join(crop_categories) or "General Agriculture")}</p>',
                unsafe_allow_html=True,
            )
            if topics:
                st.caption("Available topics: " + ", ".join(topics))
            if st.button("Close crop details"):
                st.session_state["agrisage_selected_crop"] = None

        if st.button("Retrieve crop information", key="retrieve_selected_crop"):
            try:
                with st.spinner("Retrieving crop evidence..."):
                    crop_result = agrisage_unified_answer(
                        f"Explain the cultivation, soil, fertilizer, irrigation, pest, disease and harvesting information for {crop_name}.",
                        load_resources(),
                        language="English",
                    )
                st.session_state["agrisage_crop_result"] = crop_result
            except Exception as error:
                st.error(f"Could not retrieve crop information: {error}")

        crop_result = st.session_state.get("agrisage_crop_result")
        if crop_result:
            st.markdown(f'<div class="chat-answer">{crop_result["answer"].replace(chr(10), "<br>")}</div>', unsafe_allow_html=True)
            for source in crop_result["sources"]:
                st.caption(
                    f'{source["source"]} · Page {source["page"]}'
                )
        st.markdown('<div class="section-heading">Crop cards</div>', unsafe_allow_html=True)

    if not selected_crops:
        st.info("No crops match the selected filters.")
    else:
        columns = st.columns(3)
        for index, (crop_name, chunk_count, document_count, crop_categories, topics) in enumerate(selected_crops):
            with columns[index % 3]:
                image_path = get_crop_image(crop_name)
                if image_path:
                    image_data = base64.b64encode(image_path.read_bytes()).decode("ascii")
                    image_markup = (
                        f'<img class="crop-image" src="data:image/jpeg;base64,{image_data}" '
                        f'alt="{html.escape(crop_name)} crop">'
                    )
                else:
                    image_markup = '<div class="crop-placeholder">Crop image unavailable</div>'
                st.markdown(
                    f"""
                    <div class="crop-card">
                        {image_markup}
                        <h3>{html.escape(crop_name)}</h3>
                        <p>{html.escape(", ".join(crop_categories))}</p>
                        <div class="crop-count">{document_count} indexed documents</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("Explore Crop", key=f"explore_{normalize_crop_name(crop_name)}"):
                    st.session_state["agrisage_selected_crop"] = crop_name
                    st.session_state.pop("agrisage_crop_result", None)


elif page == "Agricultural Knowledge":
    render_header("Agricultural Knowledge", "Search and filter grounded passages from the document library.")
    crop_filter = st.selectbox("Crop", ["All Crops"] + stats["category_names"])
    topic_filter = st.text_input("Search topic")
    document_filter = st.selectbox("Document", ["All Documents"] + stats["document_names"])

    filtered = []
    for chunk in chunks:
        text = str(chunk.get("text") or "")
        category = str(chunk.get("crop_category") or "")
        source = str(chunk.get("source_name") or chunk.get("source") or "")
        topic = str(chunk.get("topic") or "")
        if crop_filter != "All Crops" and crop_filter not in category:
            continue
        if document_filter != "All Documents" and document_filter != source:
            continue
        if topic_filter.strip().lower() not in (topic + " " + text).lower():
            continue
        filtered.append(chunk)

    if not filtered:
        st.info("No indexed knowledge matches the selected filters.")
    else:
        for chunk in filtered[:20]:
            with st.expander(
                f"{chunk.get('source_name') or chunk.get('source')} · Page {chunk.get('page_number') or chunk.get('page')}"
            ):
                st.write(str(chunk.get("text") or "")[:1800])


elif page == "AI Assistant":
    render_header("AI Agricultural Assistant", "Ask a question and receive a document-grounded answer.")
    left, right = st.columns([3, 1])
    with right:
        language = st.selectbox("Response language", ["Auto detect", "English", "Telugu", "Hindi"])
        if st.button("Clear conversation"):
            st.session_state["agrisage_chat_history"] = []
            st.session_state["agrisage_result"] = None
            st.session_state["agrisage_question_text"] = ""
            st.session_state["agrisage_conversation_context"] = {}
        st.markdown('<div class="section-heading">Suggested questions</div>', unsafe_allow_html=True)
        suggestions = [
            "What fertilizer is recommended for groundnut?",
            "What are the major diseases affecting tomato crops?",
            "How should rice cultivation be managed?",
            "మిరప పంటలో తామర పురుగులను ఎలా నియంత్రించాలి?",
        ]
        for suggestion in suggestions:
            if st.button(suggestion, key=f"suggest_{suggestion}"):
                st.session_state["agrisage_question_text"] = suggestion

    with left:
        question = st.text_area(
            "Agricultural question",
            key="agrisage_question_text",
            height=120,
            placeholder="Ask about crop cultivation, pests, diseases, irrigation or harvesting.",
        )
        if st.button("Ask AgriSage", type="primary"):
            if not question.strip():
                st.warning("Please enter an agricultural question.")
            else:
                try:
                    selected_language = language
                    if language == "Auto detect":
                        selected_language = detect_spoken_language(question.strip())
                    with st.spinner("Retrieving evidence and generating the answer..."):
                        result = generate_advisor_answer(
                            question.strip(),
                            load_resources(),
                            language=language,
                            conversation_context=st.session_state["agrisage_conversation_context"],
                            answer_function=agrisage_unified_answer,
                        )
                    selected_language = result.get("response_language", selected_language)
                    st.session_state["agrisage_language"] = selected_language
                    st.session_state["agrisage_result"] = result
                    st.session_state["agrisage_chat_history"].append({
                        "question": question.strip(),
                        "answer": result["answer"],
                        "sources": result["sources"],
                    })
                    st.session_state["agrisage_query_history"].append({
                        "timestamp": date.today().isoformat(),
                        "question": question.strip(),
                        "language": selected_language,
                    })
                except Exception as error:
                    st.error(f"AgriSage could not generate the answer: {error}")

        result = st.session_state.get("agrisage_result")
        if result:
            st.markdown('<div class="section-heading">Answer</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="chat-answer">{result["answer"].replace(chr(10), "<br>")}</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-heading">Sources</div>', unsafe_allow_html=True)
            if result["sources"]:
                for source in result["sources"]:
                    st.markdown(
                        f'<div class="source-card"><strong>📄 {html.escape(str(source["source"]))}</strong><div class="source-meta">Page {html.escape(str(source["page"]))}</div></div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No reference documents were returned.")

        if st.session_state["agrisage_chat_history"]:
            st.markdown('<div class="section-heading">Conversation history</div>', unsafe_allow_html=True)
            for turn in st.session_state["agrisage_chat_history"][-5:]:
                with st.container(border=True):
                    st.markdown(f"**Farmer:** {html.escape(turn['question'])}")
                    st.markdown(f"**AgriSage:** {turn['answer']}")


elif page == "Voice Assistant":
    render_header("Hands-free Voice Assistant", "One microphone session for automatic questions and answers.")
    language = st.selectbox("Voice language", ["Auto detect", "English", "Telugu", "Hindi"])

    recorder_debug = st.session_state.setdefault("agrisage_voice_debug", {
        "component_initialized": "YES",
        "audio_received": "NO",
        "audio_size_bytes": 0,
        "duration": None,
        "format": "Unknown",
        "transcription_started": "NO",
        "transcription_result": "",
        "transcription_error": "",
    })

    voice_active = st.session_state["agrisage_voice_session_active"]
    voice_status = st.session_state.get("agrisage_voice_status", "Click microphone to start")
    recorder_result = mount_agrisage_recorder(
        key="agrisage_native_recorder",
        active=voice_active,
        pause_ms=st.session_state["agrisage_voice_listening_pause_ms"],
        status=voice_status,
    )

    toggle = getattr(recorder_result, "session_toggle", None)
    if isinstance(toggle, dict) and "active" in toggle:
        st.session_state["agrisage_voice_session_active"] = bool(toggle["active"])
        st.session_state["agrisage_voice_listening_pause_ms"] = 0
        st.session_state["agrisage_voice_status"] = (
            "Listening..." if toggle["active"] else "Click microphone to start"
        )
        st.rerun()

    completed = getattr(recorder_result, "recording_complete", None)
    if isinstance(completed, dict) and completed.get("base64"):
        try:
            mic_bytes = base64.b64decode(completed["base64"])
            if len(mic_bytes) < 44:
                raise ValueError("The recording was empty or incomplete.")
            recorder_debug["audio_received"] = "YES"
            recorder_debug["audio_size_bytes"] = len(mic_bytes)
            recorder_debug["duration"] = completed.get("duration")
            recorder_debug["format"] = completed.get("format", "audio/wav")
            st.session_state["agrisage_voice_session_active"] = False
            st.session_state["agrisage_voice_status"] = "Processing your question..."
            fingerprint = hashlib.sha256(mic_bytes).hexdigest()
            if fingerprint != st.session_state.get("agrisage_audio_fingerprint"):
                st.session_state["agrisage_audio_fingerprint"] = fingerprint
                recorder_debug["transcription_started"] = "YES"
                try:
                    recognized, speech_language = recognize_speech(
                        mic_bytes,
                        language=language,
                    )
                    recorder_debug["transcription_result"] = recognized
                    recorder_debug["transcription_error"] = ""
                    st.session_state["agrisage_voice_status"] = "AgriSage is thinking..."
                    st.session_state["agrisage_question_text"] = recognized

                    with st.spinner("AgriSage is thinking..."):
                        result = generate_advisor_answer(
                            recognized,
                            load_resources(),
                            language=language,
                            conversation_context=st.session_state["agrisage_conversation_context"],
                            answer_function=agrisage_unified_answer,
                        )

                    selected_language = result.get("response_language", detect_spoken_language(recognized))
                    st.session_state["agrisage_voice_result"] = result
                    st.session_state["agrisage_voice_language"] = selected_language
                    st.session_state["agrisage_chat_history"].append({
                        "question": recognized,
                        "answer": result["answer"],
                        "sources": result["sources"],
                    })
                    st.session_state["agrisage_query_history"].append({
                        "timestamp": date.today().isoformat(),
                        "question": recognized,
                        "language": selected_language,
                    })

                    st.session_state["agrisage_voice_status"] = "Speaking answer..."
                    try:
                        audio = text_to_speech(result["answer"], language=selected_language)
                        st.session_state["agrisage_voice_audio"] = audio
                    except (ValueError, RuntimeError) as error:
                        st.session_state["agrisage_voice_audio"] = None
                        st.warning(f"Answer audio could not be generated: {error}")

                    st.session_state["agrisage_voice_session_active"] = True
                    st.session_state["agrisage_voice_listening_pause_ms"] = 8000
                    st.session_state["agrisage_voice_status"] = "Speaking answer..."
                except (ValueError, RuntimeError) as error:
                    recorder_debug["transcription_error"] = str(error)
                    st.session_state["agrisage_voice_status"] = "Ready for next question"
                    st.session_state["agrisage_voice_session_active"] = True
                    st.session_state["agrisage_voice_listening_pause_ms"] = 300
                    st.error(str(error))
        except (ValueError, binascii.Error) as error:
            recorder_debug["audio_received"] = "NO"
            recorder_debug["transcription_error"] = str(error)
            st.session_state["agrisage_voice_status"] = "Ready for next question"
            st.session_state["agrisage_voice_session_active"] = True
            st.error("Microphone audio was not received. Please check browser permissions and try again.")

    with st.expander("Voice debugging"):
        for label, value in recorder_debug.items():
            st.write(f"{label}: {value}")

    voice_result = st.session_state.get("agrisage_voice_result")
    if voice_result:
        st.markdown('<div class="section-heading">You asked</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="source-card">{html.escape(voice_result.get("question", ""))}</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="section-heading">AgriSage answer</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="chat-answer">{voice_result["answer"].replace(chr(10), "<br>")}</div>',
            unsafe_allow_html=True,
        )
        if voice_result.get("sources"):
            st.markdown('<div class="section-heading">Reference documents</div>', unsafe_allow_html=True)
            for source in voice_result["sources"]:
                st.caption(f'{source["source"]} · Page {source["page"]}')

        voice_audio = st.session_state.get("agrisage_voice_audio")
        if voice_audio:
            st.audio(
                voice_audio,
                format="audio/mp3",
                autoplay=True,
            )


elif page == "Disease and Pest Explorer":
    render_header("Disease and Pest Explorer", "Document-grounded pest and disease information from uploaded sources.")
    st.warning("Pesticide dosages and chemical recommendations must be verified against the product label and local agricultural guidance.")
    search = st.text_input("Search diseases or pests")
    keywords = ("disease", "pest", "mite", "thrips", "whitefly", "wilt", "mildew", "rot", "blight", "borer")
    matches = []
    for chunk in chunks:
        text = str(chunk.get("text") or "")
        if search.strip().lower() not in text.lower():
            if search.strip():
                continue
        if search.strip() or any(keyword in text.lower() for keyword in keywords):
            matches.append(chunk)

    if not matches:
        st.info("No disease or pest information matches the search.")
    else:
        for chunk in matches[:12]:
            with st.expander(
                f"{chunk.get('crop_name') or 'Crop not identified'} · {chunk.get('source_name') or chunk.get('source')}"
            ):
                subject_text = str(chunk.get("text") or "")
                subject_image, image_kind = get_subject_image(subject_text)
                if subject_image and image_kind != "placeholder":
                    st.image(str(subject_image), width="stretch")
                else:
                    st.markdown(
                        '<div class="subject-placeholder">'
                        'No verified photograph is available for this subject'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                st.write(str(chunk.get("text") or "")[:1400])
                st.caption(
                    f"Source: {chunk.get('source_name') or chunk.get('source')} · "
                    f"Page: {chunk.get('page_number') or chunk.get('page')}"
                )


elif page == "Document Library":
    render_header("Document Library", "Inspect the documents and metadata in the active knowledge base.")
    search = st.text_input("Search documents")
    report_docs = {item["document_name"]: item for item in ingestion_report.get("documents", [])}
    for document in list_indexed_documents(chunks):
        source = document["name"]
        document_path = document["path"]
        if search.strip().lower() and search.strip().lower() not in source.lower():
            continue
        source_chunks = [chunk for chunk in chunks if str(chunk.get("source_name") or chunk.get("source")) == source]
        languages = sorted({str(chunk.get("language") or "Unknown") for chunk in source_chunks})
        categories = sorted({str(chunk.get("crop_category") or "Unknown") for chunk in source_chunks})
        report_item = report_docs.get(source, {})
        suffix = document_path.suffix.upper().lstrip(".") if document_path else "MISSING"
        row = st.container()
        with row:
            columns = st.columns([4, 1, 1])
            with columns[0]:
                st.markdown(
                    f"""
                    <div class="document-row">
                        <div class="document-icon">{html.escape(suffix[:5] or "FILE")}</div>
                        <div>
                            <strong>{html.escape(source)}</strong>
                            <div class="source-meta">Language: {html.escape(", ".join(languages))} · Categories: {html.escape(", ".join(categories))}</div>
                            <div class="source-meta">Chunks: {len(source_chunks)} · Pages: {html.escape(str(report_item.get("pages", "Unknown")))} · Indexed</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with columns[1]:
                if document_path:
                    if st.button("Open", key=f"open_doc_{document_path.stem}_{len(source_chunks)}"):
                        st.session_state["agrisage_open_document"] = str(document_path)
                else:
                    st.button("Unavailable", key=f"missing_doc_{len(source_chunks)}_{source}", disabled=True)
            with columns[2]:
                if document_path:
                    try:
                        file_bytes = document_path.read_bytes()
                        st.download_button(
                            "Download",
                            data=file_bytes,
                            file_name=document_path.name,
                            mime="application/pdf" if document_path.suffix.lower() == ".pdf" else "application/octet-stream",
                            key=f"download_doc_{document_path.stem}_{len(source_chunks)}",
                        )
                    except OSError as error:
                        st.warning(f"Could not read document: {error}")

    open_document = st.session_state.get("agrisage_open_document")
    if open_document:
        open_path = Path(open_document)
        if not open_path.is_file():
            st.error("The selected document file is no longer available.")
            st.session_state["agrisage_open_document"] = None
        else:
            st.markdown('<div class="section-heading">Document Preview</div>', unsafe_allow_html=True)
            if open_path.suffix.lower() == ".pdf":
                try:
                    pdf_bytes = open_path.read_bytes()
                    st.pdf(pdf_bytes, height=700)
                    st.caption(str(open_path))
                except Exception as error:
                    st.error(f"PDF preview failed: {error}")
            elif open_path.suffix.lower() in (".txt", ".md"):
                try:
                    st.text(open_path.read_text(encoding="utf-8"))
                except (OSError, UnicodeDecodeError) as error:
                    st.error(f"Text preview failed: {error}")
            else:
                st.info("This file type is available for download but has no inline preview.")


elif page == "Analytics":
    render_header("Analytics", "RAG performance and knowledge-base metrics.")
    evaluation = load_evaluation()
    metrics = evaluation.get("evaluation", {})
    if not metrics:
        st.info("Evaluation data is not available yet.")
    else:
        metric_items = [
            ("Questions tested", metrics.get("total_questions")),
            ("Topic detection", metrics.get("topic_detection_accuracy")),
            ("Retrieval hit rate", metrics.get("topic_retrieval_hit_rate")),
            ("Answer success", metrics.get("answer_generation_success")),
            ("Average recall", metrics.get("average_topic_recall_at_k")),
            ("Citation presence", metrics.get("citation_presence_rate")),
        ]
        columns = st.columns(6)
        for column, (label, value) in zip(columns, metric_items):
            with column:
                render_metric(label, f"{value}%" if isinstance(value, (int, float)) else "—", "Recorded evaluation")

    left, right = st.columns(2)
    with left:
        fig = document_chart(chunks)
        fig.update_layout(height=360, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with right:
        st.markdown('<div class="section-heading">Recorded limitations</div>', unsafe_allow_html=True)
        for limitation in evaluation.get("limitations", []):
            st.markdown(f'<div class="source-card">{html.escape(limitation)}</div>', unsafe_allow_html=True)


elif page == "About AgriSage":
    render_header("About AgriSage", "Intelligent agricultural knowledge for better farming.")
    st.markdown(
        """
        <div class="about-grid">
            <div class="info-card"><h3>Problem</h3><p>Farmers and students need fast access to reliable agricultural guidance across crops and languages.</p></div>
            <div class="info-card"><h3>Solution</h3><p>AgriSage combines document retrieval with grounded multilingual answer generation and source citations.</p></div>
            <div class="info-card"><h3>Knowledge Base</h3><p>The knowledge base contains only uploaded and indexed agricultural documents.</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-heading">RAG Architecture</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="architecture">'
        '<span>Farmer Question</span><b>→</b><span>Language Selection</span><b>→</b>'
        '<span>E5 Embedding</span><b>→</b><span>Hybrid Retrieval</span><b>→</b>'
        '<span>RRF</span><b>→</b><span>BGE Reranking</span><b>→</b>'
        '<span>Gemini Answer</span><b>→</b><span>Source Citations</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-heading">Technology Stack</div>', unsafe_allow_html=True)
    technologies = [
        ("Python", "Core application language"),
        ("Streamlit", "Interactive dashboard"),
        ("Multilingual-E5", "Vector embeddings"),
        ("ChromaDB", "Persistent vector index"),
        ("BM25", "Keyword retrieval"),
        ("RRF", "Hybrid rank fusion"),
        ("BGE Reranker", "Cross-encoder reranking"),
        ("Google Gemini", "Grounded answer generation"),
    ]
    columns = st.columns(4)
    for index, (name, description) in enumerate(technologies):
        with columns[index % 4]:
            st.markdown(
                f'<div class="source-card"><strong>{html.escape(name)}</strong><div class="source-meta">{html.escape(description)}</div></div>',
                unsafe_allow_html=True,
            )
