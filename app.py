import io
import time
from typing import Dict, List, Optional

import librosa
import numpy as np
import streamlit as st
from PIL import Image
from transformers import pipeline

st.set_page_config(page_title="Multimodal Emotion AI", page_icon="🧠", layout="wide")

# Public pretrained checkpoints; their licences and model cards are listed in README.md.
TEXT_MODEL = "j-hartmann/emotion-english-distilroberta-base"
FACE_MODEL = "trpakov/vit-face-expression"
AUDIO_MODEL = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"

EMOTION_ORDER = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
ALIASES = {
    "angry": "anger", "anger": "anger",
    "disgust": "disgust",
    "fear": "fear", "fearful": "fear",
    "happy": "joy", "joy": "joy",
    "calm": "neutral", "neutral": "neutral",
    "sad": "sadness", "sadness": "sadness",
    "surprise": "surprise", "surprised": "surprise",
    "pleasant_surprise": "surprise", "ps": "surprise",
}

st.markdown("""
<style>
.stApp {background: radial-gradient(circle at 85% 0%, #1d2c50 0, #0b1220 38%); color:#eef4ff}
.block-container {padding-top:2rem; max-width:1250px}
.hero {padding:1.35rem 1.5rem;border:1px solid #293d5b;border-radius:20px;background:linear-gradient(120deg,#14243b,#1a1c3b);margin-bottom:1.1rem}
.hero small {letter-spacing:2px;color:#66d9e8;font-weight:800}
.hero h1 {font-size:2.25rem;margin:.35rem 0}
.hero p {color:#b8c6dc;margin:0}
.metric-card {background:#121e32;border:1px solid #2a3d5b;border-radius:16px;padding:1rem}
.note {color:#aabbd3;font-size:.88rem}
div[data-testid="stProgressBar"] > div > div {background:linear-gradient(90deg,#55d6e8,#a78bfa)}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def load_pipe(task: str, model_id: str):
    return pipeline(task, model=model_id, device=-1)

def normalize_scores(raw) -> Dict[str, float]:
    scores = {e: 0.0 for e in EMOTION_ORDER}
    for item in raw:
        label = str(item.get("label", "")).lower().replace(" ", "_")
        emotion = ALIASES.get(label)
        if emotion:
            scores[emotion] += float(item.get("score", 0.0))
    total = sum(scores.values())
    if total > 0:
        scores = {k: v / total for k, v in scores.items()}
    return scores

def run_text(text: str):
    model = load_pipe("text-classification", TEXT_MODEL)
    raw = model(text, top_k=None, truncation=True)
    if raw and isinstance(raw[0], list):
        raw = raw[0]
    return normalize_scores(raw)

def run_face(image: Image.Image):
    model = load_pipe("image-classification", FACE_MODEL)
    raw = model(image.convert("RGB"), top_k=None)
    return normalize_scores(raw)

def run_audio(audio_bytes: bytes):
    # Decode user audio and resample to the 16 kHz expected by Wav2Vec2.
    signal, sr = librosa.load(io.BytesIO(audio_bytes), sr=16000, mono=True)
    if len(signal) < 16000:
        raise ValueError("Please upload an audio clip at least 1 second long.")
    if len(signal) > 16000 * 30:
        signal = signal[:16000 * 30]
    model = load_pipe("audio-classification", AUDIO_MODEL)
    raw = model({"array": signal, "sampling_rate": 16000}, top_k=None)
    return normalize_scores(raw)

def fuse(results: Dict[str, Dict[str, float]], weights: Dict[str, float]):
    active = [(name, scores, weights[name]) for name, scores in results.items() if scores and weights[name] > 0]
    if not active:
        return None
    denom = sum(w for _, _, w in active)
    fused = {e: sum(scores[e] * w for _, scores, w in active) / denom for e in EMOTION_ORDER}
    return fused

def nice_label(label: str):
    return label.replace("_", " ").title()

st.markdown("""
<div class="hero">
  <small>THE NEOTIA UNIVERSITY · BTECH CSE (AI & ML)</small>
  <h1>🧠 Multimodal Emotion & Mental State Detection</h1>
  <p>Real pretrained-model inference across face, voice and text, followed by transparent weighted late fusion.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Project information")
    st.write("**Project team**")
    st.write("Maharathee Santra · Nashima Khatun · Keya Das · Soumyadip Duari · Arghajit Dey")
    st.write("**Project guide**")
    st.write("Dr. Usha Rani Gogoi")
    st.divider()
    st.subheader("Fusion weights")
    st.caption("Weights are adjustable and normalized over available modalities.")
    w_face = st.slider("Face", 0.0, 1.0, 1.0, 0.05)
    w_audio = st.slider("Voice", 0.0, 1.0, 1.0, 0.05)
    w_text = st.slider("Text", 0.0, 1.0, 1.0, 0.05)
    st.divider()
    st.caption("First run downloads model checkpoints. Internet is required once; CPU inference can be slow.")

st.subheader("01 · Input modalities")
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("#### 📷 Facial expression")
    face_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"], key="face")
    if face_file:
        st.image(Image.open(face_file), use_container_width=True)
with col2:
    st.markdown("#### 🎙️ Vocal emotion")
    audio_file = st.file_uploader("Upload audio", type=["wav", "mp3", "flac", "ogg"], key="audio")
    st.caption("English speech works best. Maximum analysed duration: 30 seconds.")
with col3:
    st.markdown("#### ✍️ Text emotion")
    text_input = st.text_area("Enter a sentence or short paragraph", height=150, placeholder="Example: I am so excited that our project is finally working.")

st.info("You can run any one modality or combine two or all three. Only supplied inputs contribute to fusion.")

if st.button("🚀 Analyse & fuse emotions", type="primary", use_container_width=True):
    selected = {}
    timings = {}
    errors = []
    progress = st.progress(0, text="Preparing analysis…")
    jobs = []
    if face_file: jobs.append(("Face", lambda: run_face(Image.open(face_file))))
    if audio_file: jobs.append(("Voice", lambda: run_audio(audio_file.getvalue())))
    if text_input.strip(): jobs.append(("Text", lambda: run_text(text_input.strip())))
    if not jobs:
        st.warning("Please provide at least one input.")
    else:
        for idx, (name, fn) in enumerate(jobs, start=1):
            try:
                with st.spinner(f"Running real {name.lower()} model… first run may take time"):
                    start = time.time()
                    selected[name] = fn()
                    timings[name] = time.time() - start
            except Exception as exc:
                errors.append(f"{name}: {exc}")
            progress.progress(idx / len(jobs), text=f"Processed {name}")
        weight_map = {"Face": w_face, "Voice": w_audio, "Text": w_text}
        fused = fuse(selected, weight_map)
        st.divider()
        st.subheader("02 · Modality-wise predictions")
        if selected:
            cards = st.columns(len(selected))
            for card, (name, scores) in zip(cards, selected.items()):
                top = max(scores, key=scores.get)
                with card:
                    st.markdown(f'<div class="metric-card"><b>{name}</b><h2>{nice_label(top)}</h2><span class="note">Model score: {scores[top]*100:.1f}% · {timings[name]:.1f}s</span></div>', unsafe_allow_html=True)
                    with st.expander("View all class scores"):
                        for emotion, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
                            st.write(f"{nice_label(emotion)} · {score*100:.1f}%")
                            st.progress(float(score))
        if fused:
            st.divider()
            top = max(fused, key=fused.get)
            st.subheader("03 · Fused emotion estimate")
            a, b = st.columns([1, 2])
            with a:
                st.markdown(f'<div class="metric-card"><span class="note">HIGHEST FUSED CLASS</span><h1>{nice_label(top)}</h1><h2>{fused[top]*100:.1f}%</h2></div>', unsafe_allow_html=True)
            with b:
                st.write("**Fused class distribution**")
                for emotion, score in sorted(fused.items(), key=lambda x: x[1], reverse=True):
                    st.write(f"{nice_label(emotion)} · {score*100:.1f}%")
                    st.progress(float(score))
            st.caption("Fusion: weighted arithmetic mean of per-model class scores, after mapping labels to a shared seven-class set. Weights are not trained or calibrated.")
        if errors:
            for error in errors:
                st.error(error)

st.divider()
st.subheader("System workflow")
st.write("Input validation → modality-specific preprocessing → pretrained classifiers → shared label mapping → weighted late fusion → results.")
st.warning("Responsible-use notice: these models estimate expression/emotion patterns from datasets; they do not reveal a person's true internal mental state and are not clinically validated. Do not use for diagnosis, surveillance, hiring, grading or other high-impact decisions. Obtain consent before processing faces or voices. Uploaded data is processed in this app session and is not intentionally saved by this code.")
st.caption("Research prototype · Model outputs are probabilistic and can be biased by dataset, language, culture, recording conditions and image quality.")
