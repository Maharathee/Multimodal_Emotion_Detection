# Multimodal Emotion & Mental State Detection System
**Student-owned integration project — The Neotia University, BTech CSE (AI & ML)**

This is a runnable Streamlit application using real pretrained inference models for:
1. Facial expression classification (Vision Transformer, FER-2013 checkpoint)
2. Speech emotion recognition (Wav2Vec2, RAVDESS checkpoint)
3. English text emotion classification (DistilRoBERTa checkpoint)
4. Weighted late fusion over a shared seven-label set.

## Team / guide
- Maharathee Santra
- Nashima Khatun
- Keya Das
- Soumyadip Duari
- Arghajit Dey
- Guide: Dr. Usha Rani Gogoi

## Requirements
- Python 3.10 or 3.11 recommended
- 16 GB RAM recommended for loading all three models on CPU; the speech checkpoint is large (~1.27 GB weights).
- Internet access for the first model download.
- CPU works but inference may be slow. GPU acceleration can be added after verifying the correct CUDA/PyTorch build for the target machine.

## Run on Windows
1. Extract the ZIP.
2. Open Command Prompt in the extracted project folder.
3. Create a virtual environment:
   ```bat
   py -3.10 -m venv .venv
   .venv\Scripts\activate
   ```
4. Install packages:
   ```bat
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
5. Start the app:
   ```bat
   streamlit run app.py
   ```
6. Open the local URL printed by Streamlit (usually http://localhost:8501).

## Run on macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## First-run model downloads
Hugging Face model files are downloaded automatically and cached by Transformers. The app needs internet on first use. The audio model is large; allow time and disk space.

## Model sources and attribution
- Text: `j-hartmann/emotion-english-distilroberta-base`
  - Model card: https://huggingface.co/j-hartmann/emotion-english-distilroberta-base
  - Model card describes English text classification into anger, disgust, fear, joy, neutral, sadness, surprise.
- Face: `trpakov/vit-face-expression`
  - Model card: https://huggingface.co/trpakov/vit-face-expression
  - Model card lists Apache-2.0 and FER2013; reports test accuracy 0.7116. Model limitations include dataset bias and generalization.
- Audio: `ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition`
  - Model card: https://huggingface.co/ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition
  - Model card lists Apache-2.0, RAVDESS training data, eight output labels and a reported evaluation accuracy of 0.8223. It is a large checkpoint.

**Important:** Recheck each model card and licence before redistribution or commercial use. Third-party checkpoints, Python packages, datasets and trademarks are not owned by the student team. This project owns its original application code, integration, interface, fusion implementation, configuration and documentation, subject to applicable third-party licences.

## Fusion method
For emotion class `c`, the fused score is:

`P_fused(c) = sum(w_i * p_i(c)) / sum(w_i)`

Only successfully processed and enabled modalities are included. This is a transparent baseline, not a trained/calibrated fusion model. Model label names are mapped to a common seven-label set; labels not in the common set are ignored and remaining scores are renormalized.

## Important scientific limitations
- Face expression classification is not proof of internal emotion.
- Speech model was trained/evaluated on acted English recordings and may not generalize to spontaneous speech, accents or noisy recordings.
- Text checkpoint is English-focused.
- The three models were not trained on a jointly aligned multimodal dataset; score averaging does not establish multimodal validity.
- Report your own evaluation results only after testing on a documented held-out dataset.
- Not a medical, psychological diagnostic or high-impact decision tool.

## Project ownership
Prepared as a student project starter implementation for the named team. The student team may edit, extend, document and present the original integration code. Preserve third-party notices and comply with model/package licences. For a formal copyright or institutional ownership claim, follow the university's project/IP policy and obtain any required written confirmation from the guide/institution.
