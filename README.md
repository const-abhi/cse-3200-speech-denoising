# Resource-Efficient Speech Denoising Under Real-World Non-Stationary Noise

CSE 3200 research project, RUET. Compares spectral subtraction, Wiener filtering and a compact CNN mask estimator on VoiceBank speech mixed with DEMAND and ESC-50 noise.

## Setup
    uv venv --python 3.12
    uv pip install librosa scipy numpy matplotlib torch pesq pystoi pandas soundfile streamlit

## Data (not included)
- VoiceBank clean train and test sets (Edinburgh DataShare) into `data/raw/voicebank-demand/`
- DEMAND 16 kHz zips (STRAFFIC, PRESTO, SPSQUARE, NPARK) from Zenodo record 1227121 into `data/raw/demand/`
- ESC-50: `git clone https://github.com/karolpiczak/ESC-50.git data/raw/ESC-50`

## Reproduce
    uv run python -m src.data.prepare_speech
    uv run python -m src.data.mix
    uv run python -m src.neural.train
    uv run python -m src.eval.run_eval noisy spec_sub wiener
    uv run python -m src.eval.run_eval cnn
    uv run python -m src.eval.summarize
    uv run python -m src.eval.benchmark
    uv run python -m src.eval.figures

## Demo
    uv run streamlit run demo/app.py
