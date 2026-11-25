"""Descargas oficiales para la verificación de voz (2026-11-23): MLS test, FLEURS es_419 (test, dev.tsv), MMS-TTS spa, Kokoro."""
import os
from huggingface_hub import hf_hub_download, snapshot_download
RAW = "data/voz_verificacion/raw"
snapshot_download("facebook/mms-tts-spa", local_dir="models/mms-tts-spa", allow_patterns=["*.json", "model.safetensors", "README.md", "*.txt"]); print("ok mms-tts", flush=True)
snapshot_download("hexgrad/Kokoro-82M", local_dir="models/kokoro-82m",
                  allow_patterns=["config.json", "kokoro-v1_0.pth", "voices/e*.pt", "README.md", "LICENSE*"]); print("ok kokoro", flush=True)
hf_hub_download("google/fleurs", "data/es_419/audio/test.tar.gz", repo_type="dataset", local_dir=RAW + "/fleurs"); print("ok fleurs test", flush=True)
