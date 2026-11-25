"""Detectores de voz basados en SSL (PyTorch, CPU) para la búsqueda de 2026-11-23.

Mismo contrato que `OnnxDetector`: `score(wavs) -> (fake_score, p_fake)` con
fake_score mayor = más sintético, y la misma ventana determinista (primeras
64600 muestras a 16 kHz, repetidas si el audio es más corto), para que los
puntajes sean comparables con AASIST y W2V2-AASIST. No toca `detectors.py`.

    tropa-voice-mini        wasitaigeneratedcom/ai-voice-detector-small (Apache-2.0)
    mms300m-antideepfake    nii-yamagishilab/mms-300m-anti-deepfake (CC BY-NC-SA 4.0)

Uso con el pipeline existente:
    python -m dflab.detectors_ssl run --model tropa-voice-mini [--dataset voxenes]
    python -m dflab.detectors_ssl report --model tropa-voice-mini
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file

from dflab.detectors import ROOT, _window

SSL_MODELS = ("tropa-voice-mini", "mms300m-antideepfake")


# --- tropa-voice-mini (arquitectura copiada de su detector.py oficial) ---------

class _AttentiveStatsPool(nn.Module):
    def __init__(self, dim: int, bottleneck: int = 128):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(dim, bottleneck), nn.Tanh(), nn.Linear(bottleneck, 1))

    def forward(self, x):
        w = torch.softmax(self.att(x).float(), dim=1).to(x.dtype)
        mu = (w * x).sum(1)
        sd = ((w * x * x).sum(1) - mu * mu).clamp(min=1e-5).sqrt()
        return torch.cat([mu, sd], -1)


class _SLSHead(nn.Module):
    def __init__(self, dim: int, hidden: int = 256):
        super().__init__()
        self.gate = nn.Linear(dim, 1)
        self.proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU())
        self.pool = _AttentiveStatsPool(hidden)
        self.cls = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Dropout(0.0),
                                 nn.Linear(hidden, 1))

    def forward(self, hs):  # [L, B, T, D]
        w = torch.softmax(self.gate(hs.mean(2)).float(), dim=0).to(hs.dtype)
        x = self.proj((w.unsqueeze(2) * hs).sum(0))
        return self.cls(self.pool(x)).squeeze(-1)


class _TropaNet(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        from transformers import Wav2Vec2Config, Wav2Vec2Model

        self.ssl = Wav2Vec2Model(Wav2Vec2Config(**cfg["backbone_config"]))
        self.head = _SLSHead(cfg["backbone_config"]["hidden_size"], cfg["head_hidden"])

    def forward(self, wav):
        wav = (wav - wav.mean(1, keepdim=True)) / (wav.std(1, keepdim=True) + 1e-7)
        hs = torch.stack(self.ssl(wav, output_hidden_states=True).hidden_states)
        return self.head(hs)


# --- AntiDeepfake (pesos fairseq -> transformers.Wav2Vec2Model) ----------------

def _fairseq_to_hf(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Renombra claves fairseq (`m_ssl.model.*`) al esquema de HF Wav2Vec2Model."""
    out = {}
    for k, v in sd.items():
        if not k.startswith("m_ssl.model."):
            continue
        k = k[len("m_ssl.model."):]
        if k.startswith("feature_extractor.conv_layers."):
            _, _, i, rest = k.split(".", 3)
            tail = {"0.weight": "conv.weight", "0.bias": "conv.bias",
                    "2.1.weight": "layer_norm.weight", "2.1.bias": "layer_norm.bias"}[rest]
            out[f"feature_extractor.conv_layers.{i}.{tail}"] = v
        elif k.startswith("post_extract_proj."):
            out["feature_projection.projection." + k.split(".", 1)[1]] = v
        elif k.startswith("layer_norm."):
            out["feature_projection.layer_norm." + k.split(".", 1)[1]] = v
        elif k == "mask_emb":
            out["masked_spec_embed"] = v
        elif k.startswith("encoder.pos_conv.0."):
            out["encoder.pos_conv_embed.conv." + k.rsplit(".", 1)[1]] = v
        elif k.startswith("encoder.layers."):
            _, _, i, rest = k.split(".", 3)
            for a, b in (("self_attn_layer_norm", "layer_norm"), ("self_attn.", "attention."),
                         ("fc1", "feed_forward.intermediate_dense"),
                         ("fc2", "feed_forward.output_dense")):
                rest = rest.replace(a, b, 1) if rest.startswith(a) else rest
            out[f"encoder.layers.{i}.{rest}"] = v
        elif k.startswith("encoder.layer_norm."):
            out[k] = v
        # quantizer, project_q, final_proj, label_embs_concat: solo preentrenamiento
    return out


class _AntiDeepfakeNet(nn.Module):
    def __init__(self, sd: dict[str, torch.Tensor]):
        super().__init__()
        from transformers import Wav2Vec2Config, Wav2Vec2Model

        cfg = Wav2Vec2Config(
            hidden_size=1024, num_hidden_layers=24, num_attention_heads=16, intermediate_size=4096,
            feat_extract_norm="layer", do_stable_layer_norm=True, conv_bias=True,
            hidden_dropout=0.0, attention_dropout=0.0, activation_dropout=0.0,
            feat_proj_dropout=0.0, layerdrop=0.0, apply_spec_augment=False)
        self.ssl = Wav2Vec2Model(cfg).eval()
        hf = _fairseq_to_hf(sd)
        g, v = hf.pop("encoder.pos_conv_embed.conv.weight_g"), hf.pop("encoder.pos_conv_embed.conv.weight_v")
        hf.setdefault("masked_spec_embed", self.ssl.masked_spec_embed.data)
        res = self.ssl.load_state_dict(hf, strict=False)
        bad = [k for k in res.missing_keys if "pos_conv_embed" not in k] + list(res.unexpected_keys)
        if bad:
            raise RuntimeError(f"claves sin mapear: {bad[:6]}")
        pc = self.ssl.encoder.pos_conv_embed.conv
        pc.parametrizations.weight.original0.data.copy_(g)
        pc.parametrizations.weight.original1.data.copy_(v)
        self.fc = nn.Linear(1024, 2)
        self.fc.weight.data.copy_(sd["proj_fc.weight"])
        self.fc.bias.data.copy_(sd["proj_fc.bias"])

    def forward(self, wav):
        wav = torch.nn.functional.layer_norm(wav, wav.shape[-1:])   # como el original, por clip
        h = self.ssl(wav).last_hidden_state
        return self.fc(h.mean(1))                                    # [B, 2] = (falso, real)


class TorchDetector:
    """Interfaz igual a `OnnxDetector.score`."""

    def __init__(self, name: str, threads: int = 4):
        torch.set_num_threads(threads)
        self.name = name
        d = ROOT / name
        if name == "tropa-voice-mini":
            cfg = json.loads((d / "config.json").read_text())
            self.cal = json.loads((d / "serving_head.json").read_text())["calibration"]
            self.net = _TropaNet(cfg)
            self.net.load_state_dict(load_file(d / "model.safetensors"))
        elif name == "mms300m-antideepfake":
            self.net = _AntiDeepfakeNet(load_file(d / "model.safetensors"))
        else:
            raise KeyError(name)
        self.net.eval()

    @torch.inference_mode()
    def score(self, wavs: list[np.ndarray], batch: int = 8) -> tuple[np.ndarray, np.ndarray]:
        fs, ps = [], []
        for i in range(0, len(wavs), batch):
            x = torch.from_numpy(np.stack([_window(w.astype(np.float32)) for w in wavs[i:i + batch]]))
            o = self.net(x).float()
            if self.name == "tropa-voice-mini":       # un logit "IA"
                fs.append(o.numpy())
                z = self.cal["a"] * o.numpy() + self.cal["b"]
                ps.append(1 / (1 + np.exp(-z)))
            else:                                     # logits (falso, real)
                fs.append((o[:, 0] - o[:, 1]).numpy())
                ps.append(torch.softmax(o, 1)[:, 0].numpy())
        return np.concatenate(fs), np.concatenate(ps)


def main() -> None:
    """Corre `dflab.eval_audio` con estos modelos sin modificar ese módulo."""
    import sys

    import dflab.detectors as det
    from dflab import eval_audio

    base = det.OnnxDetector

    def factory(name, threads=8):
        return TorchDetector(name, min(threads, 4)) if name in SSL_MODELS else base(name, threads)

    det.OnnxDetector = factory
    eval_audio.main()


if __name__ == "__main__":
    main()
