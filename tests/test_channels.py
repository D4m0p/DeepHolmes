import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import butter, sosfilt

from dflab import channels
from dflab.channels import (CHANNELS, SR, add_noise, apply_chain,
                            list_channels, normalize_peak, packet_loss)


@pytest.fixture(scope="module")
def sig():
    rng = np.random.default_rng(1)
    n = 3 * SR
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = f[1]
    pink = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) / np.sqrt(f), n)
    pink /= np.abs(pink).max()
    t = np.arange(n) / SR
    x = 0.4 * pink + 0.2 * np.sin(2 * np.pi * 300 * t) \
        + 0.2 * np.sin(2 * np.pi * 6000 * t)
    return (x / np.abs(x).max() * 0.8).astype(np.float32)


def hf_energy(x):
    sos = butter(8, 4200, btype="highpass", fs=SR, output="sos")
    return float(np.sum(sosfilt(sos, x.astype(np.float64)) ** 2))


@pytest.mark.parametrize("name", list_channels())
def test_codec_basics(sig, name):
    y = CHANNELS[name](sig)
    assert len(y) == len(sig)
    assert y.dtype == np.float32
    assert np.all(np.isfinite(y))
    assert np.abs(y).max() <= 1.01


@pytest.mark.parametrize("name", ["g711_ulaw", "g711_alaw", "amr_nb",
                                  "resample_8k"])
def test_narrowband(sig, name):
    assert hf_energy(CHANNELS[name](sig)) < 0.01 * hf_energy(sig)


def test_clean_identity(sig):
    assert np.array_equal(CHANNELS["clean"](sig), sig)


def test_opus_bitrate_parameter(sig):
    lo = channels.opus_voice(sig, bitrate=12000)
    hi = channels.opus_voice(sig, bitrate=24000)
    assert len(lo) == len(sig) and not np.array_equal(lo, hi)


def test_packet_loss(sig):
    assert np.array_equal(packet_loss(sig, 0), sig)
    ones = np.ones(10 * SR, dtype=np.float32)
    for burst in (False, True):
        frac = np.mean(packet_loss(ones, 30, burst=burst, seed=3) == 0)
        assert 0.2 < frac < 0.4
    a = packet_loss(ones, 30, seed=1)
    assert np.array_equal(a, packet_loss(ones, 30, seed=1))
    assert not np.array_equal(a, packet_loss(ones, 30, seed=2))


@pytest.mark.parametrize("kind", ["white", "pink"])
@pytest.mark.parametrize("snr", [0, 10, 25])
def test_add_noise_snr(sig, kind, snr):
    n = add_noise(sig, snr, kind=kind, seed=5) - sig
    measured = 10 * np.log10(np.mean(sig.astype(np.float64) ** 2)
                             / np.mean(n.astype(np.float64) ** 2))
    assert abs(measured - snr) < 0.5


def test_add_noise_silence():
    z = np.zeros(1000, dtype=np.float32)
    assert np.array_equal(add_noise(z, 10), z)


def test_normalize_peak(sig):
    y = normalize_peak(sig, -6.0)
    assert abs(20 * np.log10(np.abs(y).max()) + 6.0) < 0.01


def test_chain_order_and_determinism(sig):
    spec = "opus_voice:bitrate=12000+loss=5+noise:snr=15,kind=pink"
    a = apply_chain(sig, spec, seed=4)
    assert np.array_equal(a, apply_chain(sig, spec, seed=4))
    assert not np.array_equal(a, apply_chain(sig, spec, seed=5))
    manual = channels.opus_voice(sig, bitrate=12000)
    manual = packet_loss(manual, 5, seed=4 + 1)
    manual = add_noise(manual, 15, kind="pink", seed=4 + 2)
    assert np.array_equal(a, manual)
    # el orden importa
    b = apply_chain(sig, "noise:snr=15+g711_ulaw", seed=0)
    c = apply_chain(sig, "g711_ulaw+noise:snr=15", seed=0)
    assert not np.array_equal(b, c)


@pytest.mark.parametrize("spec", ["", "foo", "amr_nb+", "loss=abc", "loss=",
                                  "noise:snr=10,snr=5", "noise:kind=blue",
                                  "g711_ulaw=3", "loss:x=1", "loss:5",
                                  "loss:burst=maybe", "amr_nb:bitrate"])
def test_invalid_spec(sig, spec):
    with pytest.raises(ValueError):
        apply_chain(sig, spec)


def test_ffmpeg_failure_is_runtime_error():
    with pytest.raises(RuntimeError, match="ffmpeg falló"):
        channels._ffmpeg(["-i", "/no/existe.wav", "-f", "null", "-"])


def test_amr_nb_invalid_bitrate_is_value_error(sig):
    with pytest.raises(ValueError):
        channels.amr_nb(sig, bitrate=1)


def test_cli(tmp_path, sig):
    src, dst = tmp_path / "in.wav", tmp_path / "out.wav"
    sf.write(src, sig, 22050)  # fuerza remuestreo
    r = subprocess.run([sys.executable, "-m", "dflab.channels", str(src),
                        str(dst), "amr_nb+loss=5"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    info = sf.info(dst)
    assert info.samplerate == SR and info.subtype == "PCM_16"
    assert info.channels == 1
