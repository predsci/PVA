"""Tests for ``base/audio.py``: the AudioSignal payload and the pure
sonification numerics."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from astropy import units as u

from _pva.base import audio
from _pva.base.audio import AudioSignal
from _pva.base.errors import ValidationError
from _pva.base.primitives import Array

SR = 8000


def _peak_hz(x: np.ndarray, sr: int) -> float:
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    return float(np.fft.rfftfreq(x.size, 1.0 / sr)[int(np.argmax(spec))])


class TestAudioSignal:
    def test_coerces_float32_contiguous(self) -> None:
        s = AudioSignal(np.arange(10, dtype=np.float64)[::-1], 44100)
        assert s.samples.dtype == np.float32
        assert s.samples.flags.c_contiguous

    def test_mono_properties(self) -> None:
        s = AudioSignal(np.zeros(8000), 8000)
        assert s.channels == 1
        assert s.frames == 8000
        assert s.duration == pytest.approx(1.0)
        assert s.shape == (8000,)
        assert s.nbytes == 8000 * 4

    def test_stereo(self) -> None:
        s = AudioSignal(np.zeros((100, 2)), 100)
        assert s.channels == 2
        assert s.duration == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "samples", [np.zeros((4, 3)), np.zeros((2, 2, 2)), np.zeros(0), np.float64(1)]
    )
    def test_bad_shape(self, samples) -> None:
        with pytest.raises(ValidationError):
            AudioSignal(samples, 100)

    @pytest.mark.parametrize("rate", [0, -5])
    def test_bad_rate(self, rate) -> None:
        with pytest.raises(ValidationError):
            AudioSignal(np.zeros(4), rate)


class TestAsSeries:
    def test_squeezes(self) -> None:
        out = audio.as_series(Array(np.arange(5.0).reshape(1, 5, 1) * u.m))
        assert out.shape == (5,)
        assert out.dtype == np.float64

    def test_two_d_error_names_remedies(self) -> None:
        with pytest.raises(ValidationError, match="1-D series.*Extract, Slice, or Sample"):
            audio.as_series(Array(np.zeros((3, 4)) * u.m))

    def test_too_short(self) -> None:
        with pytest.raises(ValidationError):
            audio.as_series(Array(np.zeros(1) * u.m))

    def test_inf_becomes_nan(self) -> None:
        out = audio.as_series(Array(np.array([1.0, np.inf, 3.0]) * u.m))
        assert np.isnan(out[1])


class TestMapRange:
    def test_linear(self) -> None:
        out = audio.map_range(np.array([0.0, 5.0, 10.0]), 100.0, 200.0)
        np.testing.assert_allclose(out, [100.0, 150.0, 200.0])

    def test_log_is_geometric(self) -> None:
        out = audio.map_range(np.array([0.0, 5.0, 10.0]), 100.0, 400.0, scale="log")
        np.testing.assert_allclose(out, [100.0, 200.0, 400.0])

    def test_log_needs_positive(self) -> None:
        with pytest.raises(ValidationError):
            audio.map_range(np.arange(3.0), 0.0, 10.0, scale="log")

    def test_percentile_clip(self) -> None:
        x = np.concatenate([np.linspace(0, 1, 101), [1000.0]])
        out = audio.map_range(x, 0.0, 1.0, percentiles=(0.0, 50.0))
        assert out.max() == 1.0
        assert out[-1] == 1.0
        assert out[0] == 0.0

    def test_invert(self) -> None:
        out = audio.map_range(np.array([0.0, 1.0]), 0.0, 10.0, invert=True)
        np.testing.assert_allclose(out, [10.0, 0.0])

    def test_nan_stays_nan(self) -> None:
        out = audio.map_range(np.array([0.0, np.nan, 1.0]), 0.0, 1.0)
        assert np.isnan(out[1])
        assert out[0] == 0.0 and out[2] == 1.0

    def test_constant_is_midpoint(self) -> None:
        out = audio.map_range(np.full(4, 7.0), 100.0, 200.0)
        np.testing.assert_allclose(out, 150.0)

    def test_all_nan(self) -> None:
        assert np.isnan(audio.map_range(np.full(3, np.nan), 1.0, 2.0)).all()


class TestQuantize:
    def test_chromatic_snaps_to_semitones(self) -> None:
        a4 = 440.0
        out = audio.quantize_hz(np.array([a4 * 2 ** (0.2 / 12), a4 * 2 ** (0.8 / 12)]), "chromatic")
        np.testing.assert_allclose(out, [a4, a4 * 2 ** (1 / 12)])

    def test_major_skips_out_of_scale(self) -> None:
        # one semitone above A (A#) is not in A major; it snaps to A or B.
        out = audio.quantize_hz(np.array([440.0 * 2 ** (1 / 12)]), "major")[0]
        semis = 12 * np.log2(out / 440.0)
        assert round(semis) in (0, 2)

    def test_pentatonic_set(self) -> None:
        f = 440.0 * 2.0 ** (np.arange(0, 12) / 12.0)
        out = audio.quantize_hz(f, "pentatonic")
        semis = np.unique(np.round(12 * np.log2(out / 440.0)).astype(int) % 12)
        assert set(semis) <= {0, 2, 4, 7, 9}

    def test_nan_passes_through(self) -> None:
        out = audio.quantize_hz(np.array([np.nan, 440.0]), "minor")
        assert np.isnan(out[0]) and out[1] == pytest.approx(440.0)

    def test_unknown_scale(self) -> None:
        with pytest.raises(ValidationError):
            audio.quantize_hz(np.array([440.0]), "bogus")


class TestStretch:
    def test_linear_length_and_endpoints(self) -> None:
        out = audio.stretch(np.array([0.0, 10.0]), 11)
        assert out.shape == (11,)
        np.testing.assert_allclose(out, np.linspace(0, 10, 11))

    def test_hold_is_stepwise(self) -> None:
        out = audio.stretch(np.array([1.0, 2.0]), 6, mode="hold")
        np.testing.assert_allclose(out, [1, 1, 1, 2, 2, 2])

    def test_nan_propagates(self) -> None:
        out = audio.stretch(np.array([1.0, np.nan, 3.0]), 9)
        assert np.isnan(out).any()
        assert not np.isnan(out[0]) and not np.isnan(out[-1])

    def test_single_value(self) -> None:
        np.testing.assert_allclose(audio.stretch(np.array([2.0]), 4), 2.0)


class TestAudify:
    def test_length_mean_peak(self) -> None:
        series = np.linspace(0, 1, 50) + 5.0
        out = audio.audify(series, sample_rate=SR, duration=0.5)
        assert out.shape == (SR // 2,)
        assert out.dtype == np.float32
        assert np.abs(out).max() == pytest.approx(0.9, abs=1e-6)
        assert abs(out.mean()) < 1e-3

    def test_nan_is_silence_not_nan(self) -> None:
        out = audio.audify(np.array([0.0, np.nan, 1.0, 0.0]), sample_rate=SR, duration=0.1)
        assert np.isfinite(out).all()

    def test_no_normalize_keeps_scale(self) -> None:
        out = audio.audify(
            np.array([0.0, 0.5, 0.0, 0.5]),
            sample_rate=SR,
            duration=0.1,
            normalize=False,
            remove_mean=False,
        )
        assert out.max() == pytest.approx(0.5, abs=1e-3)


class TestAudifyRamps:
    def test_attack_release_ramps(self) -> None:
        series = np.linspace(0, 1, 50) + 5.0
        out = audio.audify(
            series, sample_rate=SR, duration=0.5, attack=0.005, release=0.005
        )
        k = round(0.005 * SR)
        assert out[0] == 0.0
        assert out[-1] == 0.0
        head = np.abs(out[:k])
        assert np.all(np.diff(head) >= 0.0)
        assert np.abs(out).max() > 0.85

    def test_default_has_no_ramp(self) -> None:
        series = np.linspace(0, 1, 50) + 5.0
        out = audio.audify(series, sample_rate=SR, duration=0.5)
        assert abs(out[0]) == pytest.approx(0.9, abs=1e-5)


class TestOscillatorRamps:
    def test_square_ramps_to_zero(self) -> None:
        k = round(0.005 * SR)
        out = audio.oscillator(
            220.0, 1.0, waveform="square", sample_rate=SR, n=SR // 4,
            attack=0.005, release=0.005,
        )
        assert out[0] == 0.0
        assert out[-1] == 0.0
        assert abs(out[k + 1]) == pytest.approx(1.0, abs=1e-6)

    def test_voiced_attack(self) -> None:
        n = SR // 4
        out = audio.oscillator(
            np.full((2, n), 440.0), 1.0, waveform="square", sample_rate=SR, n=n,
            attack=0.005,
        )
        assert out.shape == (2, n)
        assert np.all(out[:, 0] == 0.0)


class TestOscillator:
    def test_constant_frequency_peak(self) -> None:
        n = SR
        out = audio.oscillator(
            np.full(n, 440.0), np.full(n, 0.8), waveform="sine", sample_rate=SR, n=n
        )
        assert abs(_peak_hz(out, SR) - 440.0) <= 1.0
        assert np.abs(out).max() == pytest.approx(0.8, abs=1e-3)

    @pytest.mark.parametrize("waveform", audio.WAVEFORMS)
    def test_every_waveform_bounded(self, waveform) -> None:
        out = audio.oscillator(220.0, 1.0, waveform=waveform, sample_rate=SR, n=SR // 4)
        assert np.abs(out).max() <= 1.0 + 1e-6
        assert np.abs(out).max() > 0.5

    def test_glide_is_continuous(self) -> None:
        n = SR
        f = np.linspace(200.0, 800.0, n)
        out = audio.oscillator(f, np.ones(n), waveform="sine", sample_rate=SR, n=n)
        step = 2 * np.pi * 800.0 / SR
        assert np.abs(np.diff(out)).max() <= step + 1e-3

    def test_nan_control_is_silent(self) -> None:
        f = np.full(100, 440.0)
        f[40:60] = np.nan
        out = audio.oscillator(f, 1.0, waveform="sine", sample_rate=SR, n=100)
        assert np.all(out[40:60] == 0.0)
        assert np.isfinite(out).all()
        a = np.ones(100)
        a[10] = np.nan
        assert audio.oscillator(440.0, a, waveform="sine", sample_rate=SR, n=100)[10] == 0.0

    def test_unknown_waveform(self) -> None:
        with pytest.raises(ValidationError):
            audio.oscillator(440.0, 1.0, waveform="bogus", sample_rate=SR, n=10)


class TestNotes:
    KW = dict(
        note_duration=0.1,
        spacing=0.2,
        attack=0.01,
        release=0.02,
        waveform="sine",
        sample_rate=SR,
    )

    def test_total_length(self) -> None:
        out = audio.notes(np.array([440.0, 550.0, 660.0]), 0.8, **self.KW)
        assert out.shape == (round((2 * 0.2 + 0.1) * SR),)

    def test_onsets_and_gaps(self) -> None:
        out = audio.notes(np.array([440.0, 550.0, 660.0]), 0.8, **self.KW)
        env = np.abs(out)
        # silence in the gap between note 0 (ends 0.1 s) and note 1 (0.2 s)
        assert env[int(0.12 * SR) : int(0.19 * SR)].max() == 0.0
        for onset in (0.0, 0.2, 0.4):
            seg = env[int(onset * SR + 0.03 * SR) : int(onset * SR + 0.07 * SR)]
            assert seg.max() > 0.5

    def test_nan_pitch_is_rest(self) -> None:
        out = audio.notes(np.array([440.0, np.nan, 660.0]), 0.8, **self.KW)
        assert np.abs(out[int(0.2 * SR) : int(0.3 * SR)]).max() == 0.0
        assert np.abs(out[int(0.4 * SR) : int(0.5 * SR)]).max() > 0.5

    def test_attack_starts_at_zero(self) -> None:
        out = audio.notes(np.array([440.0]), 1.0, **self.KW)
        assert out[0] == 0.0

    def test_overlap_sums(self) -> None:
        kw = dict(self.KW, spacing=0.05)
        out = audio.notes(np.array([440.0, 440.0]), 0.4, **kw)
        assert out.shape == (round(0.15 * SR),)

    def test_frame_cap(self) -> None:
        with pytest.raises(ValidationError, match="limit"):
            audio.notes(np.full(10, 440.0), 1.0, **dict(self.KW, spacing=1e6))


class TestFade:
    def test_ramps_and_gain(self) -> None:
        x = np.ones(SR)
        out = audio.fade(x, SR, 0.1, 0.1, 0.5)
        assert out[0] == 0.0
        assert out[-1] < 0.01
        assert out[SR // 2] == pytest.approx(0.5)
        assert 0.0 < out[SR // 20] < 0.5

    def test_stereo_shape_kept(self) -> None:
        out = audio.fade(np.ones((100, 2)), 100, 0.1, 0.1, 1.0)
        assert out.shape == (100, 2)

    def test_fade_longer_than_signal(self) -> None:
        out = audio.fade(np.ones(10), 10, 5.0, 5.0, 1.0)
        assert out.shape == (10,)


class TestMix:
    def test_sum_and_pad(self) -> None:
        a = AudioSignal(np.full(10, 0.2), 100)
        b = AudioSignal(np.full(6, 0.3), 100)
        m, warns = audio.mix([a, b], normalize=False)
        assert m.frames == 10
        assert m.samples[0] == pytest.approx(0.5)
        assert m.samples[9] == pytest.approx(0.2)
        assert any("padded" in w for w in warns)

    def test_resample_to_highest_rate(self) -> None:
        a = AudioSignal(np.ones(100), 100)
        b = AudioSignal(np.ones(400), 400)
        m, warns = audio.mix([a, b], normalize=False)
        assert m.sample_rate == 400
        assert m.frames == 400
        assert any("resampled" in w for w in warns)

    def test_upmix(self) -> None:
        a = AudioSignal(np.full(5, 0.1), 100)
        b = AudioSignal(np.full((5, 2), 0.2), 100)
        m, warns = audio.mix([a, b], normalize=False)
        assert m.channels == 2
        assert m.samples[0, 0] == pytest.approx(0.3)
        assert any("upmixed" in w for w in warns)

    def test_normalize_gain(self) -> None:
        a = AudioSignal(np.array([0.0, 2.0, -1.0]), 100)
        m, warns = audio.mix([a], gain=1.0, normalize=True)
        assert np.abs(m.samples).max() == pytest.approx(0.9, abs=1e-6)
        assert warns == []

    def test_empty(self) -> None:
        with pytest.raises(ValidationError):
            audio.mix([])


class TestStereo:
    def test_pair(self) -> None:
        l, r = AudioSignal(np.full(5, 0.1), 100), AudioSignal(np.full(5, 0.4), 100)
        s, warns = audio.stereo(l, r)
        assert s.shape == (5, 2)
        assert s.samples[0, 1] == pytest.approx(0.4)
        assert warns == []

    def test_duplicate(self) -> None:
        s, _ = audio.stereo(AudioSignal(np.full(4, 0.5), 100))
        np.testing.assert_allclose(s.samples[:, 0], s.samples[:, 1])

    def test_pan_constant_power(self) -> None:
        mono = AudioSignal(np.ones(200), 100)
        s, _ = audio.stereo(mono, pan=np.linspace(-1, 1, 20))
        power = s.samples[:, 0] ** 2 + s.samples[:, 1] ** 2
        np.testing.assert_allclose(power, 1.0, atol=1e-5)
        assert s.samples[0, 1] < 0.01 < s.samples[0, 0]
        assert s.samples[-1, 0] < 0.01 < s.samples[-1, 1]

    def test_stereo_input_rejected(self) -> None:
        with pytest.raises(ValidationError):
            audio.stereo(AudioSignal(np.zeros((4, 2)), 100))


class TestNormalizePeak:
    def test_scales(self) -> None:
        out = audio.normalize_peak(np.array([0.0, -4.0, 2.0]), 0.9)
        assert np.abs(out).max() == pytest.approx(0.9)

    def test_silence_unchanged(self) -> None:
        np.testing.assert_array_equal(audio.normalize_peak(np.zeros(4)), np.zeros(4))


class TestWav:
    @pytest.mark.parametrize("encoding", ["int16", "float32"])
    @pytest.mark.parametrize("shape", [(500,), (500, 2)])
    def test_round_trip(self, tmp_path, encoding, shape) -> None:
        rng = np.random.default_rng(0)
        sig = AudioSignal(rng.uniform(-0.9, 0.9, shape), 22050)
        path = tmp_path / "x.wav"
        audio.write_wav(path, sig, encoding)
        back = audio.read_wav(path)
        assert back.sample_rate == 22050
        assert back.shape == sig.shape
        np.testing.assert_allclose(back.samples, sig.samples, atol=1e-4)

    def test_int16_clips(self, tmp_path) -> None:
        sig = AudioSignal(np.array([2.0, -2.0, 0.0]), 100)
        audio.write_wav(tmp_path / "c.wav", sig)
        back = audio.read_wav(tmp_path / "c.wav")
        assert back.samples[0] == pytest.approx(1.0)
        assert back.samples[1] == pytest.approx(-1.0)

    def test_bad_encoding(self, tmp_path) -> None:
        with pytest.raises(ValidationError):
            audio.write_wav(tmp_path / "e.wav", AudioSignal(np.zeros(3), 100), "mp3")

    def test_pcm16_bytes(self) -> None:
        sig = AudioSignal(np.array([[1.0, -1.0], [0.0, 0.5]]), 100)
        pcm = np.frombuffer(audio.pcm16_bytes(sig), dtype="<i2")
        assert pcm.tolist() == [32767, -32767, 0, 16384]


class TestPcm16Array:
    def test_mono_shape_and_dtype(self) -> None:
        pcm = audio.pcm16_array(AudioSignal(np.array([0.0, 1.0, -1.0, 2.0]), 8000))
        assert pcm.shape == (4, 1)
        assert pcm.dtype == np.dtype("<i2")
        assert pcm[:, 0].tolist() == [0, 32767, -32767, 32767]

    def test_stereo_shape(self) -> None:
        pcm = audio.pcm16_array(AudioSignal(np.zeros((5, 2)), 8000))
        assert pcm.shape == (5, 2)
        assert pcm.dtype == np.dtype("<i2")

    def test_bytes_delegate(self) -> None:
        sig = AudioSignal(np.linspace(-1, 1, 7), 8000)
        assert audio.pcm16_bytes(sig) == audio.pcm16_array(sig).tobytes()


class TestCrossfadeBridge:
    def test_endpoints_and_length(self) -> None:
        old = np.full(100, 1000, dtype=np.int16)
        new = np.full(100, -2000, dtype=np.int16)
        out = audio.crossfade_bridge(old, new, 10, 20)
        assert out.shape == (20,)
        assert out.dtype == np.int16
        assert out[0] == 1000
        assert out[-1] == -2000

    def test_frames_clamped_to_shorter_buffer(self) -> None:
        old = np.zeros(50, dtype=np.int16)
        new = np.zeros(8, dtype=np.int16)
        assert audio.crossfade_bridge(old, new, 0, 20).shape == (8,)

    def test_zero_frames_is_empty(self) -> None:
        old = np.zeros((10, 2), dtype=np.int16)
        assert audio.crossfade_bridge(old, old, 0, 0).shape == (0, 2)

    def test_stereo_channels_blend_independently(self) -> None:
        old = np.stack([np.full(40, 100), np.full(40, -100)], axis=1).astype(np.int16)
        new = np.stack([np.full(40, 300), np.full(40, 500)], axis=1).astype(np.int16)
        out = audio.crossfade_bridge(old, new, 0, 5)
        assert out.shape == (5, 2)
        assert out[0].tolist() == [100, -100]
        assert out[-1].tolist() == [300, 500]
        assert out[2].tolist() == [200, 200]

    def test_wraps_across_both_buffer_ends(self) -> None:
        old = np.arange(10, dtype=np.int16)
        new = (np.arange(6, dtype=np.int16) + 100)
        out = audio.crossfade_bridge(old, new, 8, 6)
        # first sample is old[8]; last is new[(8 + 5) % 6]
        assert out[0] == 8
        assert out[-1] == new[(8 + 5) % 6]

    def test_position_beyond_new_buffer(self) -> None:
        old = np.zeros(100, dtype=np.int16)
        new = np.arange(10, dtype=np.int16)
        out = audio.crossfade_bridge(old, new, 95, 4)
        assert out[-1] == new[(95 + 3) % 10]

    def test_int16_range_is_respected(self) -> None:
        old = np.full(30, 32767, dtype=np.int16)
        new = np.full(30, -32768, dtype=np.int16)
        out = audio.crossfade_bridge(old, new, 0, 30)
        assert out.min() >= -32768
        assert out.max() <= 32767
        assert out[0] == 32767
        assert out[-1] == -32768


class TestVoicedSignal:
    def test_voiced_mono_properties(self) -> None:
        s = AudioSignal(np.zeros((3, 100)), 100, voices=(3,))
        assert s.voices == (3,)
        assert s.channels == 1
        assert s.frames == 100
        assert s.duration == pytest.approx(1.0)
        assert s.n_voices == 3

    def test_voiced_stereo_properties(self) -> None:
        s = AudioSignal(np.zeros((2, 3, 100, 2)), 100, voices=[2, 3])
        assert s.voices == (2, 3)
        assert s.channels == 2
        assert s.frames == 100
        assert s.duration == pytest.approx(1.0)
        assert s.n_voices == 6

    def test_unvoiced_n_voices(self) -> None:
        assert AudioSignal(np.zeros(5), 10).n_voices == 1

    @pytest.mark.parametrize(
        "shape, voices", [((4, 100), (3,)), ((100,), (3,)), ((3, 100, 3), (3,)), ((3, 0), (3,))]
    )
    def test_bad_voices_rejected(self, shape, voices) -> None:
        with pytest.raises(ValidationError):
            AudioSignal(np.zeros(shape), 100, voices=voices)

    def test_zero_voice_axis_rejected(self) -> None:
        with pytest.raises(ValidationError):
            AudioSignal(np.zeros((0, 10)), 100, voices=(0,))

    def test_mixdown_sums_and_peaks(self) -> None:
        a = np.sin(np.linspace(0, 6, 10))
        b = np.linspace(-0.5, 0.5, 10)
        mixed = AudioSignal(np.stack([a, b]), 100, voices=(2,)).mixdown()
        assert mixed.voices == ()
        assert mixed.shape == (10,)
        total = a + b
        expected = total * (0.9 / np.abs(total).max())
        assert np.allclose(mixed.samples, expected, atol=1e-6)

    def test_mixdown_unvoiced_is_self(self) -> None:
        s = AudioSignal(np.ones(4), 10)
        assert s.mixdown() is s


class TestAsVoices:
    def test_squeezes_to_voices(self) -> None:
        out = audio.as_voices(Array(np.zeros((1, 4, 40)) * u.m))
        assert out.shape == (4, 40)
        assert out.dtype == np.float64

    def test_scalar_rejected(self) -> None:
        with pytest.raises(ValidationError, match="at least 2 samples"):
            audio.as_voices(Array(np.ones((1, 1)) * u.m))

    def test_as_series_still_rejects_two_d(self) -> None:
        with pytest.raises(ValidationError, match="1-D series"):
            audio.as_series(Array(np.zeros((3, 4)) * u.m))

    def test_voice_axis_picks_the_voices(self) -> None:
        arr = np.arange(24).reshape(2, 3, 4)
        out = audio.as_voices(arr, voice_axis=1)
        assert out.shape == (3, 8)
        np.testing.assert_array_equal(out[0], arr[:, 0, :].ravel())

    def test_series_order_reorders_the_rest(self) -> None:
        arr = np.arange(24).reshape(2, 3, 4)
        out = audio.as_voices(arr, voice_axis=1, order=(2, 0))
        np.testing.assert_array_equal(out[0], arr[:, 0, :].T.ravel())

    def test_last_and_negative_axes(self) -> None:
        arr = np.arange(24).reshape(2, 3, 4)
        out = audio.as_voices(arr, voice_axis=-1)
        assert out.shape == (4, 6)
        np.testing.assert_array_equal(out[0], arr[:, :, 0].ravel())

    def test_no_voices_unravels_everything(self) -> None:
        arr = np.arange(24).reshape(2, 3, 4)
        out = audio.as_voices(arr, voice_axis=None)
        assert out.shape == (24,)
        np.testing.assert_array_equal(out, arr.ravel())
        out = audio.as_voices(arr, voice_axis=None, order=(2, 1, 0))
        np.testing.assert_array_equal(out, arr.transpose(2, 1, 0).ravel())

    def test_single_voice_squeezes(self) -> None:
        out = audio.as_voices(np.arange(5).reshape(1, 5), voice_axis=0)
        assert out.shape == (5,)

    def test_bad_layouts(self) -> None:
        arr = np.arange(24).reshape(2, 3, 4)
        with pytest.raises(ValidationError, match="out of range"):
            audio.as_voices(arr, voice_axis=3)
        with pytest.raises(ValidationError, match="exactly once"):
            audio.as_voices(arr, voice_axis=1, order=(0, 0))
        with pytest.raises(ValidationError, match="exactly once"):
            audio.as_voices(arr, voice_axis=None, order=(0, 1))
        with pytest.raises(ValidationError, match="exactly once"):
            audio.as_voices(arr, voice_axis=1, order=(0, 5))
        with pytest.raises(ValidationError, match="exactly once"):
            audio.as_voices(arr, voice_axis=None, order=(0, 1, 5))

    def test_one_d_is_always_the_series(self) -> None:
        arr = np.arange(5.0)
        for axis, order in ((0, None), (-1, None), (None, None), (None, (0,)), (0, (3,))):
            np.testing.assert_array_equal(
                audio.as_voices(arr, voice_axis=axis, order=order), arr
            )

    def test_auto_is_unchanged(self) -> None:
        arr = np.arange(160, dtype=float).reshape(1, 4, 40)
        out = audio.as_voices(arr, voice_axis="auto", order=(1, 0))
        assert out.shape == (4, 40)
        np.testing.assert_array_equal(out, audio.as_voices(arr))


class TestVoicedNumerics:
    def test_map_range_per_voice(self) -> None:
        x = np.array([[0.0, 1.0, 2.0], [0.0, 10.0, 20.0]])
        shared = audio.map_range(x, 0.0, 1.0)
        own = audio.map_range(x, 0.0, 1.0, per_voice=True)
        assert shared.shape == own.shape == (2, 3)
        np.testing.assert_allclose(own[0], own[1])
        np.testing.assert_allclose(own[0], [0.0, 0.5, 1.0])
        assert shared[0].max() == pytest.approx(0.1)

    def test_quantize_root(self) -> None:
        out = audio.quantize_hz(np.array([230.0]), "chromatic", root=220.0)
        assert out[0] == pytest.approx(220.0 * 2 ** (1 / 12))

    def test_quantize_octaves(self) -> None:
        out = audio.quantize_hz(np.array([300.0, 330.0, np.nan]), "octaves", root=220.0)
        assert out[0] == pytest.approx(220.0)
        assert out[1] == pytest.approx(440.0)
        assert np.isnan(out[2])

    def test_quantize_harmonics(self) -> None:
        out = audio.quantize_hz(np.array([240.0, 250.0, 50.0, np.nan]), "harmonics", root=100.0)
        assert out[0] == pytest.approx(200.0)
        assert out[1] == pytest.approx(300.0)
        assert out[2] == pytest.approx(100.0)
        assert np.isnan(out[3])

    def test_quantize_unknown(self) -> None:
        with pytest.raises(ValidationError):
            audio.quantize_hz(np.array([1.0]), "bogus")

    def test_harmonize_octave(self) -> None:
        out = audio.harmonize(np.full((3, 4), 100.0), 2.0)
        np.testing.assert_allclose(out[:, 0], [100.0, 200.0, 400.0])

    def test_harmonize_offset_on_1d(self) -> None:
        out = audio.harmonize(np.full(4, 100.0), 2.0, offset=1)
        np.testing.assert_allclose(out, 200.0)

    def test_harmonize_ratio_below_one_steps_down(self) -> None:
        out = audio.harmonize(np.full((2, 3), 100.0), 0.5)
        np.testing.assert_allclose(out[:, 0], [100.0, 50.0])

    def test_harmonize_fifths(self) -> None:
        out = audio.harmonize(np.full((3, 4), 100.0), 1.5)
        np.testing.assert_allclose(out[:, 0], [100.0, 150.0, 225.0])

    def test_harmonize_innermost(self) -> None:
        out = audio.harmonize(np.full((2, 3, 4), 1.0), 2.0, count_by="innermost")
        np.testing.assert_allclose(out[:, :, 0], [[1, 2, 4], [1, 2, 4]])

    def test_harmonize_outermost(self) -> None:
        out = audio.harmonize(np.full((2, 3, 4), 1.0), 2.0, count_by="outermost axis")
        np.testing.assert_allclose(out[:, :, 0], [[1, 1, 1], [2, 2, 2]])

    def test_harmonize_all_voices(self) -> None:
        out = audio.harmonize(np.full((2, 3, 4), 1.0), 2.0)
        np.testing.assert_allclose(out[:, :, 0].ravel(), 2.0 ** np.arange(6))
        assert out[:, :, 0].max() == 32.0

    def test_harmonize_nan_passes_through(self) -> None:
        hz = np.array([[1.0, np.nan], [1.0, 1.0]])
        out = audio.harmonize(hz, 3.0)
        assert np.isnan(out[0, 1])
        assert out[1, 0] == pytest.approx(3.0)

    def test_harmonize_rejects_bad_ratio(self) -> None:
        for bad in (0.0, -2.0, float("nan")):
            with pytest.raises(ValidationError):
                audio.harmonize(np.ones((2, 3)), bad)

    def test_harmonize_unknown_count_by(self) -> None:
        with pytest.raises(ValidationError):
            audio.harmonize(np.ones((2, 3)), 2.0, count_by="bogus")

    def test_fold_octaves(self) -> None:
        x = np.array([55.0, 110.5, 1000.0, 0.01, 220.0, 440.0, -300.0, 0.0, np.nan])
        out = audio.fold_hz(x, 220.0, 2.0)
        assert np.isnan(out[-2:]).all()
        finite = out[:-2]
        assert ((finite >= 220.0) & (finite < 440.0)).all()
        assert out[4] == 220.0
        assert out[5] == 220.0
        assert out[6] == pytest.approx(300.0)
        octaves = np.log2(finite / np.abs(x[:-2]))
        np.testing.assert_allclose(octaves, np.round(octaves), atol=1e-9)

    def test_fold_other_ratio_and_shape(self) -> None:
        x = np.array([55.0, 110.5, 1000.0, 0.01, 220.0, 440.0, -300.0])
        out = audio.fold_hz(x, 220.0, 3.0)
        assert ((out >= 220.0) & (out < 660.0)).all()
        voiced = np.abs(np.random.default_rng(0).normal(size=(2, 5))) * 1000.0 + 1.0
        assert audio.fold_hz(voiced, 220.0, 2.0).shape == (2, 5)

    @pytest.mark.parametrize("ratio", [2.0, 64.0 / 63.0])
    def test_fold_extreme_magnitudes(self, ratio) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = audio.fold_hz(np.array([5e-324, 1e-310, 1e300]), 220.0, ratio)
        assert np.isfinite(out).all()
        assert ((out >= 220.0) & (out < 220.0 * ratio)).all()

    def test_fold_rejects_bad_arguments(self) -> None:
        with pytest.raises(ValidationError):
            audio.fold_hz(np.ones(3), 220.0, 1.0)
        with pytest.raises(ValidationError):
            audio.fold_hz(np.ones(3), 0.0, 2.0)

    def test_stretch_voiced(self) -> None:
        c = np.array([[0.0, 1.0, 2.0, 3.0, 4.0], [10.0, 11.0, 12.0, 13.0, 14.0]])
        out = audio.stretch(c, 9)
        assert out.shape == (2, 9)
        assert out[0, 0] == 0.0 and out[0, -1] == 4.0
        assert out[1, 0] == 10.0 and out[1, -1] == 14.0

    def test_audify_voiced(self) -> None:
        series = np.stack([np.sin(np.linspace(0, 6, 20)), 5 * np.cos(np.linspace(0, 6, 20))])
        out = audio.audify(series, sample_rate=SR, duration=0.1)
        assert out.shape == (2, 800)
        np.testing.assert_allclose(np.abs(out).max(axis=-1), 0.9, atol=1e-5)

    def test_oscillator_broadcasts_voices(self) -> None:
        n = 800
        f = np.stack([np.full(n, 200.0), np.full(n, 400.0), np.full(n, 800.0)])
        out = audio.oscillator(f, np.full(n, 0.5), waveform="sine", sample_rate=SR, n=n)
        assert out.shape == (3, n)
        assert _peak_hz(out[2], SR) > _peak_hz(out[0], SR)

    def test_oscillator_mismatch(self) -> None:
        with pytest.raises(ValidationError, match="do not broadcast"):
            audio.oscillator(
                np.ones((3, 8)), np.ones((4, 8)), waveform="sine", sample_rate=SR, n=8
            )

    def test_notes_voiced(self) -> None:
        f = np.array([[200.0, 400.0], [300.0, np.nan]])
        out = audio.notes(
            f,
            0.5,
            note_duration=0.05,
            spacing=0.1,
            attack=0.0,
            release=0.0,
            waveform="sine",
            sample_rate=SR,
        )
        assert out.shape == (2, int(round(0.15 * SR)))
        assert np.abs(out[1, 600:]).max() == 0.0

    def test_check_frames_counts_voices(self) -> None:
        assert audio.check_frames(audio.MAX_FRAMES // 4, 4) == audio.MAX_FRAMES // 4
        with pytest.raises(ValidationError, match="voices"):
            audio.check_frames(audio.MAX_FRAMES // 4 + 1, 4)

    def test_fade_voiced(self) -> None:
        mono = np.ones((3, 100))
        out = audio.fade(mono, 100, 0.2, 0.0, 1.0, (3,))
        assert out.shape == (3, 100)
        assert out[2, 0] == 0.0 and out[2, -1] == 1.0
        stereo = np.ones((3, 100, 2))
        assert audio.fade(stereo, 100, 0.2, 0.0, 1.0, (3,))[1, 0, 1] == 0.0

    def test_mix_voiced_and_unvoiced(self) -> None:
        voiced = AudioSignal(np.ones((2, 50)) * 0.3, SR, voices=(2,))
        plain = AudioSignal(np.ones(50) * 0.3, SR)
        out, _ = audio.mix([voiced, plain])
        assert out.voices == ()
        assert out.shape == (50,)

    def _voiced(self, v: int = 3) -> AudioSignal:
        n = 800
        return AudioSignal(
            np.stack([np.sin(2 * np.pi * 300 * np.arange(n) / SR)] * v), SR, voices=(v,)
        )

    def test_stereo_spread(self) -> None:
        out, _ = audio.stereo(self._voiced(3), spread=True)
        assert out.voices == (3,) and out.channels == 2
        rms = np.sqrt((out.samples.astype(np.float64) ** 2).mean(axis=1))
        assert rms[0, 1] == pytest.approx(0.0, abs=1e-6)
        assert rms[2, 0] == pytest.approx(0.0, abs=1e-6)
        assert rms[1, 0] == pytest.approx(rms[1, 1], rel=1e-4)

    def test_stereo_spread_single_voice_is_centered(self) -> None:
        out, _ = audio.stereo(self._voiced(1), spread=True)
        np.testing.assert_allclose(out.samples[0, :, 0], out.samples[0, :, 1], atol=1e-6)

    def test_stereo_right_voices_mismatch(self) -> None:
        with pytest.raises(ValidationError, match="do not match"):
            audio.stereo(self._voiced(3), self._voiced(2))

    def test_stereo_right_unvoiced_broadcasts(self) -> None:
        right = AudioSignal(np.zeros(800), SR)
        out, _ = audio.stereo(self._voiced(3), right)
        assert out.shape == (3, 800, 2)

    def test_stereo_pan_voiced(self) -> None:
        pan = np.array([[-1.0, -1.0], [1.0, 1.0], [0.0, 0.0]])
        out, _ = audio.stereo(self._voiced(3), pan=pan)
        assert np.abs(out.samples[0, :, 1]).max() == pytest.approx(0.0, abs=1e-6)
        assert np.abs(out.samples[1, :, 0]).max() == pytest.approx(0.0, abs=1e-6)

    def test_pcm16_and_wav_refuse_voiced(self, tmp_path) -> None:
        sig = self._voiced(2)
        with pytest.raises(ValidationError, match="mix voices down"):
            audio.pcm16_array(sig)
        with pytest.raises(ValidationError, match="mix voices down"):
            audio.write_wav(tmp_path / "x.wav", sig)
