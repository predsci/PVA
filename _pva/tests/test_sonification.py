"""Tests for ``base/nodes/sonification.py``: the Sonification node
family."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import EvaluationError, Graph
from _pva.base.audio import AudioSignal, read_wav
from _pva.base.audio import stereo as audio_stereo
from _pva.base.nodes.abc import Kind
from _pva.base.nodes.snapshot import SnapshotNode
from _pva.base.nodes.sonification import (
    AudifyNode,
    AudioExporterNode,
    FadeNode,
    LevelMapNode,
    MixNode,
    NotesNode,
    OscillatorNode,
    HarmonizeNode,
    PitchMapNode,
    SpeakerNode,
    StereoNode,
    VoicesNode,
)
from _pva.base.primitives import Array
from _pva.base.registries import NODE_REGISTRY
from _pva.base.session import restore_params
from _pva.views import menu_tree

from .helpers import make_stack

AUDIO = Kind("primitive", "audio")
ARRAY = Kind("primitive", "array")
SONIFICATION = (
    "Pitch Map",
    "Level Map",
    "Harmonize",
    "Voices",
    "Audify",
    "Oscillator",
    "Notes",
    "Mix",
    "Fade",
    "Stereo",
    "Speaker",
    "Audio Exporter",
)


def series(n: int = 20) -> Array:
    return Array(np.sin(np.linspace(0, 6, n)) * u.dimensionless_unscaled)


def hz(values) -> Array:
    return Array(np.asarray(values, dtype=float) * u.Hz)


def tone(n: int = 800, rate: int = 8000, value: float = 0.5) -> AudioSignal:
    return AudioSignal(np.full(n, value), rate)


class TestMaps:
    def test_pitch_map_bare_array(self) -> None:
        out = PitchMapNode().evaluate({"x": series()})
        assert out.quantity.unit == u.Hz
        assert out.shape == (20,)
        assert out.quantity.value.min() == pytest.approx(220.0)
        assert out.quantity.value.max() == pytest.approx(880.0)

    def test_pitch_map_via_single_value_stack(self) -> None:
        # a one-value stack reaches the Array port through the adapter
        from _pva.base.adapters import adapt_inputs

        node = PitchMapNode()
        inputs = adapt_inputs(node, {"x": make_stack(shape=(6,))})
        out = node.evaluate(inputs)
        assert out.shape == (6,)

    def test_pitch_quantize(self) -> None:
        node = PitchMapNode()
        node.params.set("quantize", "chromatic")
        out = node.evaluate({"x": series()}).quantity.value
        semis = 12 * np.log2(out / 440.0)
        np.testing.assert_allclose(semis, np.round(semis), atol=1e-6)

    def test_pitch_invert(self) -> None:
        node = PitchMapNode()
        node.params.set("invert", True)
        a = np.arange(5.0)
        out = node.evaluate({"x": Array(a * u.m)}).quantity.value
        assert out[0] == pytest.approx(880.0) and out[-1] == pytest.approx(220.0)

    def test_level_map(self) -> None:
        out = LevelMapNode().evaluate({"x": series()})
        assert out.quantity.unit == u.dimensionless_unscaled
        assert out.quantity.value.min() == pytest.approx(0.0)
        assert out.quantity.value.max() == pytest.approx(1.0)

    def test_two_d_input_is_voices(self) -> None:
        out = PitchMapNode().evaluate({"x": Array(np.random.default_rng(0).random((3, 20)) * u.m)})
        assert out.shape == (3, 20)
        assert out.quantity.unit == u.Hz

    def test_unconnected_port(self) -> None:
        with pytest.raises(EvaluationError, match="not connected"):
            LevelMapNode().evaluate({})


class TestSynthesis:
    def test_audify(self) -> None:
        node = AudifyNode()
        node.params.set("sample_rate", 8000)
        node.params.set("duration", 0.5)
        node.params.set("attack", 0.0)
        node.params.set("release", 0.0)
        out = node.evaluate({"x": series()})
        assert isinstance(out, AudioSignal)
        assert out.frames == 4000
        assert out.sample_rate == 8000
        assert np.abs(out.samples).max() == pytest.approx(0.9, abs=1e-5)

    def test_audify_default_ramps(self) -> None:
        node = AudifyNode()
        assert node.params["attack"].value == 0.005
        assert node.params["release"].value == 0.005
        node.params.set("sample_rate", 8000)
        node.params.set("duration", 0.5)
        samples = node.evaluate({"x": series()}).samples
        assert samples[0] == 0 and samples[-1] == 0

    def test_oscillator_default_ramps(self) -> None:
        node = OscillatorNode()
        node.params.set("sample_rate", 8000)
        node.params.set("duration", 0.5)
        node.params.set("waveform", "square")
        samples = node.evaluate({}).samples
        assert samples[0] == 0 and samples[-1] == 0

    def test_audify_stack(self) -> None:
        from _pva.base.adapters import adapt_inputs

        node = AudifyNode()
        out = node.evaluate(adapt_inputs(node, {"x": make_stack(shape=(8,))}))
        assert isinstance(out, AudioSignal)

    def test_oscillator_constant(self) -> None:
        node = OscillatorNode()
        node.params.set("sample_rate", 8000)
        node.params.set("duration", 0.5)
        out = node.evaluate({})
        assert out.frames == 4000
        assert np.abs(out.samples).max() == pytest.approx(0.8, abs=1e-3)

    def test_oscillator_wired_overrides_field(self) -> None:
        node = OscillatorNode()
        node.params.set("sample_rate", 8000)
        node.params.set("duration", 1.0)
        out = node.evaluate({"f": hz([1000.0, 1000.0])}).samples
        spec = np.abs(np.fft.rfft(out * np.hanning(out.size)))
        peak = np.fft.rfftfreq(out.size, 1 / 8000)[int(np.argmax(spec))]
        assert abs(peak - 1000.0) <= 1.0

    def test_oscillator_wired_amplitude(self) -> None:
        node = OscillatorNode()
        node.params.set("sample_rate", 8000)
        node.params.set("duration", 0.2)
        silent = node.evaluate({"a": Array(np.zeros(4) * u.dimensionless_unscaled)})
        assert np.abs(silent.samples).max() == 0.0

    def test_oscillator_rejects_non_hz_f(self) -> None:
        with pytest.raises(EvaluationError, match="Hz or dimensionless"):
            OscillatorNode().evaluate({"f": Array(np.ones(4) * u.m)})

    def test_oscillator_accepts_dimensionless_f(self) -> None:
        node = OscillatorNode()
        node.params.set("duration", 0.1)
        assert isinstance(node.evaluate({"f": series(4)}), AudioSignal)

    def test_oscillator_ports_visible(self) -> None:
        ports = OscillatorNode().inputs
        assert ports["f"].optional and not ports["f"].quiet
        assert ports["a"].optional and not ports["a"].quiet

    def test_notes(self) -> None:
        node = NotesNode()
        node.params.set("sample_rate", 8000)
        out = node.evaluate({"f": hz([440, 550, 660])})
        assert out.frames == round((2 * 0.25 + 0.25) * 8000)

    def test_notes_wired_amplitude_overrides(self) -> None:
        node = NotesNode()
        node.params.set("sample_rate", 8000)
        out = node.evaluate(
            {
                "f": hz([440, 550]),
                "a": Array(np.array([0.0, 0.0]) * u.dimensionless_unscaled),
            }
        )
        assert np.abs(out.samples).max() == 0.0

    def test_notes_length_mismatch(self) -> None:
        with pytest.raises(EvaluationError, match="must match"):
            NotesNode().evaluate(
                {"f": hz([440, 550, 660]), "a": Array(np.ones(2) * u.dimensionless_unscaled)}
            )

    def test_notes_f_required(self) -> None:
        with pytest.raises(EvaluationError, match="not connected"):
            NotesNode().evaluate({})


class TestSignal:
    def test_mix_two_producers_through_a_graph(self) -> None:
        graph = Graph()
        a = SnapshotNode(tone(800, 8000, 0.2))
        b = SnapshotNode(tone(400, 8000, 0.3))
        mix = MixNode()
        mix.params.set("normalize", False)
        for node in (a, b, mix):
            graph.add_node(node)
        graph.connect(a.id, mix.id, "x")
        graph.connect(b.id, mix.id, "x")
        result = graph.evaluate([mix.id])
        out = result.root_payloads[mix.id]
        assert out.frames == 800
        assert out.samples[0] == pytest.approx(0.5)
        assert out.samples[-1] == pytest.approx(0.2)
        assert any("padded" in w for w in mix.last_warnings)

    def test_mix_requires_input(self) -> None:
        with pytest.raises(EvaluationError):
            MixNode().evaluate({"x": []})

    def test_mix_warnings_reset(self) -> None:
        node = MixNode()
        node.evaluate({"x": [tone(10), tone(5)]})
        assert node.last_warnings
        node.evaluate({"x": [tone(10)]})
        assert node.last_warnings == ()

    def test_fade(self) -> None:
        node = FadeNode()
        node.params.set("fade_in", 0.05)
        out = node.evaluate({"x": tone(8000, 8000, 1.0)})
        assert out.samples[0] == 0.0
        assert out.samples[4000] == pytest.approx(1.0)

    def test_fade_rejects_non_audio(self) -> None:
        with pytest.raises(EvaluationError):
            FadeNode().evaluate({"x": series()})

    def test_stereo_duplicate(self) -> None:
        out = StereoNode().evaluate({"left": tone()})
        assert out.shape == (800, 2)

    def test_stereo_right_wins_with_warning(self) -> None:
        node = StereoNode()
        out = node.evaluate(
            {
                "left": tone(100, 8000, 0.1),
                "right": tone(100, 8000, 0.4),
                "pan": series(),
            }
        )
        assert out.samples[0, 1] == pytest.approx(0.4)
        assert any("'right'" in w for w in node.last_warnings)

    def test_stereo_pan(self) -> None:
        pan = Array(np.array([-1.0, 1.0]) * u.dimensionless_unscaled)
        out = StereoNode().evaluate({"left": tone(100, 8000, 1.0), "pan": pan})
        assert out.samples[0, 1] == pytest.approx(0.0, abs=1e-6)
        assert out.samples[-1, 0] == pytest.approx(0.0, abs=1e-6)


class TestExporter:
    def _node(self, tmp_path) -> AudioExporterNode:
        node = AudioExporterNode()
        node.params.set("destination", "browse")
        node.params.set("directory", str(tmp_path))
        node.params.set("filename", "sound")
        return node

    def test_writes_readable_wav(self, tmp_path) -> None:
        node = self._node(tmp_path)
        sig = AudioSignal(np.linspace(-0.5, 0.5, 400), 8000)
        res = node.perform_export(sig)
        path = tmp_path / "sound.wav"
        assert res.paths == (path,)
        assert "0.05 s, 8000 Hz, mono" in res.message
        back = read_wav(path)
        assert back.sample_rate == 8000
        np.testing.assert_allclose(back.samples, sig.samples, atol=1e-4)

    def test_float32_encoding(self, tmp_path) -> None:
        node = self._node(tmp_path)
        node.params.set("encoding", "float32")
        node.perform_export(AudioSignal(np.linspace(-0.5, 0.5, 40), 8000))
        assert read_wav(tmp_path / "sound.wav").samples.dtype == np.float32

    def test_rejects_non_audio(self, tmp_path) -> None:
        with pytest.raises(EvaluationError, match="audio signal"):
            self._node(tmp_path).perform_export(series())

    def test_port_accepts_only_audio(self) -> None:
        port = AudioExporterNode().inputs["x"]
        assert port.accepts(AUDIO)
        assert not port.accepts(ARRAY)

    def test_evaluate_writes_nothing(self, tmp_path) -> None:
        node = self._node(tmp_path)
        assert node.evaluate({"x": tone()}) is None
        assert not (tmp_path / "sound.wav").exists()


class TestRegistry:
    @pytest.mark.parametrize("name", SONIFICATION)
    def test_constructible_with_no_args(self, name) -> None:
        node = NODE_REGISTRY.get(name).cls()
        assert node.type_name == name

    @pytest.mark.parametrize(
        "name",
        [
            n
            for n in SONIFICATION
            if n not in ("Audio Exporter", "Harmonize", "Voices") and "Map" not in n
        ],
    )
    def test_synthesis_and_signal_output_audio(self, name) -> None:
        assert NODE_REGISTRY.get(name).cls().output_kind() == AUDIO

    def test_map_output_is_array(self) -> None:
        assert PitchMapNode().output_kind() == ARRAY
        assert HarmonizeNode().output_kind() == ARRAY

    def test_bounded_numeric_params_use_dials(self) -> None:
        from _pva.base.params import ParamKind

        for name in SONIFICATION:
            node = NODE_REGISTRY.get(name).cls()
            for p in node.params:
                if p.kind in (ParamKind.FLOAT, ParamKind.INT) and p.minimum is not None:
                    if p.maximum is not None:
                        assert p.editor in ("dial", "dial:log"), (name, p.name)

    def test_menu_tree(self, sonification) -> None:
        tree = menu_tree(NODE_REGISTRY)
        son = tree["submenus"]["Sonification"]
        assert set(son["submenus"]) == {"Mapping", "Synthesis", "Signal", "Output"}
        assert set(son["submenus"]["Mapping"]["actions"]) == {
            "Pitch Map",
            "Level Map",
            "Harmonize",
            "Voices",
        }
        assert set(son["submenus"]["Synthesis"]["actions"]) == {
            "Audify",
            "Oscillator",
            "Notes",
        }
        assert set(son["submenus"]["Signal"]["actions"]) == {"Mix", "Fade", "Stereo"}
        assert set(son["submenus"]["Output"]["actions"]) == {"Speaker", "Audio Exporter"}
        assert son["actions"] == []


def voiced(rows: int = 3, n: int = 20) -> Array:
    base = np.linspace(0.0, 1.0, n)
    return Array(np.stack([base * (i + 1) for i in range(rows)]) * u.dimensionless_unscaled)


class TestPitchMapVoices:
    def test_root_visibility_follows_quantize(self) -> None:
        node = PitchMapNode()
        assert "root" not in node.visible_params()
        node.params.set("quantize", "harmonics")
        assert "root" in node.visible_params()

    def test_voice_step_visibility(self) -> None:
        node = PitchMapNode()
        stepping = ("step_ratio", "count_by", "offset")
        for name in stepping:
            assert name not in node.visible_params()
        node.params.set("voice_step", True)
        assert set(stepping) <= set(node.visible_params())
        declared = {p.name for p in node.params.declared}
        assert "direction" not in declared and "voice_ratio" not in declared

    def test_fold_visibility(self) -> None:
        node = PitchMapNode()
        ranged = ("high", "percentiles", "invert", "per_voice")
        shown = node.visible_params()
        assert "fold_ratio" not in shown
        assert set(ranged) <= set(shown)
        node.params.set("scale", "fold")
        shown = node.visible_params()
        assert "fold_ratio" in shown
        assert not set(ranged) & set(shown)

    def test_voice_step_octave_ratios(self) -> None:
        plain = PitchMapNode()
        stepped = PitchMapNode()
        stepped.params.set("voice_step", True)
        x = voiced()
        base = plain.evaluate({"x": x}).quantity.value
        out = stepped.evaluate({"x": x}).quantity.value
        np.testing.assert_allclose(out[1] / base[1], 2.0)
        np.testing.assert_allclose(out[2] / base[2], 4.0)
        np.testing.assert_allclose(out[0], base[0])

    def test_quantize_then_step_stays_pure(self) -> None:
        node = PitchMapNode()
        node.params.set("quantize", "octaves")
        node.params.set("voice_step", True)
        node.params.set("step_ratio", (3, 2))
        out = node.evaluate({"x": voiced()}).quantity.value
        octaves = np.log2(out[1] / out[0] / 1.5)
        np.testing.assert_allclose(octaves, np.round(octaves), atol=1e-9)

    def test_step_ratio_below_one_halves(self) -> None:
        plain = PitchMapNode()
        stepped = PitchMapNode()
        stepped.params.set("voice_step", True)
        stepped.params.set("step_ratio", (1, 2))
        x = voiced()
        base = plain.evaluate({"x": x}).quantity.value
        out = stepped.evaluate({"x": x}).quantity.value
        np.testing.assert_allclose(out[1] / base[1], 0.5)

    def test_fold_lands_in_band(self) -> None:
        data = np.array([[-0.3, 5.0, 1200.0, 0.002], [2.0, 70.0, 0.4, 9000.0]])
        x = Array(data * u.G)
        node = PitchMapNode()
        node.params.set("scale", "fold")
        node.params.set("low", 220.0)
        out = node.evaluate({"x": x})
        assert out.quantity.unit == u.Hz
        assert out.shape == data.shape
        assert ((out.quantity.value >= 220.0) & (out.quantity.value < 440.0)).all()
        node.params.set("fold_ratio", (3, 1))
        out = node.evaluate({"x": x}).quantity.value
        assert ((out >= 220.0) & (out < 660.0)).all()
        node.params.set("fold_ratio", (1, 1))
        with pytest.raises(EvaluationError, match="fold ratio"):
            node.evaluate({"x": x})

    def test_fold_then_quantize_and_step(self) -> None:
        node = PitchMapNode()
        node.params.set("scale", "fold")
        node.params.set("quantize", "octaves")
        node.params.set("voice_step", True)
        x = Array(np.array([[3.0, 50.0, 700.0], [3.0, 50.0, 700.0]]) * u.dimensionless_unscaled)
        out = node.evaluate({"x": x}).quantity.value
        np.testing.assert_allclose(out[1] / out[0], 2.0)

    def test_legacy_params(self) -> None:
        node = PitchMapNode()
        out = node.legacy_params(
            {"voice_step": "fifth", "voice_ratio": 2.0, "direction": "down"}
        )
        assert out["voice_step"] is True
        assert out["step_ratio"] == (2, 3)
        assert "voice_ratio" not in out and "direction" not in out
        assert node.legacy_params({"voice_step": "none"})["voice_step"] is False
        assert node.legacy_params(
            {"voice_step": "ratio", "voice_ratio": 1.5}
        )["step_ratio"] == (3, 2)
        pi = node.legacy_params({"voice_step": "ratio", "voice_ratio": 3.14159})
        num, den = pi["step_ratio"]
        assert 1 <= num <= 64 and 1 <= den <= 64
        assert abs(num / den - 3.14159) < 2e-3
        restore_params(node, node.legacy_params(
            {"voice_step": "fifth", "voice_ratio": 2.0, "direction": "down"}
        ), "n")
        assert node.params["step_ratio"].value == (2, 3)
        assert node.params["voice_step"].value is True

    def test_per_voice_changes_result(self) -> None:
        shared = PitchMapNode().evaluate({"x": voiced()}).quantity.value
        node = PitchMapNode()
        node.params.set("per_voice", True)
        own = node.evaluate({"x": voiced()}).quantity.value
        assert not np.allclose(shared, own)
        np.testing.assert_allclose(own[0], own[2])

    def test_level_map_per_voice(self) -> None:
        node = LevelMapNode()
        node.params.set("per_voice", True)
        out = node.evaluate({"x": voiced()}).quantity.value
        np.testing.assert_allclose(out[0], out[1])


class TestHarmonizeNode:
    def test_visible_params_lists_ratio_rows(self) -> None:
        shown = HarmonizeNode().visible_params()
        assert shown is None or {"ratio", "count_by", "offset"} <= set(shown)

    def test_ratio_pair(self) -> None:
        node = HarmonizeNode()
        node.params.set("ratio", (3, 2))
        out = node.evaluate({"f": Array(np.full((3, 5), 100.0) * u.Hz)})
        np.testing.assert_allclose(out.quantity.value[:, 0], [100.0, 150.0, 225.0])

    def test_legacy_params(self) -> None:
        out = HarmonizeNode().legacy_params(
            {"interval": "octave", "ratio": 2.0, "direction": "down"}
        )
        assert out["ratio"] == (1, 2)
        assert "interval" not in out and "direction" not in out

    def test_hz_output(self) -> None:
        out = HarmonizeNode().evaluate({"f": Array(np.full((3, 5), 100.0) * u.Hz)})
        assert out.quantity.unit == u.Hz
        np.testing.assert_allclose(out.quantity.value[:, 0], [100.0, 200.0, 400.0])

    def test_dimensionless_stays_dimensionless(self) -> None:
        out = HarmonizeNode().evaluate({"f": voiced()})
        assert out.quantity.unit == u.dimensionless_unscaled
        assert out.shape == (3, 20)

    def test_refuses_other_units(self) -> None:
        with pytest.raises(EvaluationError, match="Hz or dimensionless"):
            HarmonizeNode().evaluate({"f": Array(np.ones((2, 4)) * u.m)})


class TestVoicedPipeline:
    def test_audify_voices(self) -> None:
        node = AudifyNode()
        node.params.set("sample_rate", 8000)
        node.params.set("duration", 0.1)
        out = node.evaluate({"x": voiced(2)})
        assert out.voices == (2,)
        assert out.shape == (2, 800)

    def test_oscillator_voices(self) -> None:
        node = OscillatorNode()
        node.params.set("sample_rate", 8000)
        node.params.set("duration", 0.1)
        out = node.evaluate({"f": hz(np.full((2, 6), 300.0))})
        assert out.voices == (2,)

    def test_oscillator_mismatch_error(self) -> None:
        node = OscillatorNode()
        with pytest.raises(
            EvaluationError,
            match=r"voice shapes \(3,\) and \(4,\) do not broadcast; ports 'f' and 'a'",
        ):
            node.evaluate({"f": hz(np.full((3, 6), 300.0)), "a": voiced(4, 6)})

    def test_notes_voices(self) -> None:
        node = NotesNode()
        node.params.set("sample_rate", 8000)
        out = node.evaluate({"f": hz(np.full((2, 4), 300.0))})
        assert out.voices == (2,)

    def test_notes_amplitude_broadcasts_to_voices(self) -> None:
        node = NotesNode()
        node.params.set("sample_rate", 8000)
        out = node.evaluate({"f": hz(np.full((2, 4), 300.0)), "a": series(4)})
        assert out.voices == (2,)

    def test_mix_of_voiced_is_unvoiced(self) -> None:
        a = AudioSignal(np.ones((2, 40)) * 0.2, 8000, voices=(2,))
        b = AudioSignal(np.ones((3, 40)) * 0.1, 8000, voices=(3,))
        out = MixNode().evaluate({"x": [a, b]})
        assert out.voices == ()
        assert out.shape == (40,)

    def test_fade_keeps_voices(self) -> None:
        sig = AudioSignal(np.ones((2, 400)), 8000, voices=(2,))
        out = FadeNode().evaluate({"x": sig})
        assert out.voices == (2,)

    def test_exporter_mixes_down(self, tmp_path) -> None:
        node = TestExporter()._node(tmp_path)
        sig = AudioSignal(np.random.default_rng(2).uniform(-1, 1, (3, 400)), 8000, voices=(3,))
        res = node.perform_export(sig)
        assert "3 voices mixed down" in res.message
        back = read_wav(tmp_path / "sound.wav")
        assert back.channels == 1 and back.frames == 400

    def test_snapshot_keeps_voices(self, tmp_path) -> None:
        from _pva.base.nodes.snapshot import load_payload, save_payload

        sig = AudioSignal(np.zeros((2, 3, 50)), 8000, voices=(2, 3))
        node = SnapshotNode(sig)
        assert node.cached_payload.voices == (2, 3)
        back = load_payload(save_payload(tmp_path / "a.npz", sig))
        assert back.voices == (2, 3)
        assert back.shape == (2, 3, 50)


def cube() -> Array:
    return Array(np.arange(24.0).reshape(2, 3, 4) * u.G)


def fast(node, **params):
    """Short, low-rate synthesis so tests stay quick."""
    for name, value in {"sample_rate": 8000, "duration": 0.2, **params}.items():
        if name in {p.name for p in node.params.declared}:
            node.params.set(name, value)
    return node


def _voices(node: VoicesNode, x: Array, **params) -> Array:
    for k, v in params.items():
        node.params.set(k, v)
    return node.evaluate({"x": x})


class TestVoicesNode:
    def test_default_axis_is_zero(self) -> None:
        node = VoicesNode()
        assert node.params["voice_axis"].value == "0"
        assert list(node.params["voice_axis"].choices) == [
            "none", "last", "0", "1", "2", "3", "4", "5"
        ]
        assert node.params["series_order"].value == ""

    def test_axis_one_keeps_the_unit(self) -> None:
        out = _voices(VoicesNode(), cube(), voice_axis="1")
        assert out.shape == (3, 8)
        assert out.quantity.unit == u.G

    def test_none_and_last(self) -> None:
        assert _voices(VoicesNode(), cube(), voice_axis="none").shape == (24,)
        assert _voices(VoicesNode(), cube(), voice_axis="last").shape == (4, 6)

    def test_series_order_reorders(self) -> None:
        arr = np.arange(24.0).reshape(2, 3, 4)
        out = _voices(VoicesNode(), cube(), voice_axis="1", series_order="2,0")
        np.testing.assert_array_equal(out.quantity.value[0], arr[:, 0, :].T.ravel())

    def test_one_d_passes_through(self) -> None:
        x = Array(np.arange(5.0) * u.G)
        out = _voices(VoicesNode(), x)
        assert out.shape == (5,)
        np.testing.assert_array_equal(out.quantity.value, np.arange(5.0))

    def test_errors_surface_as_evaluation_errors(self) -> None:
        for params, message in (
            ({"voice_axis": "4"}, "out of range"),
            ({"voice_axis": "1", "series_order": "0,0"}, "exactly once"),
            ({"voice_axis": "1", "series_order": "a,b"}, "comma-separated ints"),
        ):
            with pytest.raises(EvaluationError, match=message):
                _voices(VoicesNode(), cube(), **params)

    def test_feeds_pitch_map(self) -> None:
        out = _voices(VoicesNode(), cube(), voice_axis="1")
        mapped = PitchMapNode().evaluate({"x": out})
        assert mapped.shape == (3, 8)

    def test_only_voices_declares_the_layout_params(self) -> None:
        for name in SONIFICATION:
            declared = {p.name for p in NODE_REGISTRY.get(name).cls().params.declared}
            if name == "Voices":
                assert {"voice_axis", "series_order"} <= declared
            else:
                assert not ({"voice_axis", "series_order"} & declared), name

    def test_one_d_control_beside_voiced_f(self) -> None:
        f = hz(np.linspace(200.0, 400.0, 10).reshape(2, 5))
        a = Array(np.linspace(0.2, 0.8, 5) * u.dimensionless_unscaled)
        out = fast(OscillatorNode()).evaluate({"f": f, "a": a})
        assert out.voices == (2,)
        out = fast(NotesNode()).evaluate({"f": f, "a": a})
        assert out.voices == (2,)


class TestSpeaker:
    def test_pinned_and_active(self) -> None:
        node = SpeakerNode()
        assert node.cache_policy_pinned == "always"
        assert node.active is True
        node.params.set("active", False)
        assert node.active is False

    def test_mono_unvoiced_passes_through(self) -> None:
        sig = AudioSignal(np.sin(np.linspace(0, 20, 400)) * 0.3, 8000)
        node = SpeakerNode()
        node.params.set("normalize", False)
        out = node.evaluate({"x": sig})
        assert out.voices == () and out.channels == 1
        np.testing.assert_allclose(out.samples, sig.samples)

    def test_mix_voiced_is_unvoiced_mono_at_peak(self) -> None:
        rng = np.random.default_rng(3)
        sig = AudioSignal(rng.uniform(-0.3, 0.3, (3, 400)), 8000, voices=(3,))
        out = SpeakerNode().evaluate({"x": sig})
        assert out.voices == () and out.channels == 1 and out.shape == (400,)
        assert np.max(np.abs(out.samples)) == pytest.approx(0.9, abs=1e-6)

    def test_spread_pans_voices(self) -> None:
        samples = np.zeros((3, 400))
        samples[0, :200] = 0.5
        samples[2, 200:] = 0.5
        sig = AudioSignal(samples, 8000, voices=(3,))
        node = SpeakerNode()
        node.params.set("voices", "spread")
        out = node.evaluate({"x": sig})
        assert out.voices == () and out.shape == (400, 2)
        left, right = out.samples[:, 0], out.samples[:, 1]
        assert np.sum(left[:200] ** 2) > 10 * np.sum(right[:200] ** 2)
        assert np.sum(right[200:] ** 2) > 10 * np.sum(left[200:] ** 2)

    def test_spread_ignored_for_stereo(self) -> None:
        mono = AudioSignal(np.full((3, 400), 0.2), 8000, voices=(3,))
        stereo, _ = audio_stereo(mono)
        node = SpeakerNode()
        node.params.set("voices", "spread")
        out = node.evaluate({"x": stereo})
        assert any("'spread' ignored" in w for w in node.last_warnings)
        assert out.voices == () and out.channels == 2

    def test_gain_without_normalize(self) -> None:
        sig = AudioSignal(np.full(100, 0.4), 8000)
        node = SpeakerNode()
        node.params.set("normalize", False)
        node.params.set("gain", 0.5)
        out = node.evaluate({"x": sig})
        assert np.max(np.abs(out.samples)) == pytest.approx(0.2, abs=1e-6)

    def test_non_audio_input_is_an_error(self) -> None:
        with pytest.raises(EvaluationError):
            SpeakerNode().evaluate({"x": series()})


class TestStereoLayout:
    def test_stereo_has_no_spread_param(self) -> None:
        assert "spread" not in StereoNode().params
