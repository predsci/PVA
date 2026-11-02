"""Tests for base/pathlines.py (pure, synthetic in-memory fields)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base.dataset import VECTOR_COMPONENTS, GridDataset
from _pva.base.errors import EvaluationCancelled, EvaluationError
from _pva.base.geometry import rtp_to_xyz, xyz_to_rtp
from _pva.base.nodes.functions.resample import upsample_line
from _pva.base.pathlines import (
    SequenceField,
    SnapshotField,
    advect,
    rotate_to_xyz,
    resample_by_time,
    travel_times,
)

RU = u.Unit("PSI_rsun")
DAY = u.day
VU = RU / DAY


def _grid(vr=0.0, vt=0.0, vp=0.0, *, r=None, t=None, p=None):
    """A vector grid with velocities (callables of r, t, p or scalars) in
    PSI_rsun/day."""
    r = np.linspace(1.0, 4.0, 13) if r is None else r
    t = np.linspace(0.0, np.pi, 19) if t is None else t
    p = np.linspace(0.0, 2.0 * np.pi, 33) if p is None else p
    rr, tt, pp = np.meshgrid(r, t, p, indexing="ij")

    def comp(c):
        return (c(rr, tt, pp) if callable(c) else np.full(rr.shape, c)) * VU

    return GridDataset(
        r * RU,
        t * u.rad,
        p * u.rad,
        dict(zip(VECTOR_COMPONENTS, (comp(vr), comp(vt), comp(vp)))),
    )


def _snap(ds):
    return SnapshotField.from_grid(ds, r_unit=RU)


def _seq(*grids, times=None):
    times = np.arange(len(grids), dtype=float) if times is None else times
    return SequenceField(lambda k: _snap(grids[k]), np.asarray(times))


def _seeds_rtp(r, t, p):
    return rtp_to_xyz(np.array([r, t, p], dtype=float))


class TestAdvectAnalytic:
    def test_uniform_radial_outflow(self):
        c = 0.5
        seq = _seq(_grid(vr=c))
        seeds = _seeds_rtp([1.5, 2.0], [np.pi / 2, np.pi / 4], [1.0, 3.0])
        t_out = np.linspace(0.0, 2.0, 9)
        xyz = advect(seq, seeds, t_out, substeps=2)
        rtp = np.stack([xyz_to_rtp(xyz[m]) for m in range(2)])  # (M,3,N)
        r0 = np.array([1.5, 2.0])[:, None]
        np.testing.assert_allclose(rtp[:, 0, :], r0 + c * t_out, rtol=1e-6)
        np.testing.assert_allclose(rtp[:, 1, :], np.array([np.pi / 2, np.pi / 4])[:, None] * np.ones(9), atol=1e-6)
        np.testing.assert_allclose(rtp[:, 2, :], np.array([1.0, 3.0])[:, None] * np.ones(9), atol=1e-6)

    def test_solid_body_rotation_across_seam(self):
        omega = 0.25
        r = np.linspace(1.0, 4.0, 13)
        t = np.linspace(0.0, np.pi, 19)  # theta grid nodes include pi/2
        seq = _seq(_grid(vp=lambda rr, tt, pp: omega * rr * np.sin(tt), r=r, t=t))
        p0 = np.array([0.0, 2.0 * np.pi - 0.05, 0.03])
        seeds = _seeds_rtp([2.0] * 3, [t[9]] * 3, p0)
        t_out = np.linspace(0.0, 0.1 / omega * 2, 11)  # omega*T = 0.2
        xyz = advect(seq, seeds, t_out, substeps=4)
        for m in range(3):
            rtp = xyz_to_rtp(xyz[m])
            np.testing.assert_allclose(rtp[0], 2.0, rtol=1e-6)
            np.testing.assert_allclose(rtp[1], t[9], atol=1e-6)
            dphi = np.mod(rtp[2] - (p0[m] + omega * t_out) + np.pi, 2 * np.pi) - np.pi
            np.testing.assert_allclose(dphi, 0.0, atol=1e-6)

    def test_time_dependence_piecewise_linear(self):
        c0, c1, T = 0.25, 0.5, 2.0
        seq = _seq(_grid(vr=c0), _grid(vr=c1), times=[0.0, T])
        seeds = _seeds_rtp([2.0], [np.pi / 2], [1.0])
        t_out = np.array([0.0, T])
        xyz = advect(seq, seeds, t_out, substeps=4)
        r_end = xyz_to_rtp(xyz[0])[0, -1]
        # v(t) = c0 + (c1-c0) t/T  ->  r(T) = r0 + (c0 + c1) T / 2
        assert r_end == pytest.approx(2.0 + (c0 + c1) * T / 2, rel=1e-8)

    def test_backward_reverses_forward(self):
        seq = _seq(_grid(vr=0.25))
        seeds = _seeds_rtp([2.0], [np.pi / 2], [1.0])
        fwd = advect(seq, seeds, np.linspace(0, 1, 5), substeps=2)
        end = fwd[:, :, -1].T
        bwd = advect(seq, end, np.linspace(1, 0, 5), substeps=2)
        np.testing.assert_allclose(bwd[:, :, ::-1], fwd, atol=1e-6)


class TestAdvectEdges:
    def test_domain_exit_nan_onward(self):
        seq = _seq(_grid(vr=1.0))
        seeds = _seeds_rtp([3.0, 1.5], [np.pi / 2] * 2, [1.0, 1.0])
        t_out = np.linspace(0.0, 2.0, 9)
        xyz = advect(seq, seeds, t_out, substeps=2)
        r = np.stack([xyz_to_rtp(np.nan_to_num(xyz[m], nan=1.0))[0] for m in range(2)])
        nan0 = np.isnan(xyz[0, 0])
        assert nan0[-1] and not nan0[0]
        first = int(np.argmax(nan0))
        assert nan0[first:].all() and not nan0[:first].any()
        assert (r[0, :first] <= 4.0 + 1e-9).all()
        assert not np.isnan(xyz[1]).any()

    def test_clamped_beyond_sequence(self):
        seq = _seq(_grid(vr=0.25), _grid(vr=0.5), times=[0.0, 1.0])
        seeds = _seeds_rtp([1.5], [np.pi / 2], [1.0])
        t_out = np.array([0.0, 1.0, 2.0])
        xyz = advect(seq, seeds, t_out, substeps=2)
        r = xyz_to_rtp(xyz[0])[0]
        assert r[2] - r[1] == pytest.approx(0.5 * 1.0, rel=1e-8)

    def test_check_propagates_cancel(self):
        seq = _seq(_grid(vr=0.25))
        calls = []

        def check():
            calls.append(1)
            if len(calls) == 3:
                raise EvaluationCancelled("stop")

        with pytest.raises(EvaluationCancelled):
            advect(
                seq,
                _seeds_rtp([2.0], [1.0], [1.0]),
                np.linspace(0, 1, 5),
                substeps=2,
                check=check,
            )
        assert len(calls) == 3

    def test_at_most_two_snapshots_resident(self):
        grids = [_grid(vr=0.25 * (k + 1)) for k in range(5)]
        seq = _seq(*grids, times=np.arange(5.0))
        seen = []
        orig = seq._get

        def spy(k):
            out = orig(k)
            seen.append(len(seq._loaded))
            return out

        seq._get = spy
        advect(
            seq, _seeds_rtp([1.5], [np.pi / 2], [1.0]), np.linspace(0, 4, 9), substeps=2
        )
        assert max(seen) <= 2
        assert seq.loads == 5  # each snapshot loaded once, then evicted
        assert len(seq.loaded) <= 2

    def test_seed_exactly_on_phi_edges(self):
        seq = _seq(_grid(vr=0.25))
        seeds = _seeds_rtp([2.0, 2.0], [np.pi / 2] * 2, [0.0, 2 * np.pi - 1e-9])
        xyz = advect(seq, seeds, np.linspace(0, 1, 3), substeps=1)
        assert np.isfinite(xyz).all()

    def test_two_samples_one_substep(self):
        seq = _seq(_grid(vr=0.25))
        xyz = advect(
            seq, _seeds_rtp([2.0], [np.pi / 2], [1.0]), np.array([0.0, 1.0]), substeps=1
        )
        assert xyz.shape == (1, 3, 2)
        assert xyz_to_rtp(xyz[0])[0, 1] == pytest.approx(2.25)

    def test_all_seeds_outside_domain(self):
        seq = _seq(_grid(vr=0.25))
        seeds = _seeds_rtp([9.0, 10.0], [np.pi / 2] * 2, [1.0, 1.0])
        xyz, speed = advect(
            seq, seeds, np.linspace(0, 1, 4), substeps=1, return_speed=True
        )
        assert np.isnan(xyz).all() and np.isnan(speed).all()

    def test_speed_last_sample(self):
        seq = _seq(_grid(vr=0.5))
        xyz, speed = advect(
            seq,
            _seeds_rtp([2.0], [np.pi / 2], [1.0]),
            np.linspace(0, 1, 3),
            substeps=1,
            return_speed=True,
        )
        np.testing.assert_allclose(speed, 0.5, rtol=1e-6)


class TestPhiPadding:
    @staticmethod
    def _vp_field(p):
        omega = 0.25
        r = np.linspace(1.0, 4.0, 7)
        t = np.linspace(0.0, np.pi, 19)
        ds = _grid(vp=lambda rr, tt, pp: omega * rr * np.sin(tt) + 0 * pp, r=r, t=t, p=p)
        return _snap(ds)

    @pytest.mark.parametrize(
        "p",
        [
            np.linspace(0.0, float(np.float32(2 * np.pi)), 17),
            np.concatenate(
                [[-0.2], np.linspace(0.0, 2 * np.pi, 17)[:-1] + 0.2, [2 * np.pi + 0.2]]
            ),
            np.linspace(0.0, 6.0, 25),
        ],
        ids=["float32-closed", "ghost-both-ends", "short-of-2pi"],
    )
    def test_continuous_across_seam(self, p):
        field = self._vp_field(p)
        for phi in (0.0, 1e-3, 6.2, 2 * np.pi - 1e-3, 6.283):
            xyz = _seeds_rtp([2.0], [np.pi / 2], [phi % (2 * np.pi)])
            v = field.velocity_xyz(xyz)
            assert np.isfinite(v).all()
            # solid-body v_phi = 0.25 * 2 * sin(pi/2) = 0.5 along +phi
            np.testing.assert_allclose(
                v[:, 0], [-0.5 * np.sin(phi), 0.5 * np.cos(phi), 0.0], atol=1e-6
            )


class TestFromGrid:
    def test_missing_component_raises(self):
        ds = _grid(vr=1.0)
        ds2 = GridDataset(ds.r, ds.t, ds.p, {"values_r": ds.values["values_r"]})
        with pytest.raises(EvaluationError, match="missing"):
            SnapshotField.from_grid(ds2, r_unit=RU)

    def test_speed_unit_converted(self):
        ds = _grid(vr=1.0)
        km = GridDataset(
            ds.r,
            ds.t,
            ds.p,
            {k: v.to(u.km / u.s) for k, v in ds.values.items()},
        )
        field = SnapshotField.from_grid(km, r_unit=RU)
        v = field.velocity_xyz(_seeds_rtp([2.0], [np.pi / 2], [1.0]))
        assert np.linalg.norm(v) == pytest.approx(1.0, rel=1e-5)
        assert field.v_unit == u.km / u.s


class TestTravelTimes:
    def test_constant_speed_uniform(self):
        xyz = np.array([[0.0, 1.0, 3.0, 6.0], [0, 0, 0, 0], [0, 0, 0, 0]])
        t = travel_times(xyz, np.full(3, 2.0), stall=0.0)
        np.testing.assert_allclose(t, [0.0, 0.5, 1.5, 3.0])

    def test_stall_is_inf_onward(self):
        xyz = np.array([[0.0, 1.0, 2.0, 3.0], [0, 0, 0, 0], [0, 0, 0, 0]])
        t = travel_times(xyz, np.array([1.0, 0.0, 1.0]), stall=0.0)
        assert t[0] == 0 and t[1] == 1.0
        assert np.isinf(t[2]) and np.isinf(t[3])

    def test_resample_nan_past_reach_and_exact_before(self):
        xyz = np.array([[0.0, 1.0, 2.0, 3.0], [0, 0, 0, 0], [0, 0, 0, 0]])
        t = np.array([0.0, 1.0, np.inf, np.inf])
        out, vals = resample_by_time(
            xyz, {"a": np.array([0.0, 10.0, 20.0, 30.0])}, t, np.array([0.0, 0.5, 1.0, 1.5])
        )
        np.testing.assert_allclose(out[0, :3], [0.0, 0.5, 1.0])
        assert np.isnan(out[:, 3]).all()
        np.testing.assert_allclose(vals["a"][:3], [0.0, 5.0, 10.0])
        assert np.isnan(vals["a"][3])

    def test_repeated_point_dropped(self):
        xyz = np.array([[0.0, 1.0, 1.0, 2.0], [0, 0, 0, 0], [0, 0, 0, 0]])
        t = travel_times(xyz, np.array([1.0, np.nan, 1.0]), stall=0.0)
        assert t[1] == t[2] == 1.0
        out, _ = resample_by_time(xyz, {}, t, np.array([0.0, 1.0, 2.0]))
        np.testing.assert_allclose(out[0], [0.0, 1.0, 2.0])


def test_upsample_line_unchanged_by_refactor():
    pts = np.array([[0.0, 1.0, 3.0], [0.0, 2.0, 2.0], [0.0, 0.0, 1.0]])
    xyz, vals = upsample_line(pts, {"v": np.array([0.0, 1.0, 3.0])}, 2, "linear")
    np.testing.assert_allclose(xyz[0], [0.0, 0.5, 1.0, 2.0, 3.0])
    np.testing.assert_allclose(vals["v"], [0.0, 0.5, 1.0, 2.0, 3.0])


def test_rotate_to_xyz_matches_pyvisual():
    from pyvisual.utils.geometry import cartesian_to_spherical_vec

    rng = np.random.default_rng(3)
    v = rng.normal(size=(3, 20))
    t = rng.uniform(0.1, 3.0, 20)
    p = rng.uniform(0, 2 * np.pi, 20)
    expected = np.stack(cartesian_to_spherical_vec(v[0], v[1], v[2], t, p))
    np.testing.assert_allclose(rotate_to_xyz(v, t, p), expected, atol=1e-12)
