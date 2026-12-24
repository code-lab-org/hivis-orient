"""Reliability-calibrated fusion: curve calibration, axial evidence, class B, GeoCalib
corrections, yaw-free pitch bounds, E1 mixtures, and fitting the table from known yaws."""
import numpy as np
import pandas as pd
import pytest

from hivis_orient.evidence.base import Evidence, GeometryPrior
from hivis_orient.evidence.gravity import truncate_pitch
from hivis_orient.evidence.illumination_stats import profile_rss
from hivis_orient.evidence.metadata_prior import Directive, directive_ll, reliability_kind
from hivis_orient.evidence.pitch_bounds import yaw_free_bounds
from hivis_orient.evidence.shadow_vp import yaw_loglik
from hivis_orient.fusion.calibrate import CalibResult
from hivis_orient.fusion.posterior import fuse, sense_margin
from hivis_orient.fusion.reliability import (CurveParams, DirectiveParams, GeometryCorrection, Reliability,
                                             aspect_class, context_bin)
from hivis_orient.geometry.camera import Camera
from hivis_orient.geometry.circular import angdiff, vonmises_ll, yaw_grid

GRID = yaw_grid(1.0)
PRIOR = GeometryPrior(-10, 5, 0, 2, 75, 15, "geocalib")
# a table that uses every curve as given: no tempering, small outlier share
PLAIN = Reliability(curves={k: {"*": CurveParams(sd=0.0, eps=0.05)} for k in (
    "E4_illumination_stats.glare", "E4_illumination_stats.shadow_neg", "E5_shadow_vp", "E7_skyline_dem")}
    | {"E4_illumination_stats.shadow_pos": {"*": CurveParams(use=False)}})


def axial_ll(mu, sd=6.0):
    return np.logaddexp(vonmises_ll(GRID, mu, sd), vonmises_ll(GRID, mu + 180, sd))


# ---------------------------------------------------------------- curve calibration
def test_curve_params_bound_a_confident_curve():
    ll = vonmises_ll(GRID, 100, 2.0) * 50                 # absurdly confident
    for eps in (0.05, 0.3):
        out = CurveParams(eps=eps).apply(ll, GRID)
        assert out.min() >= np.log(eps) - 1e-9           # the outlier share bounds the penalty
        assert np.argmax(out) == 100
    assert CurveParams(use=False).apply(ll, GRID) is None
    wide = CurveParams(sd=20.0, eps=0.0).apply(ll, GRID)
    assert wide[100 + 20] > np.log(0.3)                 # 20 deg off is no longer ruled out


def test_e5_is_exactly_axial():
    rng = np.random.default_rng(0)
    segs = [rng.uniform(0, 300, (8, 4)) for _ in range(6)]
    ll = yaw_loglik(segs, np.linspace(120, 220, 6), GRID, GeometryPrior(-15, 3, 1.0, 1, 70, 5), 360, 240)
    assert np.allclose(ll, np.roll(ll, 180), atol=1e-6)


def test_shadow_sign_components():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1, 200))
    Z = np.ones((200, 1))
    y = -0.8 * x[0] + 0.1 * rng.normal(size=200)
    rss_pos, b = profile_rss(y, x, Z, sign=1)
    rss_neg, _ = profile_rss(y, x, Z, sign=-1)
    assert b[0] < 0 and rss_neg[0] < 0.2 * rss_pos[0]


# ---------------------------------------------------------------- fusion and classes
def test_axial_cue_cannot_confirm_a_direction():
    """E5 agrees with both senses; a weak non-axial cue must not make the result class B."""
    e5 = Evidence("E5_shadow_vp", True, axial_ll(100), axial=True)
    # informative and agreeing, but it barely prefers one sense to the other
    glare = axial_ll(100, 20) + 0.3 * vonmises_ll(GRID, 100, 60)
    e4 = Evidence("E4_illumination_stats", True, glare, components={"glare": glare})
    est = fuse(GRID, [e5, e4], None, PRIOR, reliability=PLAIN)
    assert est.confidence == "C"
    assert est.p_flip > 0.1
    assert any("direction is uncertain" in f for f in est.flags)
    assert est.modules["E5_shadow_vp"].get("axial") and "sense_margin_nats" not in est.modules["E5_shadow_vp"]


def test_class_b_needs_a_sense_cue():
    e5 = Evidence("E5_shadow_vp", True, axial_ll(100), axial=True)
    glare = vonmises_ll(GRID, 105, 25) * 3
    e4 = Evidence("E4_illumination_stats", True, glare, components={"glare": glare})
    est = fuse(GRID, [e5, e4], None, PRIOR, reliability=PLAIN)
    assert est.confidence == "B" and angdiff(est.yaw, 100) < 10 and est.p_flip <= 0.1
    assert sense_margin(est.evidence[1].ll_yaw, GRID, est.yaw) >= 1.0


def test_contradicting_sense_blocks_class_b():
    e5 = Evidence("E5_shadow_vp", True, axial_ll(100), axial=True)
    glare = vonmises_ll(GRID, 105, 25) * 3
    e4 = Evidence("E4_illumination_stats", True, glare, components={"glare": glare})
    e7 = Evidence("E7_skyline_dem", True, vonmises_ll(GRID, 282, 25) * 2)
    est = fuse(GRID, [e5, e4, e7], None, PRIOR, reliability=PLAIN)
    assert est.confidence == "C"
    assert any("favours the opposite direction" in f for f in est.flags)


def test_unused_component_is_left_out():
    pos = vonmises_ll(GRID, 280, 20) * 5                # the shadow sign the data contradict
    neg = vonmises_ll(GRID, 100, 20) * 5
    e4 = Evidence("E4_illumination_stats", True, pos + neg, components={"shadow_pos": pos, "shadow_neg": neg})
    est = fuse(GRID, [e4], None, PRIOR, reliability=PLAIN)
    assert angdiff(est.yaw, 100) < 5
    used = est.evidence[0].params["reliability"]
    assert used["shadow_pos"]["use"] is False and used["shadow_neg"]["use"] is True


def test_module_widening_is_kept():
    """E7's own lens-sensitive widening survives a narrower fitted systematic error."""
    sharp = vonmises_ll(GRID, 120, 1.0)
    e7 = Evidence("E7_skyline_dem", True, sharp, params={"systematic_sd_deg": 15.0})
    est = fuse(GRID, [e7], None, PRIOR, reliability=PLAIN)
    assert est.evidence[0].params["reliability"]["sd"] == 15.0


def test_context_bins():
    assert context_bin("E4_illumination_stats.glare", {"sky_frac": 0.3}) == "sky>15%"
    assert context_bin("E5_shadow_vp", {"e5_n_segments": 50}) == "seg<150"
    assert context_bin("E7_skyline_dem", {"e7_lens_robust": False}) == "lens_sensitive"
    rel = Reliability(curves={"E5_shadow_vp": {"*": CurveParams(eps=0.4), "seg<150": CurveParams(eps=0.9)}})
    assert rel.curve("E5_shadow_vp", "seg<150").eps == 0.9
    assert rel.curve("E5_shadow_vp", "seg>600").eps == 0.4          # pooled fallback
    assert rel.curve("E7_skyline_dem", "robust").sd == 3.0          # built-in default


def test_reliability_round_trip(tmp_path):
    from hivis_orient.fusion.reliability import load
    rel = Reliability(curves={"E5_shadow_vp": {"*": CurveParams(tau=0.5, sd=8, eps=0.3, n=40)}},
                      geometry=GeometryCorrection(pitch_slope=1.0, pitch_offset=-5.0), source="test")
    p = rel.save(tmp_path / "r.json")
    back = load(str(p))
    assert back.curve("E5_shadow_vp").tau == 0.5 and back.geometry.pitch(0.0) == -5.0
    assert load(str(tmp_path / "missing.json")).source == "defaults"


# ---------------------------------------------------------------- geometry priors
def test_geocalib_correction():
    g = GeometryCorrection()
    assert g.pitch(-10.0) == pytest.approx(0.92 * -10 - 9.1)
    assert aspect_class(720, 405) == "16:9" and aspect_class(720, 540) == "4:3" and aspect_class(720, 468) == "3:2"
    # a narrow GeoCalib HFOV is pulled toward the hardware mean
    assert 70 < g.hfov(55.0, "16:9") < 85 and g.hfov(55.0, "unknown") > 60


def test_truncate_pitch():
    p = GeometryPrior(-20.0, 8.0, 0, 2, 75, 15, "geocalib")
    t = truncate_pitch(p, -12.0, None)
    assert t.pitch > -12.0 and t.pitch_sd < 8.0
    assert truncate_pitch(p, None, None) == p
    far = truncate_pitch(p, 60.0, None)
    assert far.pitch == 60.0 and far.pitch_sd == 1.0


def _horizon_scene(true_pitch=0.0, hfov=60.0, w=360, h=240, sky_margin=10, water_margin=8):
    cam = Camera.from_hfov(0, true_pitch, 0, hfov, w, h)
    rows = np.arange(h)
    el = np.array([np.degrees(np.arcsin(cam.pixel_rays(np.array([[w / 2, v]]))[0, 2])) for v in rows])
    sky = np.zeros((h, w), bool)
    water = np.zeros((h, w), bool)
    sky[el > 1.0 + 0.01 * sky_margin] = True       # sky down to ~1 deg above the horizon
    water[el < -0.5 - 0.01 * water_margin] = True  # water from ~0.6 deg below it
    return sky, water, np.zeros((h, w), bool)


def test_yaw_free_bounds_catch_a_steep_and_a_shallow_prior():
    sky, water, ov = _horizon_scene()
    steep = yaw_free_bounds(sky, np.zeros_like(sky), ov, -15.0, 0.0, 60.0, 1.0)
    assert steep["pitch_min_deg"] is not None and steep["pitch_min_deg"] > -15.0 + 10
    shallow = yaw_free_bounds(np.zeros_like(sky), water, ov, 15.0, 0.0, 60.0, 1.0)
    assert shallow["pitch_max_deg"] is not None and shallow["pitch_max_deg"] < 15.0 - 10
    ok = yaw_free_bounds(sky, water, ov, 0.0, 0.0, 60.0, 1.0)
    assert ok["pitch_min_deg"] <= 0.0 <= ok["pitch_max_deg"] and not ok["conflict"]


# ---------------------------------------------------------------- E1 directives
def test_directive_mixture_and_kinds():
    rel = Reliability(directives={"cardinal": DirectiveParams(30.0, 0.25)})
    ll, sd, eps = directive_ll(GRID, 0.0, 25.0, "cardinal", rel)
    assert sd == 30.0 and eps == 0.25 and ll.min() >= np.log(0.25) - 1e-9 and np.argmax(ll) == 0
    assert reliability_kind(Directive("downstream", None, 45, "name: Downstream View")) == "name_stream"
    assert reliability_kind(Directive("upstream", None, 35, "looking upstream")) == "stream"
    assert reliability_kind(Directive("bank_left", None, 60, "from left bank")) == "bank"


# ---------------------------------------------------------------- calibration gates
def test_wants_more_data():
    cam = Camera.from_hfov(100, -5, 0, 70, 720, 405)
    track_only = CalibResult(False, cam, n_inliers=9,
                             gates={"consistency": True, "null": True, "tracked": False, "rms_ok": True})
    assert track_only.wants_more_data
    null_failed = CalibResult(False, cam, n_inliers=9,
                              gates={"consistency": True, "null": False, "tracked": False, "rms_ok": True})
    assert not null_failed.wants_more_data
    loose = CalibResult(False, cam, n_inliers=9,
                        gates={"consistency": False, "null": None, "tracked": True, "rms_ok": False})
    assert not loose.wants_more_data
    assert not CalibResult(True, cam, n_inliers=30, gates={"tracked": True}).wants_more_data


# ---------------------------------------------------------------- fitting from known yaws
def _epochs(n=120, seed=0, wrong=0.3):
    from hivis_orient.evaluate import EpochData
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        truth = float(rng.uniform(0, 360))
        mu = truth if rng.uniform() > wrong else float(rng.uniform(0, 360))
        glare = vonmises_ll(GRID, mu + rng.normal(0, 10), 8.0) * 3
        d = {"camera": {"camId": f"c{i}"}, "epoch": {"index": 0, "native_size": [720, 405]},
             "context": {"sky_frac": 0.1, "e5_n_segments": 300},
             "evidence": {"E2E3_sun_glint_calibration": {"accepted": True, "camera": {"yaw": truth}},
                          "E6_gravity": {"method": "geocalib"}}}
        e = EpochData(f"c{i}", 0, d, curves={"E4_illumination_stats": glare,
                                            "E4_illumination_stats.glare": glare,
                                            "E4_illumination_stats.shadow_pos": vonmises_ll(GRID, truth + 180, 20),
                                            "E4_illumination_stats.shadow_neg": vonmises_ll(GRID, truth, 20),
                                            "E5_shadow_vp": axial_ll(truth, 10)},
                      grid=GRID, truth=truth, truth_source="calibration")
        out.append(e)
    return out


def test_fit_curve_finds_the_outlier_share_and_rejects_noise():
    from hivis_orient.evaluate import fit_curve
    eps = _epochs()
    p = fit_curve([e.curves["E4_illumination_stats.glare"] for e in eps], GRID, np.array([e.truth for e in eps]))
    assert p.use and 0.15 <= p.eps <= 0.45 and p.sd >= 3
    rng = np.random.default_rng(3)
    noise = [vonmises_ll(GRID, rng.uniform(0, 360), 10) * 3 for _ in eps]
    assert not fit_curve(noise, GRID, np.array([e.truth for e in eps])).use


def test_fit_reliability_turns_off_the_wrong_shadow_sign_and_evaluates():
    from hivis_orient.evaluate import evaluate, fit_reliability
    eps = _epochs()
    rel = fit_reliability(eps)
    assert not rel.curve("E4_illumination_stats.shadow_pos", "sky2-15%").use
    assert rel.curve("E4_illumination_stats.shadow_neg", "sky2-15%").use
    df = evaluate(eps, None, folds=3)
    assert len(df) == len(eps) and set(df["class"]) <= {"B", "C"}
    # the earlier rules used the wrong shadow sign: the new fusion flips less often
    assert (df["err"] < 20).mean() > (df["legacy_err"] < 20).mean()
    assert (df["err"] > 135).sum() < (df["legacy_err"] > 135).sum()


# ---------------------------------------------------------------- reviewed positions
def test_reviewed_position_and_co_located(tmp_path):
    from hivis_orient.reviews import reviewed_position
    p = tmp_path / "rev.csv"
    pd.DataFrame([{"camId": "A", "epoch": "", "azimuth_deg": 90, "lat": 40.0001, "lng": -100.0002},
                  {"camId": "C", "epoch": "epoch1", "azimuth_deg": "", "lat": 41.5, "lng": -101.5}]).to_csv(p, index=False)
    cams = [{"camId": "A", "lat": 40.0, "lng": -100.0}, {"camId": "B", "lat": 40.0, "lng": -100.00001},
            {"camId": "D", "lat": 40.1, "lng": -100.0}]
    assert reviewed_position("A", 40.0, -100.0, cams, str(p))[2] == "reviewed position"
    lat, lng, src = reviewed_position("B", 40.0, -100.00001, cams, str(p))
    assert (lat, lng) == (40.0001, -100.0002) and "co-located camera A" in src
    assert reviewed_position("D", 40.1, -100.0, cams, str(p)) is None
    assert reviewed_position("C", 41.0, -101.0, None, str(p))[:2] == (41.5, -101.5)   # an epoch's row


# ---------------------------------------------------------------- targeted re-sampling
def test_targeted_frames_picks_predicted_days(monkeypatch, tmp_path):
    from hivis_orient.config import Settings
    from hivis_orient.ingest import sampler
    days = pd.date_range("2026-03-01", "2026-03-10", freq="D")
    daily = pd.DataFrame({"cloud_mean": [5.0] * 9 + [90.0]}, index=[d.date() for d in days])
    times = pd.DatetimeIndex([t for d in days for t in pd.date_range(d + pd.Timedelta(hours=14),
                                                                     d + pd.Timedelta(hours=23), freq="15min")],
                             tz="UTC")
    files = np.array([f"cam___{t:%Y-%m-%dT%H-%M-%SZ}.jpg" for t in times], dtype=object)
    monkeypatch.setattr(sampler, "sampling_window", lambda cam, s: (times[0], times[-1]))
    monkeypatch.setattr(sampler, "daily_weather", lambda *a, **k: daily)
    monkeypatch.setattr(sampler, "_listing", lambda *a, **k: (files, times))

    def fake_download(http, items, workers=8, progress=True):
        for _, path in items:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
        return []
    monkeypatch.setattr(sampler, "download_many", fake_download)
    s = Settings(data_dir=tmp_path, output_dir=tmp_path / "out")
    cam = {"camId": "cam", "tz": "America/Denver", "lat": 39.5, "lng": -105.0}
    in_view = lambda az, el: (az > 150) & (az < 190) & (el > 0)          # noqa: E731 - sun near the south
    exclude = {days[0].date()}
    out = sampler.targeted_frames(cam, s, None, None, None, in_view, days[0].date(), days[-1].date(),
                                  exclude, max_days=4)
    assert out["resampled"].all() and out["date_local"].nunique() == 4
    assert days[0].date() not in set(out["date_local"]) and days[-1].date() not in set(out["date_local"])
    hit = in_view(out["sun_az"].to_numpy(), out["sun_el"].to_numpy())
    assert hit.sum() >= 8 and (~hit).sum() >= 1          # predicted frames plus their neighbours
