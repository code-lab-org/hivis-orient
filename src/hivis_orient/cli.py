"""Command-line interface: ``hivis-orient <command>``."""
from __future__ import annotations

import argparse
import logging
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from .batch import PTZ_PATTERN
from .config import Settings
from .geometry.circular import angdiff

WEST_RELIEF = {"AK", "AZ", "CA", "CO", "ID", "MT", "NM", "NV", "OR", "UT", "WA", "WY"}


def _read_cams(args) -> list[str]:
    cams = list(args.cam_ids or [])
    if getattr(args, "cams", None):
        cams += [ln.split("#")[0].strip() for ln in Path(args.cams).read_text(encoding="utf-8").splitlines()]
    return [c for c in cams if c]


def cmd_catalog(args, s: Settings):
    from .api.nims import NimsClient
    from .evidence.metadata_prior import parse_description, stated_azimuth
    df = NimsClient(s).catalog()
    df["stated_azimuth_deg"] = df["camDesc"].fillna("").map(stated_azimuth)
    df["direction_phrases"] = df["camDesc"].fillna("").map(lambda d: ";".join(x.kind for x in parse_description(d)))
    out = s.data_dir / "catalog.parquet"
    df.to_parquet(out, index=False)
    df.to_csv(s.data_dir / "catalog.csv", index=False)
    print(f"{len(df)} cameras -> {out}")
    print(f"  with explicit cardinal direction in description: {df['stated_azimuth_deg'].notna().sum()}")
    print(f"  with any direction phrase: {(df['direction_phrases'] != '').sum()}")


def select_pilot(df: pd.DataFrame, n: int = 25, seed: int = 0) -> pd.DataFrame:
    now = pd.Timestamp.now(tz="UTC")
    d = df[(df["newestImageDT"] > now - pd.Timedelta(days=14))
           & (df["createdDate"] < now - pd.Timedelta(days=240))
           & df["nwisId"].notna() & (df["hideCam"] != True)  # noqa: E712
           & df["lat"].notna()].copy()
    d = d[~d["camDesc"].fillna("").str.contains(PTZ_PATTERN, case=False, regex=True)]
    rng = np.random.default_rng(seed)
    picks: list[str] = []
    reasons: dict[str, str] = {}

    def take(pool: pd.DataFrame, k: int, why: str):
        pool = pool[~pool["camId"].isin(picks)]
        if pool.empty:
            return
        # spread across latitude: sort and take evenly spaced after a random shuffle
        pool = pool.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).sort_values("lat")
        idx = np.linspace(0, len(pool) - 1, min(k, len(pool))).round().astype(int)
        for c in pool["camId"].iloc[idx]:
            picks.append(c)
            reasons[c] = why

    take(d[d["stated_azimuth_deg"].notna()], round(n * 0.4), "stated cardinal direction (validation proxy)")
    take(d[d["direction_phrases"].str.contains("stream")], round(n * 0.2), "up/downstream phrase")
    take(d[d["stateAbrv"].isin(WEST_RELIEF)], round(n * 0.2), "western relief / sky")
    take(d, n - len(picks), "random (latitude-stratified)")
    out = d.set_index("camId").loc[picks].reset_index()
    out["pilot_reason"] = out["camId"].map(reasons)
    return out


def cmd_pilot(args, s: Settings):
    cat = s.data_dir / "catalog.parquet"
    if not cat.exists():
        cmd_catalog(args, s)
    df = pd.read_parquet(cat)
    pilot = select_pilot(df, args.n, args.seed)
    out = Path(args.out)
    lines = [f"{r.camId}  # {r.stateAbrv} | {r.pilot_reason} | {' '.join(str(r.camDesc).split())[:70]}" for r in pilot.itertuples()]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(pilot)} pilot cameras -> {out}")


def cmd_fetch(args, s: Settings):
    from .api.nims import NimsClient
    from .ingest.sampler import fetch_camera, summarize_manifest
    nims = NimsClient(s)
    for cid in _read_cams(args):
        try:
            cam = nims.camera(cid)
            if cam is None:
                raise ValueError(f"unknown camId {cid}")
            print(cid, summarize_manifest(fetch_camera(cam, s, nims, refresh=args.refresh)))
        except Exception as e:  # noqa: BLE001 - keep going in batch mode
            logging.error("%s failed: %s", cid, e)


def cmd_analyze(args, s: Settings):
    from .pipeline import analyze_camera
    from .report.writer import summary_rows
    failures = []
    for cid in _read_cams(args):
        try:
            res = analyze_camera(cid, s, use_prior=not args.no_metadata_prior, refresh=args.refresh,
                                 make_plots=not args.no_plots)
            for r in res:
                e = r.get("estimate")
                if e:
                    print(f"{cid} epoch {r['epoch']['index']}: az {e['azimuth_deg']:.1f} "
                          f"[{e['azimuth_ci95_deg'][0]:.0f},{e['azimuth_ci95_deg'][1]:.0f}] "
                          f"el {e['elevation_deg']:.1f} hfov {e['hfov_deg']:.0f} class {e['confidence']}")
                else:
                    print(f"{cid} epoch {r['epoch']['index']}: skipped (insufficient clear frames)")
        except Exception as e:  # noqa: BLE001 - keep going in batch mode
            failures.append((cid, repr(e)))
            logging.error("%s failed: %s\n%s", cid, e, traceback.format_exc())
    df = summary_rows(s.output_dir)
    if not df.empty:
        df.to_csv(s.output_dir / "summary.csv", index=False)
        print(f"summary -> {s.output_dir / 'summary.csv'} ({len(df)} rows)")
    if failures:
        pd.DataFrame(failures, columns=["camId", "error"]).to_csv(s.output_dir / "failures.csv", index=False)
        print(f"{len(failures)} failures -> {s.output_dir / 'failures.csv'}")


def cmd_batch(args, s: Settings):
    """Resumable multi-process run over a camera list or every eligible camera in the catalog."""
    from .batch import BatchOptions, eligible_cameras, estimate_cost, free_gb, plan, run_batch
    cams = _read_cams(args)
    if not cams:
        cat = s.data_dir / "catalog.parquet"
        if args.refresh_catalog or not cat.exists():
            cmd_catalog(args, s)
        df = eligible_cameras(pd.read_parquet(cat), args.active_days, args.min_history_days,
                              args.states.split(",") if args.states else None)
        cams = df["camId"].tolist()
        print(f"{len(cams)} eligible cameras in the catalog (images in the last {args.active_days} days, "
              f"located, not hidden, not PTZ" + (f", >= {args.min_history_days} days of history" if
                                                  args.min_history_days else "") + ")")
    if args.limit and len(cams) > args.limit:
        rng = np.random.default_rng(args.seed)
        cams = sorted(rng.choice(cams, args.limit, replace=False).tolist())
    if args.list:
        Path(args.list).write_text("\n".join(cams) + "\n", encoding="utf-8")
        print(f"camera list -> {args.list}")
    todo, done, skipped = plan(cams, s, args.force, args.retry_failed)
    cost = estimate_cost(len(todo), args.workers, args.keep_images)
    print(f"to run: {len(todo)} (done {len(done)}, failed earlier {len(skipped)}); estimate with "
          f"{args.workers} workers: ~{cost['hours']} h, ~{cost['disk_gb']} GB kept "
          f"(+ ~{cost['peak_image_gb']} GB frames at a time); {free_gb(s.data_dir):.0f} GB free", flush=True)
    if args.dry_run:
        return
    run_batch(cams, s, args.workers, BatchOptions(use_prior=not args.no_metadata_prior,
                                                  make_plots=not args.no_plots, keep_images=args.keep_images),
              force=args.force, retry_failed=args.retry_failed, min_free_gb=args.min_free_gb)


def cmd_summarize(args, s: Settings):
    from .report.writer import summary_rows
    df = summary_rows(s.output_dir)
    if df.empty:
        print(f"no results in {s.output_dir}")
        return
    df.to_csv(s.output_dir / "summary.csv", index=False)
    print(df.to_string(max_colwidth=40))


def cmd_validate(args, s: Settings):
    """Compare estimates with proxies: reviewed azimuths (reviews/orientation_reviews.csv),
    cardinal words in camDesc, and up/downstream phrases combined with the NHD flow bearing.
    The last two are coarse (+-45 deg at best), so a disagreement on a class-A camera
    warrants a visual check rather than counting as an error."""
    from .report.writer import summary_rows
    df = summary_rows(s.output_dir)
    if df.empty:
        print(f"no results in {s.output_dir}")
        return
    out = []
    for proxy in ("reviewed_azimuth_deg", "stated_azimuth_deg", "stream_azimuth_deg"):
        if proxy not in df:
            continue
        v = df[df[proxy].notna() & df["azimuth_deg"].notna()].copy()
        if v.empty:
            continue
        v["proxy"] = proxy.replace("_azimuth_deg", "")
        v["proxy_azimuth_deg"] = v[proxy]
        v["err"] = angdiff(v["azimuth_deg"], v[proxy])
        out.append(v)
    if not out:
        print("no analysed cameras have a directional proxy")
        return
    v = pd.concat(out, ignore_index=True)
    v["within_45"] = v["err"] <= 45
    cols = ["camId", "epoch", "proxy", "proxy_azimuth_deg", "azimuth_deg", "err", "confidence", "metadata_prior_used"]
    v[cols + ["flags"]].to_csv(s.output_dir / "validation.csv", index=False)
    print(v[cols].round(1).to_string(index=False))
    for (proxy, prior_used), g in v.groupby(["proxy", "metadata_prior_used"]):
        print(f"\nproxy={proxy} metadata prior used={prior_used}: n={len(g)}  within 45 deg: "
              f"{g['within_45'].mean():.0%}  median error {g['err'].median():.1f} deg")
        for c, gc in g.groupby("confidence"):
            print(f"   class {c}: n={len(gc)} within 45: {gc['within_45'].mean():.0%} "
                  f"median {gc['err'].median():.1f}")


def _sources(args, s: Settings) -> list[Path]:
    return [Path(x).resolve() for x in (args.source or [])] or [s.output_dir]


def cmd_fit_reliability(args, s: Settings):
    """Fit the reliability table from saved results (see hivis_orient.evaluate)."""
    from .evaluate import fit_reliability, load_epochs, table_text
    src = _sources(args, s)
    epochs = load_epochs(src, use_reviews=args.with_reviews)
    geom = load_epochs(src + [Path(x).resolve() for x in (args.geometry_source or [])], use_reviews=False,
                       need_curves=False)
    truth = ("calibration", "review") if args.with_reviews else ("calibration",)
    rel = fit_reliability(epochs, geom, truth)
    if not rel.curves and not rel.directives:
        print(f"no epochs with saved curves and a known yaw under {', '.join(map(str, src))}")
        return
    from .fusion.reliability import DEFAULT_PATH
    out = Path(args.out) if args.out else DEFAULT_PATH
    rel.meta |= {"sources": [str(x) for x in src]}
    rel.save(out)
    print(table_text(rel))
    print(f"-> {out}")


def cmd_evaluate(args, s: Settings):
    """Score the fusion with sun/glint calibrations hidden, against the earlier rules."""
    from .evaluate import evaluate, load_epochs, report
    from .fusion.reliability import load
    src = _sources(args, s)
    epochs = load_epochs(src, use_reviews=True)
    rel = load(str(args.reliability_table)) if args.reliability_table else None
    df = evaluate(epochs, rel, folds=args.folds, use_prior=not args.no_metadata_prior)
    if df.empty:
        print(f"no epochs with saved curves and a known yaw under {', '.join(map(str, src))}")
        return
    out = s.output_dir / "evaluation.csv"
    df.to_csv(out, index=False)
    how = "cross-validated, table refitted per fold" if rel is None else f"table {args.reliability_table}"
    print(f"{len(df)} epochs ({how}; metadata prior {'off' if args.no_metadata_prior else 'on'})")
    print(report(df))
    print(f"\nper-epoch results -> {out}")


def cmd_review(args, s: Settings):
    """Serve the review page for the results in --output-dir."""
    from .review_ui import serve
    serve(s.output_dir, args.reviews, port=args.port, open_browser=not args.no_browser,
          manifests=s.data_dir / "manifests", settings=s)


def _finished_args(args, s: Settings, suffix: str) -> tuple:
    """(cameras, settings, source, fallback, output directory) of a tool that runs on finished results."""
    from dataclasses import replace

    from .finished import camera_ids
    from .parallel import shared_workers
    source = Path(args.source).resolve() if args.source else s.output_dir
    fallback = Path(args.fallback).resolve() if args.fallback else None
    out = Path(args.out).resolve() if args.out else source.with_name(source.name + suffix)
    cams = camera_ids(_read_cams(args), source, fallback)
    return cams, replace(s, progress=False, cpu_workers=shared_workers(args.workers)), source, fallback, out


def cmd_height(args, s: Settings):
    """Camera heights from finished results (see hivis_orient.height)."""
    from .height import TATC_TABLE, run
    table = TATC_TABLE if args.tatc_table is None else args.tatc_table
    run(*_finished_args(args, s, "_height"), workers=args.workers, tatc_table=Path(table) if table else None,
        use_gauge=not args.no_gauge, yaw_check=args.yaw_check)


def cmd_horizon(args, s: Settings):
    """Pitch bounds from sky and water for finished results (see hivis_orient.horizon_check)."""
    from .horizon_check import run
    run(*_finished_args(args, s, "_horizon"), workers=args.workers)


def cmd_footprint(args, s: Settings):
    """Probability maps of the ground each camera sees (see hivis_orient.footprint)."""
    from .footprint import CELL_M, MAX_RANGE_M, run
    cams, s, source, fallback, out = _finished_args(args, s, "_footprint")
    heights = Path(args.heights).resolve() if args.heights else source.with_name(source.name + "_height") / "height_summary.csv"
    run(cams, s, source, fallback, out, workers=args.workers, heights=heights,
        max_range_m=args.max_range or MAX_RANGE_M, cell_m=args.cell or CELL_M, checks=not args.no_checks)


# ------------------------------------------------------------------ the parser
def _options(add) -> argparse.ArgumentParser:
    """A set of options shared by several commands (used as their parent parser)."""
    p = argparse.ArgumentParser(add_help=False)
    add(p.add_argument)
    return p


def _camera_options(add):
    add("cam_ids", nargs="*", metavar="CAM_ID")
    add("--cams", help="file with one camId per line")


def _analysis_options(add):
    add("--no-metadata-prior", action="store_true", help="exclude the camDesc/NHD prior (for validation)")
    add("--no-plots", action="store_true")
    add("--no-dem", action="store_true", help="skip E7 terrain-skyline matching (no 3DEP requests)")
    add("--no-resample", action="store_true", help="no targeted re-sampling for sun/glint fits without a sun track")
    add("--reviewed-positions", action="store_true", help="use reviewed camera positions (and co-located cameras')")


def _finished_options(add):
    add("--source", help="directory with the finished results (default: --output-dir)")
    add("--fallback", help="second directory, for cameras without a finished result in the first")
    add("--out", help="directory to write (default: the source directory's name with _height,"
                        " _horizon or _footprint added)")
    add("--workers", type=int, default=4, help="camera processes in parallel")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hivis-orient", description=__doc__)
    p.add_argument("--data-dir")
    p.add_argument("--output-dir")
    p.add_argument("--lookback-days", type=int)
    p.add_argument("--reliability", help="reliability table (default: the packaged fusion/reliability.json)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    cameras, analysis, finished = map(_options, (_camera_options, _analysis_options, _finished_options))

    def command(name, func, help, parents=(), **kw):
        sp = sub.add_parser(name, help=help, parents=list(parents), **kw)
        sp.set_defaults(func=func)
        return sp.add_argument

    command("catalog", cmd_catalog, "download the camera list")
    add = command("pilot", cmd_pilot, "select a stratified pilot set")
    add("--n", type=int, default=25)
    add("--seed", type=int, default=0)
    add("--out", default="pilot_cameras.txt")

    for name, func, text, parents in (("fetch", cmd_fetch, "sample & download frames", [cameras]),
                                      ("analyze", cmd_analyze, "estimate orientation", [cameras, analysis]),
                                      ("run", cmd_analyze, "same as analyze", [cameras, analysis])):
        add = command(name, func, text, parents)
        add("--refresh", action="store_true", help="re-sample days (ignore cached manifest)")

    add = command("batch", cmd_batch, "resumable multi-process run (default: every eligible camera)",
                  [cameras, analysis])
    add("--workers", type=int, default=4, help="camera processes in parallel")
    add("--limit", type=int, help="random subset of this many cameras (see --seed)")
    add("--seed", type=int, default=0)
    add("--states", help="comma-separated state codes, e.g. AK,HI")
    add("--active-days", type=int, default=30, help="newest image at most this old")
    add("--min-history-days", type=int, default=0, help="camera created at least this long ago")
    add("--refresh-catalog", action="store_true", help="download the camera list again")
    add("--list", help="write the selected camIds to this file")
    add("--force", action="store_true", help="rerun cameras that already finished")
    add("--retry-failed", action="store_true", help="rerun cameras that failed")
    add("--keep-images", action="store_true", help="keep downloaded frames after each camera")
    add("--min-free-gb", type=float, default=20.0, help="stop starting cameras below this free disk")
    add("--dry-run", action="store_true", help="show the selection and estimates only")

    add = command("height", cmd_height, "camera heights, for cameras with a finished orientation",
                  [cameras, finished])
    add("--tatc-table", help="TAT-C HIVIS table whose ground elevations the heights are given against "
                             "(default: the sibling tatc repository's; '' for none)")
    add("--yaw-check", action=argparse.BooleanOptionalAction, default=False,
        help="also scan the shoreline match over all yaws (a diagnostic; slower, same heights)")
    add("--no-gauge", action="store_true",
        help="bound the water level by the lidar water surface only, not the NWIS gauge")
    command("horizon", cmd_horizon, "check the pitch of finished orientations against sky and water",
            [cameras, finished])
    add = command("footprint", cmd_footprint, "maps of the ground each camera sees, with probabilities",
                  [cameras, finished])
    add("--max-range", type=float, help="farthest ground that counts, in metres (default: 100)")
    add("--cell", type=float, help="cell size of the map in metres (default: 5)")
    add("--heights", help="height_summary.csv with fitted heights (default: the one in the source directory's "
                          "_height directory, if any)")
    add("--no-checks", action="store_true", help="do not compare the camera models with the photos (no downloads)")

    command("summarize", cmd_summarize, "collect outputs into summary.csv")
    add = command("fit-reliability", cmd_fit_reliability, "fit the fusion's reliability table from saved results")
    add("--source", action="append", help="output directory with saved curves (repeatable; default --output-dir)")
    add("--geometry-source", action="append",
        help="more output directories for the GeoCalib correction only (curves not needed)")
    add("--with-reviews", action="store_true", help="also fit on reviewed azimuths")
    add("--out", help="table to write (default: the packaged fusion/reliability.json)")
    add = command("evaluate", cmd_evaluate, "score the fusion with calibrations hidden (cross-validated)")
    add("--source", action="append", help="output directory with saved curves (repeatable)")
    add("--reliability-table", help="score this table as is (default: refit per fold)")
    add("--folds", type=int, default=5)
    add("--no-metadata-prior", action="store_true")
    command("validate", cmd_validate, "compare estimates with directions stated in camDesc")
    add = command("review", cmd_review, "open a local page to review the results and record reviews")
    add("--port", type=int, default=8765, help="0 picks a free port")
    add("--reviews", help="review CSV (default reviews/orientation_reviews.csv)")
    add("--no-browser", action="store_true", help="do not open a browser")
    return p


def _settings(args) -> Settings:
    s = Settings()
    if args.data_dir:
        s.data_dir = Path(args.data_dir).resolve()
    if args.output_dir:
        s.output_dir = Path(args.output_dir).resolve()
    if args.lookback_days:
        s.lookback_days = args.lookback_days
    if args.reliability:
        s.reliability_path = Path(args.reliability).resolve()
    if getattr(args, "no_dem", False):
        s.use_dem = False
    if getattr(args, "no_resample", False):
        s.resample_track = False
    if getattr(args, "reviewed_positions", False):
        s.reviewed_positions = True
    return s.ensure()


def main(argv=None):
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args.func(args, _settings(args))


if __name__ == "__main__":
    sys.exit(main())
