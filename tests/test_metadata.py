import pytest
import numpy as np

from hivis_orient.evidence.metadata_prior import parse_description, stated_azimuth


@pytest.mark.parametrize("desc,az", [
    ("Missouri River at Blair, NE- viewing upstream (north)", 0),
    ("Detroit River at Fort Wayne at Detroit, MI - Looking north at river conditions upstream", 0),
    ("Camera is facing northeast looking upriver on the Breitenbush arm", 45),
    ("Camera looking toward the southwest from bridge", 225),
    ("West-facing camera on the gage house", 270),
    ("View looking SE across the channel", 135),
])
def test_cardinal(desc, az):
    assert stated_azimuth(desc) == az


@pytest.mark.parametrize("desc", [
    "Bois de Sioux River at 470th St near Fairmount, North Dakota. Looking downstream.",
    "Kinnickinnic River at South 11th Street in Milwaukee, WI",
    "Jordan River nr East Jordan, MI. Facing upstream side of Webster Bridge",
    "North Fork Gunnison River near Somerset, CO",
])
def test_no_false_cardinal(desc):
    assert stated_azimuth(desc) is None


@pytest.mark.parametrize("desc,kind", [
    ("Bois De Sioux River near Doran, MN looking downstream.", "downstream"),
    ("Tearcoat Branch at I-95 near Manning, SC - DOWNSTREAM CAMERA", "downstream"),
    ("Mohawk River at Rexford PTZ Turn Upstream.", "upstream"),
    ("Minnesota River at Mankato, MN DOWNSTREAM", "downstream"),
    ("view from left bank looking downstream", "downstream"),
])
def test_stream(desc, kind):
    kinds = [d.kind for d in parse_description(desc)]
    assert kind in kinds


def test_upstream_side_of_bridge_is_ambiguous():
    kinds = [d.kind for d in parse_description("Facing upstream side of Webster Bridge")]
    assert "upstream" not in kinds and "downstream" not in kinds


def test_across_is_not_upstream():
    kinds = [d.kind for d in parse_description("Looking across the upstream cross section.")]
    assert "upstream" not in kinds


@pytest.mark.parametrize("desc", [
    "Gage is located directly north of the road crossing.",
    "Camera mounted directly downstream of the bridge, looking across the channel.",
])
def test_location_phrases_are_not_view_directions(desc):
    assert parse_description(desc) == []


def test_directed_still_counts_as_a_view_verb():
    assert stated_azimuth("Camera directed northwest over the pool") == 315


@pytest.mark.parametrize("name,kind", [
    ("Colorado River at Lees Ferry Upstream", "upstream"),
    ("Sauk River St Cloud DOWNSTREAM", "downstream"),
    ("Altamont Creek Downstream View", "downstream"),
    ("Black Creek at Darling road near Harlan Upstream Channel", "upstream"),
    ("Mohawk River at Stockade at Schenectady Turn Downstream", "downstream"),
    ("Green Peter Lake Downstream of Thistle Creek", None),
    ("Tody Ravine Mid Reach Upstream of HWY 112 near Marengo", None),
    ("Anchor R at Anchor Point Downstream of Bridge 910", None),
    ("Mongaup River at Mongaup Valley View 2", None),
    ("Bright Angel Creek below Ribbon Falls in Gcnp DS", "downstream"),
    ("Congaree River at US HWY 601 near Fort Motte", None),
    ("OHIO R US OF MCALPINE DAM AT RRB AT LOUISVILLE", None),
])
def test_camera_name_stream_tags(name, kind):
    from hivis_orient.evidence.metadata_prior import parse_name
    assert [d.kind for d in parse_name(name)] == ([kind] if kind else [])


def test_name_is_read_only_without_a_stream_phrase_in_the_description():
    from hivis_orient.evidence.metadata_prior import directives_for
    cam = {"camName": "Colorado River at Lees Ferry Upstream",
           "camDesc": "The USGS HiVis camera at Lees Ferry provides real time visual monitoring."}
    assert [(d.kind, d.text) for d in directives_for(cam)] == [("upstream", "name: Upstream")]
    cam = {"camName": "X River Upstream", "camDesc": "X River, looking downstream from the bridge"}
    assert [d.kind for d in directives_for(cam)] == ["downstream"]


def _path(*xy):
    # local metres -> lon/lat around (lat 60, lon -150)
    from hivis_orient.api.nldi import LocalENU
    enu = LocalENU(60.0, -150.0)
    lon, lat = enu.inv([p[0] for p in xy], [p[1] for p in xy])
    return [[float(a), float(b)] for a, b in zip(lon, lat)]


def _feat(name, *xy, flowdir=1):
    return {"attributes": {"gnis_name": name, "flowdir": flowdir}, "geometry": {"paths": [_path(*xy)]}}


def test_nhd_flow_follows_the_named_river_downstream():
    from hivis_orient.api.nldi import nhd_flow
    feats = [
        # Anchor River flows west past the camera in two pieces; a tributary joins from the NE
        _feat("Anchor River", (400, 30), (0, 30)),
        _feat("Anchor River", (0, 30), (-400, 30)),
        _feat("North Fork Anchor River", (300, 300), (0, 30)),
        _feat("Unnamed ditch", (0, 5), (0, -300), flowdir=0),      # not digitized with flow
    ]
    f = nhd_flow(feats, 60.0, -150.0, "Anchor R at Anchor Point looking downstream; Anchor River")
    assert f is not None and f.method == "nhd_hr_named:Anchor River"
    assert abs((f.downstream_bearing_deg - 270 + 180) % 360 - 180) < 1
    assert abs(f.distance_to_river_m - 30) < 1 and abs(f.bearing_to_river_deg) < 1


def test_nhd_flow_without_a_name_match_takes_the_nearest_named_river():
    from hivis_orient.api.nldi import nhd_flow
    feats = [_feat("Big River", (-200, 100), (200, -100)),
             _feat("", (0, 10), (50, 10))]
    f = nhd_flow(feats, 60.0, -150.0, "Camera on the gage house")
    assert f.method == "nhd_hr_nearest_named:Big River"
    assert abs(f.downstream_bearing_deg - np.degrees(np.arctan2(400, -200)) % 360) < 1
    assert nhd_flow([_feat("A", (0, 0), (1, 1), flowdir=0)], 60.0, -150.0) is None


def test_nhd_flow_names_and_unnamed_creeks():
    from hivis_orient.api.nldi import nhd_flow, name_score
    assert name_score("Saint Croix River", "St. Croix River at Prescott") == 2
    assert name_score("North Fork Anchor River", "Anchor River") == 0
    # the creek is unnamed in NHD and runs past the camera; a named river is 300 m away
    feats = [_feat("Arroyo Las Positas", (-300, 300), (300, 300)),
             _feat("", (20, 200), (20, -200))]
    f = nhd_flow(feats, 60.0, -150.0, "Altamont Creek Downstream View")
    assert f.method == "nhd_hr_nearest" and abs((f.downstream_bearing_deg - 180 + 180) % 360 - 180) < 1


@pytest.mark.parametrize("desc,kind,sigma", [
    ("Looking DS from FM 60.", "downstream", 35),
    ("Looking US at feeder road from I-10 WB.", "upstream", 35),
    ("Looking toward US Highway 90", None, None),
    ("Looking at US 59 bridge", None, None),
    ("Minnesota River in Shakopee looking down river from historic bridge", "downstream", 35),
    ("Mohawk River at Lock 9. Downstream Zoom View.", "downstream", 45),
    ("Camera mounted to rear door of stilling well, looking across and downstream at the weir.", "downstream", 60),
    ("River view looking downstream at the upstream side of M-72 bridge.", "downstream", 35),
    ("On upstream side of 26th St bridge facing dam upstream of bridge.", "upstream", 35),
    ("The camera is attached to the upstream concrete rail of the bridge. The camera is pointed in "
     "the upstream direction. The equipment is on the upstream side of the bridge.", "upstream", 35),
    ("Camera located on the gage box on the downstream side of the bridge.", None, None),
])
def test_more_stream_phrases(desc, kind, sigma):
    got = [(d.kind, d.sigma) for d in parse_description(desc) if d.kind.endswith("stream")]
    assert got == ([(kind, sigma)] if kind else [])
