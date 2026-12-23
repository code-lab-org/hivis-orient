import pytest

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
