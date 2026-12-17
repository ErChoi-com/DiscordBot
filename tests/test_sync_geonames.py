"""sync_geonames.py: pulling the GeoNames sources and rebuilding geo.db from them.

The bot runs this every scrape cycle beside a live geo.db, so what matters is
what it leaves on disk: the right sources, a geo.db of the current schema, and
a stamp that says so -- and, when a download or a build goes wrong, the
previous files untouched. The network is a table of URL -> bytes standing in
for the geonames-data branch and download.geonames.org; everything else --
unzipping, trimming, building, swapping -- is the real code.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sqlite3
import sys
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_sync():
    spec = importlib.util.spec_from_file_location("sync_geonames", REPO_ROOT / "scripts" / "sync_geonames.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sync = _load_sync()

# Written for the schema-2 sync (alternate names, a schema stamp) that is parked until
# the live data/geo.db swap is approved: the running bot auto-syncs, so putting the
# new sync in the tree swaps the live database. Until then these describe the next
# version, not scripts/sync_geonames.py as committed; they run again once it lands.
pytestmark = pytest.mark.skipif(not hasattr(sync, "build_geo_db"),
                                reason="schema-2 sync_geonames is parked pending the geo.db swap")


def _city(gid, name, country, admin1, population, lat=0.0, lng=0.0):
    cols = [""] * 19
    cols[0], cols[1], cols[2], cols[4], cols[5], cols[7] = str(gid), name, name, str(lat), str(lng), "PPL"
    cols[8], cols[10], cols[14] = country, admin1, str(population)
    return "\t".join(cols)


def _country(iso, iso3, name, languages, gid):
    cols = [""] * 19
    cols[0], cols[1], cols[4], cols[7], cols[15], cols[16] = iso, iso3, name, "1000", languages, str(gid)
    return "\t".join(cols)


def _zip(member: str, text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr(member, text)
    return buffer.getvalue()


CITIES = "\n".join([
    _city(6167865, "Toronto", "CA", "08", 2794356, 43.7, -79.4),
    _city(5128581, "New York City", "US", "NY", 8804190, 40.7, -74.0),
]) + "\n"
ADMIN1 = "CA.08\tOntario\tOntario\t6093943\nUS.NY\tNew York\tNew York\t5128638\n"
COUNTRIES = "#ISO\n" + "\n".join([
    _country("CA", "CAN", "Canada", "en-CA,fr-CA", 6251999),
    _country("US", "USA", "United States", "en-US,es-US", 6252001),
]) + "\n"
# The full GeoNames file: every feature, every language.
FULL_ALTERNATES = "\n".join([
    "1\t5128581\ten\tBig Apple\t\t\t\t\t\t",
    "2\t5128581\tru\tНью-Йорк\t\t\t\t\t\t",
    "3\t99999999\ten\tSome Mountain\t\t\t\t\t\t",
    "4\t6093943\tabbr\tON\t\t\t\t\t\t",
]) + "\n"
# What the workflow publishes: already trimmed.
TRIMMED = "5128581\ten\tBig Apple\t\t\t\n6093943\tabbr\tON\t\t\t\n"


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class Network:
    """URL -> bytes; records what was asked for, fails what it does not hold."""

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.asked: list[str] = []

    def fetch(self, url: str) -> bytes:
        self.asked.append(url)
        if url not in self.files:
            raise OSError(f"404 {url}")
        return self.files[url]

    def download(self, url: str, path: Path) -> None:
        path.write_bytes(self.fetch(url))

    def publish(self, *, alternates: bool, countries: bool = True) -> dict:
        """Put a geonames-data branch in place, the way the workflow does."""
        branch = {
            "cities500.zip": _zip("cities500.txt", CITIES),
            "admin1CodesASCII.txt": ADMIN1.encode(),
        }
        if countries:
            branch["countryInfo.txt"] = COUNTRIES.encode()
        if alternates:
            branch["alternateNames500.zip"] = _zip("alternateNames500.txt", TRIMMED)
        manifest = {"updated": "2026-09-20T04:17:00Z",
                    "files": {name: _sha(data) for name, data in branch.items()}}
        branch["manifest.json"] = json.dumps(manifest).encode()
        for name, data in branch.items():
            self.files[f"{sync.BRANCH_URL}/{name}"] = data
        return manifest

    def serve_geonames(self):
        self.files[f"{sync.GEONAMES_URL}/countryInfo.txt"] = COUNTRIES.encode()
        self.files[f"{sync.GEONAMES_URL}/alternateNamesV2.zip"] = _zip(
            "alternateNamesV2.txt", FULL_ALTERNATES)


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A bot host: its own data dir, geo.db path and network."""
    raw = tmp_path / "data" / "geonames_raw"
    raw.mkdir(parents=True)
    geo_db = tmp_path / "data" / "geo.db"
    net = Network()
    monkeypatch.setattr(sync, "RAW_DIR", raw)
    monkeypatch.setattr(sync, "STAMP", raw / ".sync_manifest.json")
    monkeypatch.setattr(sync.build_geo_db, "GEO_DB_PATH", geo_db)
    monkeypatch.setattr(sync, "_fetch", net.fetch)
    monkeypatch.setattr(sync, "_download", net.download)
    # The real floors are sized for the real files.
    monkeypatch.setattr(sync, "_MIN_LINES", {name: 1 for name in sync.SOURCES})
    monkeypatch.setattr(sys, "argv", ["sync_geonames.py"])
    return raw, geo_db, net


def _stamp(raw: Path) -> dict:
    return json.loads((raw / ".sync_manifest.json").read_text(encoding="utf-8"))


def _names(geo_db: Path, name_norm: str) -> str:
    conn = sqlite3.connect(geo_db)
    try:
        return conn.execute("SELECT alt_names || '|' || codes FROM places WHERE name_norm = ?",
                            (name_norm,)).fetchone()[0]
    finally:
        conn.close()


def test_is_current_compares_each_published_file():
    published = {"files": {"cities500.zip": "a", "admin1CodesASCII.txt": "b"}}
    # A file taken from GeoNames because the branch lacks it is extra, not stale.
    assert sync.is_current({"files": {"cities500.zip": "a", "admin1CodesASCII.txt": "b",
                                      "alternateNamesV2.zip": "z"}}, published)
    assert not sync.is_current({"files": {"cities500.zip": "a"}}, published)
    assert not sync.is_current({"files": {"cities500.zip": "x", "admin1CodesASCII.txt": "b"}},
                               published)
    assert not sync.is_current({}, {}), "nothing published is not 'up to date'"


def test_pulls_every_source_from_the_branch_and_builds_the_current_schema(host):
    raw, geo_db, net = host
    net.publish(alternates=True)

    assert sync.main() == 0

    assert sync.sources_in_place()
    assert sync.build_geo_db.schema_version(geo_db) == sync.build_geo_db.SCHEMA_VERSION
    assert "big apple" in _names(geo_db, "new york city")
    stamp = _stamp(raw)
    assert stamp["schema"] == sync.build_geo_db.SCHEMA_VERSION
    assert set(stamp["files"]) == {"cities500.zip", "admin1CodesASCII.txt",
                                   "countryInfo.txt", "alternateNames500.zip"}
    assert not any(url.startswith(sync.GEONAMES_URL) for url in net.asked), \
        "the branch had everything; GeoNames should not be asked"


def test_a_second_run_on_the_same_data_downloads_nothing(host):
    raw, geo_db, net = host
    net.publish(alternates=True)
    assert sync.main() == 0
    built = geo_db.stat().st_mtime_ns
    net.asked.clear()

    assert sync.main() == 0

    assert net.asked == [f"{sync.BRANCH_URL}/manifest.json"]
    assert geo_db.stat().st_mtime_ns == built


def test_a_branch_without_alternates_falls_back_to_trimming_geonames(host):
    """What every host does until the workflow publishes the trimmed names:
    fetch GeoNames' full file, keep what geo.db uses, and delete the rest."""
    raw, geo_db, net = host
    published = net.publish(alternates=False, countries=False)
    net.serve_geonames()

    assert sync.main() == 0

    trimmed = (raw / "alternateNames500.txt").read_text(encoding="utf-8")
    assert "Big Apple" in trimmed and "ON" in trimmed
    assert "Нью-Йорк" not in trimmed and "Some Mountain" not in trimmed
    assert not (raw / "alternateNamesV2.zip").exists(), "the 200MB download must not stay"
    assert "big apple" in _names(geo_db, "new york city")

    # The stamp covers the published files, so the next run is a no-op.
    assert sync.is_current(_stamp(raw), published)
    net.asked.clear()
    assert sync.main() == 0
    assert net.asked == [f"{sync.BRANCH_URL}/manifest.json"]


def test_an_old_schema_geo_db_is_rebuilt_even_with_nothing_to_pull(host):
    """A host upgraded to this code, on sources already current, still holds a
    geo.db of the old schema; it must not wait for next week's data."""
    raw, geo_db, net = host
    net.publish(alternates=True)
    assert sync.main() == 0
    geo_db.unlink()
    conn = sqlite3.connect(geo_db)
    conn.execute("CREATE TABLE geo_cities (city_lower TEXT, country_code TEXT, admin1_code TEXT)")
    conn.commit()
    conn.close()
    assert sync.build_geo_db.schema_version(geo_db) is None

    assert sync.main() == 0

    assert sync.build_geo_db.schema_version(geo_db) == sync.build_geo_db.SCHEMA_VERSION


def test_a_stamp_from_before_this_layout_pulls_the_missing_sources(host):
    """The old stamp listed two files and matched the branch; the two new
    sources are not on disk, so it is not up to date."""
    raw, geo_db, net = host
    manifest = net.publish(alternates=True)
    (raw / "cities500.txt").write_text(CITIES, encoding="utf-8")
    (raw / "admin1CodesASCII.txt").write_text(ADMIN1, encoding="utf-8")
    (raw / ".sync_manifest.json").write_text(json.dumps({"files": manifest["files"]}),
                                             encoding="utf-8")

    assert sync.main() == 0

    assert sync.sources_in_place()
    assert _stamp(raw)["schema"] == sync.build_geo_db.SCHEMA_VERSION


def test_a_truncated_download_leaves_the_previous_sources_and_db(host, monkeypatch):
    raw, geo_db, net = host
    net.publish(alternates=True)
    assert sync.main() == 0
    before = {p.name: p.read_bytes() for p in raw.iterdir()}
    db_before = geo_db.read_bytes()

    # Next week's publish is a cut-off file.
    net.files[f"{sync.BRANCH_URL}/cities500.zip"] = _zip("cities500.txt", CITIES.splitlines()[0])
    manifest = json.loads(net.files[f"{sync.BRANCH_URL}/manifest.json"])
    manifest["files"]["cities500.zip"] = "changed"
    net.files[f"{sync.BRANCH_URL}/manifest.json"] = json.dumps(manifest).encode()
    monkeypatch.setattr(sync, "_MIN_LINES", {**sync._MIN_LINES, sync.CITIES: 2})

    assert sync.main() == 1

    assert {p.name: p.read_bytes() for p in raw.iterdir()} == before
    assert geo_db.read_bytes() == db_before


def test_a_failed_build_keeps_the_live_db_and_claims_nothing(host, monkeypatch):
    raw, geo_db, net = host
    net.publish(alternates=True)
    geo_db.write_bytes(b"the database the bot is reading")

    def broken_build(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(sync.build_geo_db, "build", broken_build)

    assert sync.main() == 1

    assert geo_db.read_bytes() == b"the database the bot is reading"
    assert not (raw / ".sync_manifest.json").exists(), \
        "a stamp would make the next run skip the rebuild"


def test_no_published_manifest_changes_nothing(host):
    raw, geo_db, net = host        # the branch is empty: not published yet, or offline

    assert sync.main() == 0

    assert not geo_db.exists()
    assert net.asked == [f"{sync.BRANCH_URL}/manifest.json"]
