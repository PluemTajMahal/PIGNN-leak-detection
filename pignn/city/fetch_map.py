"""Stage D1: download the real street/building map for the demo area (v3.2).

Downloads once from OpenStreetMap via osmnx and saves GeoJSON to data/map/,
recording the date and the OSM attribution in docs/sources.yaml. This is the
only runtime that touches the network; everything after runs offline.

    python -m pignn.city.fetch_map

Illustrative only — the pipe network built later is NOT a water utility's pipes.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import geopandas as gpd
import osmnx as ox
import yaml

CFG = Path("configs/city.yaml")


def _stringify_lists(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """GeoJSON/fiona cannot store list cells; join lists to strings."""
    gdf = gdf.copy()
    for col in gdf.columns:
        if col == "geometry":
            continue
        gdf[col] = gdf[col].apply(
            lambda v: ";".join(map(str, v)) if isinstance(v, list) else v
        )
    return gdf


def main() -> None:
    cfg = yaml.safe_load(CFG.read_text())
    area = cfg["area"]
    center = tuple(area["center"])          # (lat, lng)
    dist = int(area["dist_m"])
    out = Path(cfg["map_out"])
    out.mkdir(parents=True, exist_ok=True)

    print(f"downloading street graph for {area['name']} "
          f"@ {center}, dist {dist} m ...")
    G = ox.graph_from_point(center, dist=dist, dist_type="bbox",
                            network_type=area["network_type"])
    G = ox.distance.add_edge_lengths(G)
    nodes, edges = ox.graph_to_gdfs(G)
    edges = edges.reset_index()             # bring u, v, key into columns

    print(f"  {len(nodes)} street nodes, {len(edges)} street segments")

    print("downloading building footprints ...")
    try:
        bld = ox.features_from_point(center, tags={"building": True}, dist=dist)
        bld = bld[bld.geometry.type.isin(["Polygon", "MultiPolygon"])]
        keep = [c for c in ["geometry", "building", "building:levels", "name"]
                if c in bld.columns]
        bld = bld[keep]
        print(f"  {len(bld)} buildings")
    except Exception as e:                  # buildings are optional for the map
        print(f"  buildings unavailable ({e}); continuing without")
        bld = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    streets_path = out / "streets.geojson"
    nodes_path = out / "street_nodes.geojson"
    bld_path = out / "buildings.geojson"
    _stringify_lists(edges).to_file(streets_path, driver="GeoJSON")
    _stringify_lists(nodes.reset_index()).to_file(nodes_path, driver="GeoJSON")
    if len(bld):
        _stringify_lists(bld.reset_index(drop=True)).to_file(bld_path,
                                                             driver="GeoJSON")

    # bounding box for the map / tiles
    minx, miny, maxx, maxy = edges.total_bounds
    bbox = {"min_lng": float(minx), "min_lat": float(miny),
            "max_lng": float(maxx), "max_lat": float(maxy)}

    sources = Path(cfg["sources_yaml"])
    sources.parent.mkdir(parents=True, exist_ok=True)
    sources.write_text(yaml.safe_dump({
        "openstreetmap": {
            "downloaded": dt.date.today().isoformat(),
            "area": area["name"],
            "center_latlng": list(center),
            "dist_m": dist,
            "bbox": bbox,
            "attribution": "© OpenStreetMap contributors",
            "license": "ODbL — https://www.openstreetmap.org/copyright",
            "tool": f"osmnx {ox.__version__}",
        }
    }, sort_keys=False, allow_unicode=True))

    print(f"\nwrote {streets_path}, {nodes_path}"
          + (f", {bld_path}" if len(bld) else ""))
    print(f"wrote {sources}")
    print(f"bbox: {bbox}")


if __name__ == "__main__":
    main()
