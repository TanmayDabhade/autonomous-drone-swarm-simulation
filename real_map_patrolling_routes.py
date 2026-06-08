"""
Real-Map Drone Patrol Coordination — Chinchwad Gav (Pune, India)
================================================================

Studies the REAL street map of Chinchwad Gav (pulled live from OpenStreetMap)
and advises drone flight coordination for patrolling and law-enforcement use:

  - Auto-detects high-priority crowd zones (temples / markets) from OSM tags
  - Splits the area into geographic sectors, one patrol drone per sector
  - Plans a repeating priority-weighted patrol loop for each drone
  - Routes incident response: nearest drone (air) + nearest patrol car (road)
  - Renders everything onto an interactive folium map + prints a control report

Pipeline:
    load_area -> detect_priority_zones -> assign_sectors
      -> plan_patrol_routes -> respond_to_incident -> render_map / print_report

Dependencies: osmnx, folium  (osmnx pulls networkx, geopandas, shapely)
"""

import os
import math
import random
import webbrowser

import numpy as np
import networkx as nx
import osmnx as ox
import folium


# ==========================================================
# Configuration
# ==========================================================

PLACE_QUERIES = [
    "Chinchwad, Pune, Maharashtra, India",
    "Chinchwadgaon, Pune, Maharashtra, India",
    "Chinchwad, Pimpri-Chinchwad, Maharashtra, India",
]
# Fallback center of Chinchwad Gav if the named-place lookup fails.
FALLBACK_CENTER = (18.6298, 73.7997)   # (lat, lon)
FALLBACK_DIST_M = 2200                  # radius around center, in metres

GRAPH_CACHE = "chinchwad.graphml"
OUTPUT_HTML = "chinchwad_patrol_map.html"

NUM_DRONES = 5
WAYPOINTS_PER_SECTOR = 10               # patrol stops per drone loop

DRONE_SPEED_MPS = 15.0                  # ~54 km/h cruising
CAR_SPEED_MPS = 8.3                     # ~30 km/h urban traffic

PRIORITY_TAGS = {
    "amenity": ["place_of_worship", "marketplace"],
    "shop": ["yes", "general", "supermarket"],
    "landuse": ["retail", "commercial"],
}

SECTOR_COLORS = ["#e6194B", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
                 "#42d4f4", "#f032e6", "#bfef45"]

random.seed(7)
np.random.seed(7)


# ==========================================================
# Geometry helpers
# ==========================================================

def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres (used for drone straight-line flight)."""
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def node_latlon(G, node):
    return G.nodes[node]["y"], G.nodes[node]["x"]


# ==========================================================
# 1. Data layer
# ==========================================================

def graph_center(G):
    ys = [d["y"] for _, d in G.nodes(data=True)]
    xs = [d["x"] for _, d in G.nodes(data=True)]
    return (float(np.mean(ys)), float(np.mean(xs)))


def load_area():
    """
    Return the Chinchwad road graph (lat/lon) used for routing.
    Loads from local cache if present, otherwise downloads live from OSM
    and caches the result so reruns are fast and don't re-hammer OSM.
    """
    if os.path.exists(GRAPH_CACHE):
        print(f"[map] loading cached graph from {GRAPH_CACHE}")
        return ox.load_graphml(GRAPH_CACHE)

    G = None
    for query in PLACE_QUERIES:
        try:
            print(f"[map] downloading drive network for: {query}")
            G = ox.graph_from_place(query, network_type="drive")
            if len(G.nodes) > 0:
                break
        except Exception as exc:  # noqa: BLE001 - any geocode/Overpass failure
            print(f"[map]   '{query}' failed ({exc}); trying next.")
            G = None

    if G is None or len(G.nodes) == 0:
        lat, lon = FALLBACK_CENTER
        print(f"[map] named lookup failed; using point fallback "
              f"({lat}, {lon}) r={FALLBACK_DIST_M}m")
        G = ox.graph_from_point((lat, lon), dist=FALLBACK_DIST_M,
                                network_type="drive")

    # Keep the largest connected component so every node is reachable.
    G = ox.truncate.largest_component(G, strongly=False)

    ox.save_graphml(G, GRAPH_CACHE)
    print(f"[map] graph ready: {len(G.nodes)} nodes, {len(G.edges)} edges "
          f"(cached -> {GRAPH_CACHE})")
    return G


# ==========================================================
# 2. Priority zones (auto from OSM tags)
# ==========================================================

def detect_priority_zones(G):
    """
    Find temple/market/crowd POIs in the area and return them as a list of
    {name, lat, lon, kind} dicts. These are the high-priority patrol targets.
    """
    center = graph_center(G)
    zones = []
    try:
        feats = ox.features_from_point(center, tags=PRIORITY_TAGS,
                                       dist=FALLBACK_DIST_M)
        for _, row in feats.iterrows():
            geom = row.geometry
            if geom is None:
                continue
            pt = geom.centroid
            kind = (row.get("amenity") or row.get("shop")
                    or row.get("landuse") or "poi")
            name = row.get("name") or f"{kind}"
            zones.append({"name": str(name), "lat": float(pt.y),
                          "lon": float(pt.x), "kind": str(kind)})
    except Exception as exc:  # noqa: BLE001
        print(f"[priority] POI fetch failed ({exc}); using map centre only.")

    if not zones:
        lat, lon = center
        zones.append({"name": "Temple area (assumed centre)",
                      "lat": lat, "lon": lon, "kind": "place_of_worship"})

    print(f"[priority] {len(zones)} priority zones detected.")
    return zones


def annotate_priority(G, zones):
    """Tag every node with a priority weight (high near priority zones)."""
    zlat = np.array([z["lat"] for z in zones])
    zlon = np.array([z["lon"] for z in zones])
    for _, d in G.nodes(data=True):
        nearest = min(haversine_m(d["y"], d["x"], la, lo)
                      for la, lo in zip(zlat, zlon))
        # Priority decays with distance; ~1.0 at a zone, ~0 by ~600 m out.
        d["priority"] = float(math.exp(-nearest / 250.0))
    return G


# ==========================================================
# 3. Sector assignment (numpy k-means)
# ==========================================================

def kmeans(points, k, iters=60):
    """Minimal k-means. points: (N,2) array. Returns (labels, centers)."""
    n = len(points)
    k = min(k, n)
    centers = points[np.random.choice(n, k, replace=False)].copy()
    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        d = np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=2)
        new_labels = d.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            members = points[labels == c]
            if len(members):
                centers[c] = members.mean(axis=0)
    return labels, centers


def assign_sectors(G, num_drones):
    """Cluster intersections into sectors -> {sector_id: [node_ids]}."""
    nodes = list(G.nodes)
    coords = np.array([[G.nodes[n]["x"], G.nodes[n]["y"]] for n in nodes])
    labels, centers = kmeans(coords, num_drones)

    sectors = {}
    for node, lab in zip(nodes, labels):
        sectors.setdefault(int(lab), []).append(node)

    print(f"[sectors] {len(sectors)} sectors: "
          + ", ".join(f"S{s}={len(ns)}n" for s, ns in sorted(sectors.items())))
    return sectors, centers


# ==========================================================
# 4. Patrol route planning
# ==========================================================

def _greedy_tour(G, waypoints):
    """Nearest-neighbour tour over waypoints, stitched by road shortest path."""
    if not waypoints:
        return []
    remaining = waypoints[:]
    route_nodes = [remaining.pop(0)]
    while remaining:
        cur = route_nodes[-1]
        clat, clon = node_latlon(G, cur)
        nxt = min(remaining,
                  key=lambda w: haversine_m(clat, clon, *node_latlon(G, w)))
        remaining.remove(nxt)
        route_nodes.append(nxt)
    route_nodes.append(route_nodes[0])  # close the loop

    # Expand each hop into a real road path.
    full = []
    for a, b in zip(route_nodes[:-1], route_nodes[1:]):
        try:
            seg = nx.shortest_path(G, a, b, weight="length")
        except nx.NetworkXNoPath:
            seg = [a, b]
        if full and seg and full[-1] == seg[0]:
            seg = seg[1:]
        full.extend(seg)
    return full


def path_length_m(coords):
    total = 0.0
    for (la1, lo1), (la2, lo2) in zip(coords[:-1], coords[1:]):
        total += haversine_m(la1, lo1, la2, lo2)
    return total


def plan_patrol_routes(G, sectors, per_sector):
    """
    For each sector, pick the highest-priority nodes as patrol stops and build
    a repeating loop. Returns {drone_id: {nodes, coords, length_m, waypoints}}.
    """
    routes = {}
    for sid, nodes in sorted(sectors.items()):
        ranked = sorted(nodes, key=lambda n: G.nodes[n].get("priority", 0.0),
                        reverse=True)
        # mix top-priority stops with a few spread-out nodes for coverage
        top = ranked[:per_sector]
        spread = nodes[:: max(1, len(nodes) // per_sector)][:per_sector]
        waypoints = list(dict.fromkeys(top + spread))[: per_sector + 2]

        node_path = _greedy_tour(G, waypoints)
        coords = [node_latlon(G, n) for n in node_path]
        length_m = path_length_m(coords)
        routes[sid] = {"nodes": node_path, "coords": coords,
                       "length_m": length_m, "waypoints": waypoints}
        print(f"[patrol] Drone D{sid+1}: {len(waypoints)} stops, "
              f"loop {length_m/1000:.2f} km")
    return routes


# ==========================================================
# 5. Incident response
# ==========================================================

def respond_to_incident(G, routes, incident, car_base=None):
    """
    Given an incident (lat, lon), decide:
      - nearest patrol drone (air, straight-line) + flight path + ETA
      - nearest road route for a patrol car + ETA
    Returns an advisory dict.
    """
    ilat, ilon = incident

    # --- nearest drone: closest current patrol loop ---
    best_drone, best_d, best_pt = None, float("inf"), None
    for did, r in routes.items():
        for (la, lo) in r["coords"]:
            d = haversine_m(ilat, ilon, la, lo)
            if d < best_d:
                best_d, best_drone, best_pt = d, did, (la, lo)
    drone_eta = best_d / DRONE_SPEED_MPS

    # --- nearest patrol car: shortest road path from car base ---
    if car_base is None:
        car_base = graph_center(G)
    src = ox.distance.nearest_nodes(G, X=car_base[1], Y=car_base[0])
    dst = ox.distance.nearest_nodes(G, X=ilon, Y=ilat)
    try:
        car_nodes = nx.shortest_path(G, src, dst, weight="length")
        car_coords = [node_latlon(G, n) for n in car_nodes]
        car_len = path_length_m(car_coords)
    except nx.NetworkXNoPath:
        car_coords = [car_base, incident]
        car_len = haversine_m(car_base[0], car_base[1], ilat, ilon)
    car_eta = car_len / CAR_SPEED_MPS

    return {
        "incident": incident,
        "drone_id": best_drone,
        "drone_from": best_pt,
        "drone_dist_m": best_d,
        "drone_eta_s": drone_eta,
        "car_coords": car_coords,
        "car_dist_m": car_len,
        "car_eta_s": car_eta,
        "car_base": car_base,
    }


# ==========================================================
# 6. Visualization (folium)
# ==========================================================

def render_map(G, zones, routes, advisory, out_html):
    center = graph_center(G)
    m = folium.Map(location=center, zoom_start=15, tiles="cartodbpositron",
                   control_scale=True)

    for z in zones:
        folium.Marker(
            [z["lat"], z["lon"]],
            tooltip=f"PRIORITY: {z['name']} ({z['kind']})",
            icon=folium.Icon(color="red", icon="info-sign"),
        ).add_to(m)

    for did, r in routes.items():
        color = SECTOR_COLORS[did % len(SECTOR_COLORS)]
        folium.PolyLine(
            r["coords"], color=color, weight=4, opacity=0.8,
            tooltip=f"Drone D{did+1} patrol loop — {r['length_m']/1000:.2f} km",
        ).add_to(m)
        if r["coords"]:
            folium.CircleMarker(
                r["coords"][0], radius=7, color=color, fill=True,
                fill_opacity=1.0, tooltip=f"D{did+1} home/hover").add_to(m)

    ilat, ilon = advisory["incident"]
    folium.Marker(
        [ilat, ilon], tooltip="INCIDENT",
        icon=folium.Icon(color="black", icon="exclamation-sign"),
    ).add_to(m)

    if advisory["drone_from"]:
        folium.PolyLine(
            [advisory["drone_from"], (ilat, ilon)],
            color="#1f77b4", weight=3, dash_array="8",
            tooltip=(f"Drone D{advisory['drone_id']+1} air response — "
                     f"{advisory['drone_dist_m']:.0f} m / "
                     f"{advisory['drone_eta_s']:.0f}s"),
        ).add_to(m)

    folium.PolyLine(
        advisory["car_coords"], color="#222", weight=5, opacity=0.9,
        tooltip=(f"Patrol car road route — {advisory['car_dist_m']:.0f} m / "
                 f"{advisory['car_eta_s']:.0f}s"),
    ).add_to(m)
    folium.Marker(
        list(advisory["car_base"]), tooltip="Patrol car base / control",
        icon=folium.Icon(color="green", icon="home"),
    ).add_to(m)

    m.save(out_html)
    print(f"[map] interactive map written to {out_html}")
    return out_html


# ==========================================================
# 7. Console report
# ==========================================================

def print_report(G, zones, routes, advisory):
    print("\n" + "=" * 60)
    print(" CHINCHWAD GAV — DRONE PATROL COORDINATION REPORT")
    print("=" * 60)

    print(f"\nArea graph: {len(G.nodes)} intersections, "
          f"{len(G.edges)} road segments")
    print(f"Priority zones ({len(zones)}):")
    for z in zones[:12]:
        print(f"   - {z['name']} [{z['kind']}]  "
              f"({z['lat']:.5f}, {z['lon']:.5f})")
    if len(zones) > 12:
        print(f"   ... and {len(zones) - 12} more")

    print(f"\nPatrol fleet — {len(routes)} drones, one per sector:")
    total_km = 0.0
    for did, r in sorted(routes.items()):
        total_km += r["length_m"] / 1000
        loop_eta = (r["length_m"] / DRONE_SPEED_MPS) / 60
        print(f"   Drone D{did+1}: {len(r['waypoints'])} patrol stops | "
              f"loop {r['length_m']/1000:.2f} km | "
              f"~{loop_eta:.1f} min per sweep")
    print(f"   Total patrol coverage per cycle: {total_km:.2f} km")

    print("\nINCIDENT RESPONSE ADVISORY:")
    a = advisory
    print(f"   Incident at ({a['incident'][0]:.5f}, {a['incident'][1]:.5f})")
    print(f"   -> Dispatch Drone D{a['drone_id']+1} (live feed): "
          f"{a['drone_dist_m']:.0f} m air, ETA {a['drone_eta_s']:.0f} s")
    print(f"   -> Patrol car road route: {a['car_dist_m']:.0f} m, "
          f"ETA {a['car_eta_s']:.0f} s ({a['car_eta_s']/60:.1f} min)")
    lead = a["car_eta_s"] - a["drone_eta_s"]
    print(f"   -> Drone reaches scene {lead:.0f} s before the car — "
          f"streams live feed to control + responding unit.")
    print("=" * 60 + "\n")


# ==========================================================
# Main
# ==========================================================

def main():
    G = load_area()
    zones = detect_priority_zones(G)
    G = annotate_priority(G, zones)
    sectors, _ = assign_sectors(G, NUM_DRONES)
    routes = plan_patrol_routes(G, sectors, WAYPOINTS_PER_SECTOR)

    # Demo incident: near the highest-priority zone, slightly offset.
    z0 = zones[0]
    incident = (z0["lat"] + 0.0008, z0["lon"] + 0.0008)
    advisory = respond_to_incident(G, routes, incident)

    print_report(G, zones, routes, advisory)
    out = render_map(G, zones, routes, advisory, OUTPUT_HTML)
    try:
        webbrowser.open("file://" + os.path.abspath(out))
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    main()
