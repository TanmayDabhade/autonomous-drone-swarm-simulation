"""
Real-Map Coordinated Drone Patrol SORTIE Simulation — Chinchwad Gav (Pune)
==========================================================================

Live, coordinated public-safety patrol fleet over the real OSM street map of
Chinchwad Gav, using PATROL GROUPS (fighter-style sorties):

  - One CONTROL CENTER / LAUNCH POINT (auto-detected police station, else
    map centre). All drones launch from and recover to it.
  - Priority crowd zones (temples / markets) are clustered into PATROL ZONES,
    each with a designated coverage radius.
  - Each zone is patrolled by a GROUP of 3 drones:
        2 AIRBORNE, flying the same circular orbit 180 deg apart so their
          sensor-coverage disks always overlap -> no blindspot in the zone.
        1 STANDBY, charging at base, ready to relieve.
  - Continuous-coverage relief: when an airborne drone runs low it requests
    relief; the standby launches and takes its orbit slot; once the relief is
    on station the tired drone RTBs (returns to base) and becomes the new
    standby. Two drones are always airborne per zone -> sorties rotate, the
    zone is never left uncovered.

State machine per drone:  CHARGING -> TRANSIT_OUT -> ON_STATION -> RTB -> CHARGING

Run:  python3 real_map_patrol_sim.py
"""

import math

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon
import osmnx as ox

from real_map_patrolling_routes import (
    load_area, detect_priority_zones,
    haversine_m, graph_center,
    SECTOR_COLORS,
)


# ==========================================================
# Simulation tuning
# ==========================================================

NUM_GROUPS = 3                  # patrol zones / flights
AIRBORNE_PER_GROUP = 2          # always-on-station drones per zone
                                # (+1 standby each -> 3 drones per group)

STEP_M = 35.0                   # metres every drone moves per step (CONSTANT)
SENSOR_RADIUS_M = 320.0         # ground coverage radius of each drone's camera

ORBIT_MIN_M = 140.0             # clamp the designated orbit radius
ORBIT_MAX_M = 300.0             # (kept <= sensor radius so opposite drones'
                                #  disks overlap through the zone centre)

BATTERY_FULL = 520              # battery measured in "steps of flight"
SERVICE_STEPS = 15             # battery-swap turnaround at base (ground crew)
                               # a returned drone is ready again this fast

RELIEF_MARGIN = 120            # request relief while this much buffer remains
CRITICAL_MARGIN = 25           # force RTB no matter what at this buffer

CONTROL_COLOR = "#00e5ff"
EARTH_M_PER_DEG = 111320.0


# ==========================================================
# Geometry
# ==========================================================

def offset_latlon(center, dx_m, dy_m):
    """Shift a (lat,lon) point by east/north metres."""
    lat, lon = center
    dlat = dy_m / EARTH_M_PER_DEG
    dlon = dx_m / (EARTH_M_PER_DEG * math.cos(math.radians(lat)))
    return (lat + dlat, lon + dlon)


def orbit_point(center, radius_m, angle):
    return offset_latlon(center, radius_m * math.cos(angle),
                         radius_m * math.sin(angle))


def circle_polygon(center, radius_m, nseg=48):
    """Return (lons, lats) tracing a circle — for coverage disks / zone rings."""
    pts = [orbit_point(center, radius_m, 2 * math.pi * i / nseg)
           for i in range(nseg + 1)]
    return [p[1] for p in pts], [p[0] for p in pts]


def resample_path(coords, spacing_m=STEP_M):
    """Resample a (lat,lon) polyline to evenly spaced points (constant speed)."""
    if len(coords) < 2:
        return list(coords)
    lats = np.array([c[0] for c in coords])
    lons = np.array([c[1] for c in coords])
    seg = np.array([haversine_m(lats[i], lons[i], lats[i + 1], lons[i + 1])
                    for i in range(len(coords) - 1)])
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total < spacing_m:
        return [coords[0], coords[-1]]
    n = max(1, int(round(total / spacing_m)))
    targets = np.linspace(0.0, total, n + 1)
    out_lat = np.interp(targets, cum, lats)
    out_lon = np.interp(targets, cum, lons)
    return list(zip(out_lat, out_lon))


# ==========================================================
# Control center
# ==========================================================

def detect_control_center(G):
    """Find a police station for the control center, else use the map centre."""
    center = graph_center(G)
    try:
        feats = ox.features_from_point(center, tags={"amenity": "police"},
                                       dist=2200)
        if len(feats):
            pt = feats.iloc[0].geometry.centroid
            print(f"[control] police station found -> control center at "
                  f"({pt.y:.5f}, {pt.x:.5f})")
            return (float(pt.y), float(pt.x))
    except Exception as exc:  # noqa: BLE001
        print(f"[control] police lookup failed ({exc})")
    print(f"[control] no police station; control center = map centre {center}")
    return center


# ==========================================================
# Patrol zones (cluster priority POIs -> zones with a coverage radius)
# ==========================================================

def _kmeans(points, k, iters=80):
    n = len(points)
    k = min(k, n)
    rng = np.random.default_rng(7)
    centers = points[rng.choice(n, k, replace=False)].copy()
    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        d = np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=2)
        new = d.argmin(axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
        for c in range(k):
            m = points[labels == c]
            if len(m):
                centers[c] = m.mean(axis=0)
    return labels, centers


def build_patrol_zones(zones, num_groups):
    """Cluster priority POIs into patrol zones, each with center + orbit radius."""
    pts = np.array([[z["lat"], z["lon"]] for z in zones])
    labels, centers = _kmeans(pts, num_groups)

    patrol_zones = []
    for c in range(len(centers)):
        members = pts[labels == c]
        if not len(members):
            continue
        center = (float(centers[c][0]), float(centers[c][1]))
        spread = max(haversine_m(center[0], center[1], la, lo)
                     for la, lo in members)
        radius = float(np.clip(spread, ORBIT_MIN_M, ORBIT_MAX_M))
        patrol_zones.append({"center": center, "radius": radius,
                             "members": len(members)})
        print(f"[zone] Zone {c+1}: center=({center[0]:.5f},{center[1]:.5f}) "
              f"orbit r={radius:.0f}m coverage r={radius+SENSOR_RADIUS_M:.0f}m "
              f"({len(members)} POIs)")
    return patrol_zones


# ==========================================================
# Drone
# ==========================================================

class Drone:
    def __init__(self, did, group_id, base):
        self.id = did
        self.group_id = group_id
        self.base = base
        self.pos = base
        self.battery = BATTERY_FULL
        self.state = "CHARGING"
        self.service = 0          # battery-swap countdown when at base
        self.slot = None          # which orbit slot it holds (0..AIRBORNE-1)
        self.center = None
        self.radius = None
        self.angle = 0.0
        self.route = []           # transit polyline
        self.idx = 0
        self.relief_requested = False

    def ready(self):
        return self.state == "CHARGING"

    def home_steps(self):
        return haversine_m(self.pos[0], self.pos[1],
                           self.base[0], self.base[1]) / STEP_M

    def launch(self, slot, center, radius, n_slots):
        self.slot = slot
        self.center = center
        self.radius = radius
        self.target_angle = 2 * math.pi * slot / n_slots
        entry = orbit_point(center, radius, self.target_angle)
        self.route = resample_path([self.pos, entry])
        self.idx = 0
        self.state = "TRANSIT_OUT"
        self.relief_requested = False

    def start_rtb(self):
        self.route = resample_path([self.pos, self.base])
        self.idx = 0
        self.state = "RTB"

    def step(self):
        if self.state == "CHARGING":
            pass                                    # full, parked, ready

        elif self.state == "SERVICING":             # battery swap at base
            self.service -= 1
            if self.service <= 0:
                self.battery = BATTERY_FULL
                self.state = "CHARGING"

        elif self.state == "TRANSIT_OUT":
            self.idx = min(self.idx + 1, len(self.route) - 1)
            self.pos = self.route[self.idx]
            self.battery -= 1
            if self.idx >= len(self.route) - 1:
                self.angle = self.target_angle
                self.pos = orbit_point(self.center, self.radius, self.angle)
                self.state = "ON_STATION"

        elif self.state == "ON_STATION":
            self.angle += STEP_M / self.radius      # constant linear speed
            self.pos = orbit_point(self.center, self.radius, self.angle)
            self.battery -= 1
            if self.battery <= self.home_steps() + RELIEF_MARGIN:
                self.relief_requested = True
            if self.battery <= self.home_steps() + CRITICAL_MARGIN:
                self.start_rtb()

        elif self.state == "RTB":
            self.idx = min(self.idx + 1, len(self.route) - 1)
            self.pos = self.route[self.idx]
            self.battery -= 1
            if self.idx >= len(self.route) - 1:
                self.pos = self.base
                self.state = "SERVICING"
                self.service = SERVICE_STEPS
                self.slot = None
                self.relief_requested = False


# ==========================================================
# Patrol group (3 drones: 2 airborne + 1 standby) and fleet
# ==========================================================

class Group:
    def __init__(self, gid, zone, base):
        self.id = gid
        self.center = zone["center"]
        self.radius = zone["radius"]
        self.n_slots = AIRBORNE_PER_GROUP
        self.drones = [Drone(gid * 10 + i + 1, gid, base)
                       for i in range(AIRBORNE_PER_GROUP + 1)]

        # Launch initial airborne drones into their slots. Stagger battery so
        # the two airborne drones don't run low simultaneously (otherwise the
        # single standby could not relieve both at once).
        for slot in range(AIRBORNE_PER_GROUP):
            d = self.drones[slot]
            if slot > 0:
                d.battery = int(0.55 * BATTERY_FULL)
            d.launch(slot, self.center, self.radius, self.n_slots)

    def _in_slot(self, slot):
        return [d for d in self.drones
                if d.slot == slot and d.state in ("TRANSIT_OUT", "ON_STATION")]

    def _standby(self):
        for d in self.drones:
            if d.ready():
                return d
        return None

    def dispatch(self):
        for slot in range(self.n_slots):
            occ = self._in_slot(slot)
            if not occ:                              # slot empty -> fill it
                d = self._standby()
                if d:
                    d.launch(slot, self.center, self.radius, self.n_slots)
                continue
            incumbent = next((d for d in occ if d.state == "ON_STATION"), None)
            inbound = any(d.state == "TRANSIT_OUT" for d in occ)
            if incumbent and incumbent.relief_requested and not inbound:
                d = self._standby()
                if d:
                    d.launch(slot, self.center, self.radius, self.n_slots)

    def handoff(self):
        # When a relief reaches station, the tired incumbent in that slot RTBs.
        for slot in range(self.n_slots):
            on = [d for d in self.drones
                  if d.slot == slot and d.state == "ON_STATION"]
            if len(on) >= 2:
                for d in on:
                    if d.relief_requested:
                        d.start_rtb()
                        break


class Fleet:
    def __init__(self, zones, base):
        self.base = base
        self.groups = [Group(g, z, base) for g, z in enumerate(zones)]
        self.relief_count = 0

    @property
    def drones(self):
        return [d for g in self.groups for d in g.drones]

    def step(self):
        for g in self.groups:
            before_out = sum(d.state == "TRANSIT_OUT" for d in g.drones)
            g.dispatch()
            after_out = sum(d.state == "TRANSIT_OUT" for d in g.drones)
            self.relief_count += max(0, after_out - before_out)
        for d in self.drones:
            d.step()
        for g in self.groups:
            g.handoff()

    def stats(self):
        ds = self.drones
        on = sum(d.state == "ON_STATION" for d in ds)
        out = sum(d.state == "TRANSIT_OUT" for d in ds)
        rtb = sum(d.state == "RTB" for d in ds)
        chg = sum(d.state in ("CHARGING", "SERVICING") for d in ds)
        # a zone is "covered" if it has 2 drones on/inbound to its slots
        covered = 0
        for g in self.groups:
            slots_filled = sum(1 for s in range(g.n_slots) if g._in_slot(s))
            if slots_filled == g.n_slots:
                covered += 1
        return on, out, rtb, chg, covered


# ==========================================================
# Visualization
# ==========================================================

def build_background(ax, G):
    segments = []
    for u, v, data in G.edges(data=True):
        geom = data.get("geometry")
        if geom is not None:
            xs, ys = geom.xy
            segments.append(list(zip(xs, ys)))
        else:
            segments.append([(G.nodes[u]["x"], G.nodes[u]["y"]),
                             (G.nodes[v]["x"], G.nodes[v]["y"])])
    ax.add_collection(LineCollection(segments, colors="#2a2a2a",
                                     linewidths=0.5, zorder=1))
    xs = [d["x"] for _, d in G.nodes(data=True)]
    ys = [d["y"] for _, d in G.nodes(data=True)]
    ax.set_xlim(min(xs), max(xs))
    ax.set_ylim(min(ys), max(ys))
    ax.set_aspect("equal")
    ax.set_facecolor("#0d0d0d")


def run_animation(G, zones, base, patrol_zones):
    fleet = Fleet(patrol_zones, base)

    fig, ax = plt.subplots(figsize=(13, 9))
    fig.patch.set_facecolor("#0d0d0d")
    build_background(ax, G)

    # priority POIs
    ax.scatter([z["lon"] for z in zones], [z["lat"] for z in zones],
               c="#ff3b3b", s=16, marker="*", alpha=0.7, zorder=3)

    # designated patrol zones: orbit ring + coverage ring
    for gi, pz in enumerate(patrol_zones):
        color = SECTOR_COLORS[gi % len(SECTOR_COLORS)]
        ox_, oy_ = circle_polygon(pz["center"], pz["radius"])
        ax.plot(ox_, oy_, color=color, lw=1.2, alpha=0.5, zorder=2)
        cx_, cy_ = circle_polygon(pz["center"], pz["radius"] + SENSOR_RADIUS_M)
        ax.plot(cx_, cy_, color=color, lw=0.8, ls="--", alpha=0.35, zorder=2)
        ax.text(pz["center"][1], pz["center"][0], f"  ZONE {gi+1}",
                color=color, fontsize=8, zorder=3)

    # control center
    ax.scatter([base[1]], [base[0]], c=CONTROL_COLOR, s=320, marker="H",
               edgecolors="white", linewidths=1.5, zorder=6)
    ax.text(base[1], base[0], "  CONTROL / LAUNCH", color=CONTROL_COLOR,
            fontsize=9, va="center", zorder=6)

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Chinchwad Gav — Coordinated Drone Patrol Sorties "
                 "(2 airborne + 1 standby per zone)",
                 color="white", fontsize=12, pad=26)

    dynamic = []

    def update(frame):
        fleet.step()
        for a in dynamic:
            a.remove()
        dynamic.clear()

        for g in fleet.groups:
            color = SECTOR_COLORS[g.id % len(SECTOR_COLORS)]
            for d in g.drones:
                if d.state in ("CHARGING", "SERVICING"):
                    continue
                # sensor coverage disk (shows overlap / no blindspot)
                if d.state == "ON_STATION":
                    cx_, cy_ = circle_polygon(d.pos, SENSOR_RADIUS_M, nseg=28)
                    poly = Polygon(list(zip(cx_, cy_)), closed=True,
                                   facecolor=color, alpha=0.12,
                                   edgecolor="none", zorder=4)
                    ax.add_patch(poly)
                    dynamic.append(poly)
                marker = {"ON_STATION": "^", "TRANSIT_OUT": ">",
                          "RTB": "v"}[d.state]
                sc = ax.scatter([d.pos[1]], [d.pos[0]], c=color, s=110,
                                marker=marker, edgecolors="white",
                                linewidths=1.0, zorder=7)
                dynamic.append(sc)
                pct = int(100 * d.battery / BATTERY_FULL)
                tag = f"D{d.id} {pct}%"
                if d.relief_requested and d.state == "ON_STATION":
                    tag += " RELIEF"
                t = ax.text(d.pos[1], d.pos[0] + 0.0004, tag, color="white",
                            fontsize=6.0, ha="center", zorder=7)
                dynamic.append(t)

        on, out, rtb, chg, covered = fleet.stats()
        hud = (f"ZONES COVERED {covered}/{len(fleet.groups)}   |   "
               f"AIRBORNE {on}   LAUNCHING {out}   RTB {rtb}   "
               f"STANDBY {chg}   |   RELIEF SORTIES {fleet.relief_count}")
        ttl = ax.text(0.5, 1.005, hud, transform=ax.transAxes, color="white",
                      fontsize=10, ha="center", va="bottom",
                      fontweight="bold", zorder=8)
        dynamic.append(ttl)
        return dynamic

    global _ani
    _ani = FuncAnimation(fig, update, frames=8000, interval=55, blit=False)
    plt.show()


# ==========================================================
# Main
# ==========================================================

def main():
    G = load_area()
    zones = detect_priority_zones(G)
    base = detect_control_center(G)
    patrol_zones = build_patrol_zones(zones, NUM_GROUPS)

    total = len(patrol_zones) * (AIRBORNE_PER_GROUP + 1)
    print(f"\n[fleet] {len(patrol_zones)} patrol groups, "
          f"{AIRBORNE_PER_GROUP} airborne + 1 standby each = {total} drones")
    print(f"[fleet] battery={BATTERY_FULL} steps, battery-swap turnaround="
          f"{SERVICE_STEPS} steps, relief buffer={RELIEF_MARGIN}, "
          f"sensor r={SENSOR_RADIUS_M:.0f}m")
    print("[fleet] launching coordinated patrol sorties...\n")

    run_animation(G, zones, base, patrol_zones)


if __name__ == "__main__":
    main()
