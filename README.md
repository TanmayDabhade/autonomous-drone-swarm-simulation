# Drone Patrol Coordination for City Patrolling, Law Enforcement and Policing

Using real OpenStreetMap data to plan and simulate coordinated drone patrols for
public-safety and law-enforcement use in **Chinchwad Gav, Pune, Maharashtra**.

The area is a tightly packed gaon with a busy temple precinct and market lanes.
During festivals and ordinary peak hours it gets crowded and chaotic, and a
patrol car often can't physically reach a flashpoint quickly. My idea here is
simple: keep a small fleet of drones in the air over the high-footfall zones,
streaming live feed to control and to patrol cars, so an incident is *seen*
within seconds and a responding unit is already routed before it arrives.

This repo is my working-out of that idea, from a static route planner up to a
live, self-sustaining patrol simulation.

---

## Why I built it in two layers

I started from two toy grid simulations I already had (`drone.py`,
`search_rescue_2t.py`). They proved the algorithms (A\*, frontier exploration,
multi-drone sectoring) but on **fake** maps. The whole point of this project was
to drop the synthetic grid and reason about the **actual streets and actual
temples** of Chinchwad. So I split the work into two programs:

| File | Purpose |
|------|---------|
| `real_map_patrolling_routes.py` | **The planner.** Pulls the real map, finds priority zones, plans routes, and answers "if an incident happens *here*, who responds and how fast?" Outputs a static interactive map + a text briefing. |
| `real_map_patrol_sim.py` | **The live simulation.** Animates a coordinated patrol fleet flying continuous sorties over the real map, with battery management and automatic relief. Imports the map/zone logic from the planner so there's one source of truth. |

Keeping the planner's functions importable means the simulation never
re-implements map loading or zone detection — it just consumes them.

---

## Architecture

### The planner pipeline (`real_map_patrolling_routes.py`)

```
load_area ─▶ detect_priority_zones ─▶ annotate_priority ─▶ assign_sectors
   │              │                                            │
   │              │                                            ▼
   │              │                                     plan_patrol_routes
   │              ▼                                            │
   │        respond_to_incident ◀───────────────────────────-─┘
   ▼              │
render_map / print_report
```

Each stage hands a plain data structure to the next (a `networkx` graph, a list
of POI dicts, a `{sector: [nodes]}` dict, a `{drone: route}` dict). No stage
reaches into another's internals, so I can test or swap any one of them alone.

### The simulation (`real_map_patrol_sim.py`)

A small state machine per drone, coordinated by a dispatcher:

```
CHARGING ─▶ TRANSIT_OUT ─▶ ON_STATION ─▶ RTB ─▶ SERVICING ─▶ CHARGING
   ▲                                                            │
   └────────────────────────────────────────────────────────--─┘
```

Drones are grouped into **patrol groups** (one per zone). A `Group` owns its 3
drones and decides when to scramble a relief; a `Fleet` owns all groups and
steps the world forward one tick at a time.

---

## Key design decisions (and why)

### 1. Real map via `osmnx`, cached to disk
I use `osmnx` to download the live drive network for Chinchwad from
OpenStreetMap, and I detect priority zones from real OSM tags
(`amenity=place_of_worship`, `marketplace`, retail/commercial land use). On the
real data this finds 47 genuine POIs — Chittarao Ganesh Temple, Hanuman & Shani
Mandir, Chinchwad Gaon Bhaji Mandai, and so on.

I cache the downloaded graph to `chinchwad.graphml`. Re-downloading on every run
is slow and hammers the public Overpass API for no reason; the first run pays
the cost, every later run is instant and works offline.

### 2. The control center is a *real* police station
Rather than dropping the launch point arbitrarily, the simulation queries OSM for
`amenity=police` near the area and uses that as the control center / launch /
recovery point (falling back to the map centroid if none is tagged). It found a
real station at `(18.63987, 73.79502)`. Tying the base to a real facility makes
the response-time numbers mean something.

### 3. Air ETAs use straight-line distance; car ETAs use the road graph
Drones fly over buildings, cars don't. So in `respond_to_incident` the **drone**
ETA is great-circle distance ÷ cruise speed, while the **patrol car** ETA is a
true `networkx` shortest-path along the road network ÷ urban speed. On a demo
incident by the temple, the drone is overhead in ~4 s while the car is ~5.4 min
out by road — that gap *is* the entire value proposition, so I wanted it computed
honestly rather than assumed.

### 4. Patrol groups: 2 airborne + 1 standby (not sectors + a spare pool)
My first cut split the area into N sectors with one drone each and a shared pool
of reserves. It worked, but it didn't *guarantee* overlap — a single drone per
sector leaves blindspots, and a relief could arrive late.

So I rebuilt it around the model that actually matches how you'd run patrol
sorties: each zone is held by a **group of 3** — two drones airborne on the
**same circular orbit, 180° apart**, plus one standby. Because the two are always
on opposite sides of the orbit and the orbit radius is kept ≤ the sensor radius,
their coverage disks overlap through the centre of the zone. No blindspot, by
construction.

### 5. Clean circular orbits with a designated coverage radius
The early version stitched patrol loops out of greedy nearest-neighbour tours
over road nodes. They zig-zagged, had no defined coverage area, and looked
nothing like a real patrol pattern. I replaced them with **constant-radius
orbits** around each zone centre. Each zone now has a clearly drawn orbit ring, a
dashed coverage ring (`orbit + sensor radius`), and each on-station drone renders
its translucent sensor disk so the overlap is visible at a glance.

### 6. Continuous coverage via battery-swap turnaround
This was the hardest part to get right. I want **two drones always airborne per
zone**, with only one standby. The naïve "fly home and recharge" model can't
sustain that — while one drone is being relieved, all three in the group are
committed, and if the other airborne drone then hits critical battery the zone
loses a slot. Measured, the recharge model dropped coverage ~34% of the time.

The fix is also the realistic one: ground crews **swap the battery** in seconds
rather than waiting for a recharge. So a returned drone goes through a short
`SERVICING` state (battery swap) and is ready again fast. With that turnaround,
plus staggering the two airborne drones' batteries at launch so they never run
low simultaneously, coverage holds at **0 gaps over 7,400 simulated steps**.

### 7. Relief logic with a buffer, and a failsafe
A drone requests relief while it still has a `RELIEF_MARGIN` buffer — early
enough that the standby can launch and reach station *before* the tired drone has
to leave. The hand-off only happens once the relief is actually on-station, so
the slot is never empty during a swap. A separate `CRITICAL_MARGIN` forces a
return-to-base no matter what, so a drone never strands itself trying to hold a
slot.

---

## Bugs I hit and fixed

- **"Hyperlooping" — inconsistent drone speed.** Drones appeared to teleport
  along one segment and crawl along the next. The cause was a carry-over bug in
  my path resampler: the spacing drifted at every segment boundary. I rewrote
  `resample_path` using proper cumulative arc-length interpolation. Verified the
  point spacing is now 34–35 m everywhere (target 35), and orbits are inherently
  constant-speed since equal angle = equal arc.

- **Coverage gaps under the spare-pool model.** Covered above — solved by moving
  to the 2+1 group model and the battery-swap turnaround.

---

## Running it

```bash
pip install osmnx folium        # also pulls networkx, geopandas, shapely
```

**Planner — static map + incident briefing:**
```bash
python3 real_map_patrolling_routes.py
```
Writes `chinchwad_patrol_map.html` (opens in your browser) and prints a
coordination report: priority zones, per-drone patrol loops, and an incident
response advisory with drone vs. car ETAs.

**Simulation — live coordinated sorties:**
```bash
python3 real_map_patrol_sim.py
```
Opens an animation over the real street network. The HUD shows
`ZONES COVERED x/y | AIRBORNE | LAUNCHING | RTB | STANDBY | RELIEF SORTIES`.
Marker shapes: `^` on-station, `>` outbound, `v` returning. Each on-station drone
draws its sensor-coverage disk.

---

## Tunable parameters

**Planner** (`real_map_patrolling_routes.py`): `NUM_DRONES`, `WAYPOINTS_PER_SECTOR`,
`DRONE_SPEED_MPS`, `CAR_SPEED_MPS`, `PRIORITY_TAGS`, the `PLACE_QUERIES` /
fallback box.

**Simulation** (`real_map_patrol_sim.py`): `NUM_GROUPS`, `AIRBORNE_PER_GROUP`,
`SENSOR_RADIUS_M`, `ORBIT_MIN_M` / `ORBIT_MAX_M`, `BATTERY_FULL`,
`SERVICE_STEPS`, `RELIEF_MARGIN`, `CRITICAL_MARGIN`, `STEP_M`.

---

## Honest limitations

- **Drone flight is modelled as free aerial movement** (straight transits +
  circular orbits). Real operations must respect no-fly zones, altitude rules,
  and line-of-sight regulations — none of that is enforced here.
- **No air-traffic deconfliction yet.** The two drones in a group are kept 180°
  apart so they don't collide, but there's no general min-separation check
  between groups or during transit.
- **Coverage is geometric, not visibility-based.** The sensor disk is a flat
  radius; it doesn't account for buildings blocking the camera's line of sight.
- **Battery/speed numbers are illustrative.** They're tuned so the simulation is
  legible, not calibrated to a specific airframe.

## Where I'd take it next

- Click-to-drop an incident on the live map: pull the nearest airborne drone off
  its orbit to respond, auto-launch the standby to backfill the slot.
- Minimum-separation deconfliction between all drones.
- Line-of-sight-aware coverage using the building footprints OSM already gives me.
- Replace the demo incident in the planner with a feed of real call locations.
# autonomous-drone-swarm-simulation
