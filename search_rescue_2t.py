import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import heapq
import random

# ==========================================================
# Multi-Drone Urban Recon + Ground Rescue Route Planner
# ==========================================================

GRID_W = 90
GRID_H = 60

TERRITORY_A_WIDTH = 12

NUM_DRONES = 5
NUM_RESCUE_POINTS = 3
NUM_HAZARD_ZONES = 18

SENSOR_RANGE = 5
BATTERY_START = 3000

UNKNOWN = -1
ROAD = 0
BUILDING = 1
HAZARD = 2
RESCUE_POINT = 3
TERRITORY_A = 4
OPEN_AREA = 5

real_map = np.full((GRID_H, GRID_W), BUILDING, dtype=int)
known_map = np.full((GRID_H, GRID_W), UNKNOWN, dtype=int)
scanned_mask = np.zeros((GRID_H, GRID_W), dtype=bool)

LAUNCH_POINT = (3, GRID_H // 2)
GROUND_BASE = (3, GRID_H // 2 + 5)

drones = []
rescue_points = []
hazard_cells = []
ground_routes = []

routes_computed = False
mission_complete = False


# ==========================================================
# Utility Functions
# ==========================================================

def in_bounds(pos):
    x, y = pos
    return 0 <= x < GRID_W and 0 <= y < GRID_H


def neighbors_4(pos):
    x, y = pos
    moves = [
        (x + 1, y),
        (x - 1, y),
        (x, y + 1),
        (x, y - 1),
    ]
    return [p for p in moves if in_bounds(p)]


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def line_path(start, goal):
    """
    Simple grid movement from start to goal.
    Used for drone flight paths. Drones fly over buildings,
    so this does not check ground obstacles.
    """
    x, y = start
    gx, gy = goal
    path = []

    while (x, y) != (gx, gy):
        if x < gx:
            x += 1
        elif x > gx:
            x -= 1
        elif y < gy:
            y += 1
        elif y > gy:
            y -= 1

        path.append((x, y))

    return path


def horizontal_path(start, end_x):
    x, y = start
    path = []

    step = 1 if end_x > x else -1

    for nx in range(x + step, end_x + step, step):
        path.append((nx, y))

    return path


def vertical_path(start, end_y):
    x, y = start
    path = []

    step = 1 if end_y > y else -1

    for ny in range(y + step, end_y + step, step):
        path.append((x, ny))

    return path


# ==========================================================
# City Generation
# ==========================================================

def carve_road_rect(x1, y1, x2, y2):
    x1 = max(TERRITORY_A_WIDTH, min(GRID_W - 1, x1))
    x2 = max(TERRITORY_A_WIDTH, min(GRID_W - 1, x2))
    y1 = max(0, min(GRID_H - 1, y1))
    y2 = max(0, min(GRID_H - 1, y2))

    xa, xb = sorted([x1, x2])
    ya, yb = sorted([y1, y2])

    real_map[ya:yb + 1, xa:xb + 1] = ROAD


def generate_city():
    """
    Builds a more complex rough city:
    - Territory A staging zone
    - Major roads
    - Smaller irregular roads and alleys
    - Open areas / plazas
    - Hazard zones
    - Rescue points placed inside Territory B
    """

    # Territory A
    real_map[:, :TERRITORY_A_WIDTH] = TERRITORY_A

    # Main access corridor from Territory A into Territory B
    mid = GRID_H // 2
    carve_road_rect(TERRITORY_A_WIDTH, mid - 1, GRID_W - 1, mid + 1)

    # Major horizontal roads
    major_y = [6, 13, 21, 30, 39, 48, 55]
    for y in major_y:
        width = random.choice([1, 2])
        carve_road_rect(TERRITORY_A_WIDTH, y, GRID_W - 1, y + width)

    # Major vertical roads
    major_x = [14, 22, 33, 45, 58, 71, 84]
    for x in major_x:
        width = random.choice([1, 2])
        carve_road_rect(x, 0, x + width, GRID_H - 1)

    # Irregular alleys and side streets
    for _ in range(55):
        if random.random() < 0.55:
            y = random.randint(4, GRID_H - 5)
            x1 = random.randint(TERRITORY_A_WIDTH + 2, GRID_W - 20)
            length = random.randint(5, 22)
            carve_road_rect(x1, y, min(x1 + length, GRID_W - 1), y)
        else:
            x = random.randint(TERRITORY_A_WIDTH + 3, GRID_W - 4)
            y1 = random.randint(3, GRID_H - 14)
            length = random.randint(5, 16)
            carve_road_rect(x, y1, x, min(y1 + length, GRID_H - 1))

    # Open areas / plazas
    for _ in range(7):
        x = random.randint(TERRITORY_A_WIDTH + 8, GRID_W - 14)
        y = random.randint(5, GRID_H - 10)
        w = random.randint(4, 9)
        h = random.randint(3, 7)

        for yy in range(y, min(y + h, GRID_H)):
            for xx in range(x, min(x + w, GRID_W)):
                if in_bounds((xx, yy)):
                    real_map[yy, xx] = OPEN_AREA

    # Add some imperfect blockages inside the city
    for _ in range(30):
        x = random.randint(TERRITORY_A_WIDTH + 5, GRID_W - 6)
        y = random.randint(4, GRID_H - 5)

        if real_map[y, x] == ROAD and random.random() < 0.7:
            real_map[y, x] = BUILDING

    # Launch and ground base
    real_map[LAUNCH_POINT[1], LAUNCH_POINT[0]] = TERRITORY_A
    real_map[GROUND_BASE[1], GROUND_BASE[0]] = TERRITORY_A

    # Hazard zones
    placed = 0
    while placed < NUM_HAZARD_ZONES:
        x = random.randint(TERRITORY_A_WIDTH + 8, GRID_W - 5)
        y = random.randint(4, GRID_H - 5)

        if real_map[y, x] in [ROAD, OPEN_AREA]:
            radius = random.choice([1, 1, 2])

            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    hx = x + dx
                    hy = y + dy

                    if in_bounds((hx, hy)) and real_map[hy, hx] in [ROAD, OPEN_AREA]:
                        if manhattan((x, y), (hx, hy)) <= radius:
                            real_map[hy, hx] = HAZARD
                            hazard_cells.append((hx, hy))

            placed += 1

    # Rescue points
    placed = 0
    attempts = 0

    while placed < NUM_RESCUE_POINTS and attempts < 5000:
        attempts += 1
        x = random.randint(GRID_W // 2, GRID_W - 6)
        y = random.randint(6, GRID_H - 6)

        if real_map[y, x] in [ROAD, OPEN_AREA]:
            rescue_points.append((x, y))
            real_map[y, x] = RESCUE_POINT
            placed += 1

    if placed < NUM_RESCUE_POINTS:
        raise RuntimeError("Could not place all rescue points. Try another random seed.")


# ==========================================================
# Drone Class
# ==========================================================

class Drone:
    def __init__(self, drone_id, sector_y_min, sector_y_max):
        self.id = drone_id
        self.pos = LAUNCH_POINT
        self.battery = BATTERY_START

        self.sector_y_min = sector_y_min
        self.sector_y_max = sector_y_max
        self.sector_center_y = (sector_y_min + sector_y_max) // 2

        self.path_history = [LAUNCH_POINT]
        self.recon_path = self.build_recon_path()
        self.return_path = []

        self.state = "RECON"

        # Unique x corridor inside Territory A.
        # This keeps drones from sharing one vertical departure path.
        self.departure_x = LAUNCH_POINT[0] + self.id

    def build_recon_path(self):
        path = []

        departure_anchor = (LAUNCH_POINT[0] + self.id, LAUNCH_POINT[1])
        sector_entry = (LAUNCH_POINT[0] + self.id, self.sector_center_y)
        territory_b_entry = (TERRITORY_A_WIDTH + 1, self.sector_center_y)

        # Everyone launches at the same time, but fans out into separate corridors.
        path += line_path(LAUNCH_POINT, departure_anchor)
        path += vertical_path(departure_anchor, sector_entry[1])
        path += horizontal_path(sector_entry, territory_b_entry[0])

        # Coordinated sector sweep.
        # Each drone scans its assigned horizontal band.
        scan_lines = []
        y = self.sector_y_min + 2

        while y <= self.sector_y_max - 2:
            scan_lines.append(y)
            y += SENSOR_RANGE * 2

        if not scan_lines or scan_lines[-1] < self.sector_y_max - 4:
            scan_lines.append(max(self.sector_y_min + 1, self.sector_y_max - 2))

        current = territory_b_entry
        east_edge = GRID_W - 2
        west_edge = TERRITORY_A_WIDTH + 1
        direction_east = True

        for line_y in scan_lines:
            path += vertical_path(current, line_y)
            current = path[-1] if path else current

            if direction_east:
                path += horizontal_path(current, east_edge)
            else:
                path += horizontal_path(current, west_edge)

            current = path[-1]
            direction_east = not direction_east

        return path

    def scan(self):
        x0, y0 = self.pos

        for dy in range(-SENSOR_RANGE, SENSOR_RANGE + 1):
            for dx in range(-SENSOR_RANGE, SENSOR_RANGE + 1):
                x = x0 + dx
                y = y0 + dy

                if not in_bounds((x, y)):
                    continue

                if abs(dx) <= SENSOR_RANGE and abs(dy) <= SENSOR_RANGE:
                    known_map[y, x] = real_map[y, x]
                    scanned_mask[y, x] = True

    def start_return(self):
        """
        Return using the exact path the drone already flew.
        This prevents all drones from converging into one shared route.
        """
        if self.state not in ["RETURNING", "DONE"]:
            self.return_path = list(reversed(self.path_history[:-1]))
            self.state = "RETURNING"

    def step(self):
        if self.battery <= 0 or self.state == "DONE":
            return

        self.scan()

        if self.state == "RECON":
            if self.recon_path:
                self.pos = self.recon_path.pop(0)
                self.path_history.append(self.pos)
                self.battery -= 1
                self.scan()
            else:
                self.state = "HOLDING"

        elif self.state == "HOLDING":
            self.scan()

        elif self.state == "RETURNING":
            if self.return_path:
                self.pos = self.return_path.pop(0)
                self.path_history.append(self.pos)
                self.battery -= 1
                self.scan()
            else:
                self.pos = LAUNCH_POINT
                self.state = "DONE"


# ==========================================================
# Ground Route Planning
# ==========================================================

def is_ground_walkable(pos):
    x, y = pos

    if not in_bounds(pos):
        return False

    cell = known_map[y, x]

    return cell in [ROAD, OPEN_AREA, HAZARD, RESCUE_POINT, TERRITORY_A]


def ground_cell_cost(pos, penalty_cells=None):
    x, y = pos
    cell = known_map[y, x]

    cost = 1

    if cell == OPEN_AREA:
        cost += 1

    if cell == HAZARD:
        cost += 40

    # Penalty near hazards
    for hx, hy in hazard_cells:
        d = manhattan((x, y), (hx, hy))

        if d <= 5:
            cost += (6 - d) * 5

    # Make egress prefer a different route than ingress
    if penalty_cells and pos in penalty_cells:
        cost += 10

    return cost


def astar_ground(start, goal, penalty_cells=None):
    open_set = []
    heapq.heappush(open_set, (0, start))

    came_from = {}
    g_score = {start: 0}

    while open_set:
        _, current = heapq.heappop(open_set)

        if current == goal:
            path = []

            while current in came_from:
                path.append(current)
                current = came_from[current]

            path.reverse()
            return path

        for nxt in neighbors_4(current):
            if not is_ground_walkable(nxt):
                continue

            new_score = g_score[current] + ground_cell_cost(nxt, penalty_cells)

            if nxt not in g_score or new_score < g_score[nxt]:
                came_from[nxt] = current
                g_score[nxt] = new_score
                priority = new_score + manhattan(nxt, goal)
                heapq.heappush(open_set, (priority, nxt))

    return []


def route_risk_score(route):
    if not route:
        return 9999

    risk = 0

    for cell in route:
        x, y = cell

        if known_map[y, x] == HAZARD:
            risk += 25

        for hx, hy in hazard_cells:
            d = manhattan(cell, (hx, hy))

            if d <= 5:
                risk += (6 - d)

    return risk


def rescue_site_threat_score(rescue):
    score = 0

    for hx, hy in hazard_cells:
        d = manhattan(rescue, (hx, hy))

        if d <= 10:
            score += (11 - d)

    if score < 15:
        level = "LOW"
    elif score < 40:
        level = "MEDIUM"
    else:
        level = "HIGH"

    return score, level


def compute_ground_routes():
    global routes_computed, ground_routes

    ground_routes = []

    print("\n===== RECON COMPLETE =====")
    print("Threat assessment and route recommendations:\n")

    used_route_cells = set()

    for i, rescue in enumerate(rescue_points):
        threat_score, threat_level = rescue_site_threat_score(rescue)

        ingress = astar_ground(GROUND_BASE, rescue, penalty_cells=used_route_cells)
        ingress_penalty = set(ingress)

        egress = astar_ground(rescue, GROUND_BASE, penalty_cells=ingress_penalty)

        if not egress:
            egress = list(reversed(ingress))

        used_route_cells.update(ingress)

        route_data = {
            "team": i + 1,
            "rescue": rescue,
            "ingress": ingress,
            "egress": egress,
            "ingress_length": len(ingress),
            "egress_length": len(egress),
            "ingress_risk": route_risk_score(ingress),
            "egress_risk": route_risk_score(egress),
            "threat_score": threat_score,
            "threat_level": threat_level,
        }

        ground_routes.append(route_data)

    for route in ground_routes:
        print(
            f"Team {route['team']} -> Rescue Point {route['rescue']} | "
            f"Threat: {route['threat_level']} ({route['threat_score']}) | "
            f"Ingress: {route['ingress_length']} steps, risk {route['ingress_risk']} | "
            f"Egress: {route['egress_length']} steps, risk {route['egress_risk']}"
        )

    routes_computed = True


# ==========================================================
# Mission Logic
# ==========================================================

def reveal_territory_a():
    for y in range(GRID_H):
        for x in range(TERRITORY_A_WIDTH):
            known_map[y, x] = real_map[y, x]
            scanned_mask[y, x] = True


def territory_b_coverage():
    territory_b = known_map[:, TERRITORY_A_WIDTH:]
    known = np.sum(territory_b != UNKNOWN)
    total = territory_b.size
    return round((known / total) * 100, 2)


def known_rescue_points_count():
    count = 0

    for x, y in rescue_points:
        if known_map[y, x] == RESCUE_POINT:
            count += 1

    return count


def known_hazard_count():
    return int(np.sum(known_map == HAZARD))


def all_drones_finished_recon():
    return all(d.state in ["HOLDING", "RETURNING", "DONE"] for d in drones)


def all_drones_done():
    return all(d.state == "DONE" for d in drones)


def recon_ready_for_routes():
    return (
        all_drones_finished_recon()
        and known_rescue_points_count() == NUM_RESCUE_POINTS
        and territory_b_coverage() >= 95
    )


def collision_check():
    """
    2D collision warning.
    The launch point is allowed because all drones start there.
    """
    positions = {}

    for d in drones:
        if d.state == "DONE":
            continue

        if d.pos == LAUNCH_POINT:
            continue

        if d.pos in positions:
            return True, d.pos

        positions[d.pos] = d.id

    return False, None


# ==========================================================
# Visualization
# ==========================================================

def draw_map():
    display = np.zeros((GRID_H, GRID_W, 3))

    for y in range(GRID_H):
        for x in range(GRID_W):
            cell = known_map[y, x]

            if cell == UNKNOWN:
                display[y, x] = [0.08, 0.08, 0.08]

            elif cell == TERRITORY_A:
                display[y, x] = [0.25, 0.35, 1.00]

            elif cell == ROAD:
                display[y, x] = [0.70, 0.82, 0.96] if scanned_mask[y, x] else [0.85, 0.85, 0.85]

            elif cell == OPEN_AREA:
                display[y, x] = [0.55, 0.78, 0.55]

            elif cell == BUILDING:
                display[y, x] = [0.02, 0.02, 0.02]

            elif cell == HAZARD:
                display[y, x] = [1.00, 0.20, 0.05]

            elif cell == RESCUE_POINT:
                display[y, x] = [0.05, 1.00, 0.20]

    return display


def update(frame):
    global mission_complete

    if not mission_complete:
        for drone in drones:
            drone.step()

    if not routes_computed and recon_ready_for_routes():
        compute_ground_routes()

        for drone in drones:
            drone.start_return()

    if routes_computed and all_drones_done():
        mission_complete = True

    ax.clear()
    ax.imshow(draw_map())

    # Territory divider
    ax.axvline(TERRITORY_A_WIDTH - 0.5, linewidth=2)

    # Sector boundaries
    sector_height = GRID_H // NUM_DRONES
    for i in range(1, NUM_DRONES):
        y = i * sector_height
        ax.axhline(y - 0.5, linewidth=0.6, alpha=0.35)

    # Drone paths and drone positions
    for drone in drones:
        if len(drone.path_history) > 1:
            xs = [p[0] for p in drone.path_history]
            ys = [p[1] for p in drone.path_history]
            ax.plot(xs, ys, linewidth=1.1, alpha=0.8)

        # Offset only for visibility if multiple drones stack at launch.
        offset = (drone.id - 3) * 0.12
        ax.scatter(drone.pos[0] + offset, drone.pos[1] + offset, s=95, marker="^")
        ax.text(drone.pos[0] + 0.4, drone.pos[1] + 0.4, f"D{drone.id}", fontsize=8)

    # Launch and rescue base
    ax.scatter(LAUNCH_POINT[0], LAUNCH_POINT[1], s=170, marker="s")
    ax.text(LAUNCH_POINT[0] + 0.6, LAUNCH_POINT[1], "Launch", fontsize=8)

    ax.scatter(GROUND_BASE[0], GROUND_BASE[1], s=170, marker="P")
    ax.text(GROUND_BASE[0] + 0.6, GROUND_BASE[1] + 0.8, "Rescue Base", fontsize=8)

    # Draw rescue team routes after recon
    if routes_computed:
        route_colors = ["yellow", "lime", "cyan"]

        for idx, route in enumerate(ground_routes):
            color = route_colors[idx % len(route_colors)]

            ingress = route["ingress"]
            egress = route["egress"]

            if ingress:
                xs = [p[0] for p in ingress]
                ys = [p[1] for p in ingress]
                ax.plot(xs, ys, linewidth=2.5, color=color)

            if egress:
                xs = [p[0] for p in egress]
                ys = [p[1] for p in egress]
                ax.plot(xs, ys, linestyle="--", linewidth=2.0, color=color)

    collision, collision_pos = collision_check()

    if mission_complete:
        status = "MISSION COMPLETE"
    elif routes_computed:
        status = "ROUTES GENERATED | DRONES RETURNING ON ORIGINAL PATHS"
    else:
        status = "SIMULTANEOUS COORDINATED RECON"

    if collision:
        status += f" | COLLISION WARNING AT {collision_pos}"

    ax.set_title(
        f"{status} | "
        f"Rescue Points: {known_rescue_points_count()}/{NUM_RESCUE_POINTS} | "
        f"Hazards Mapped: {known_hazard_count()} | "
        f"Coverage: {territory_b_coverage()}%"
    )

    ax.set_xticks([])
    ax.set_yticks([])


# ==========================================================
# Setup
# ==========================================================

random.seed(14)

generate_city()
reveal_territory_a()

sector_height = GRID_H // NUM_DRONES

for i in range(NUM_DRONES):
    y_min = i * sector_height
    y_max = GRID_H - 1 if i == NUM_DRONES - 1 else ((i + 1) * sector_height - 1)

    drone = Drone(
        drone_id=i + 1,
        sector_y_min=y_min,
        sector_y_max=y_max,
    )

    drones.append(drone)

fig, ax = plt.subplots(figsize=(14, 8))
ani = FuncAnimation(fig, update, frames=3500, interval=45)
plt.show()