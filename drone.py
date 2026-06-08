import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import heapq
import random

GRID_SIZE = 40
OBSTACLE_PROBABILITY = 0.18
NUM_VICTIMS = 5
SENSOR_RANGE = 5
BATTERY_START = 1000

UNKNOWN = -1
FREE = 0
OBSTACLE = 1
VICTIM = 2
VISITED = 3

real_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
known_map = np.full((GRID_SIZE, GRID_SIZE), UNKNOWN, dtype=int)

home_pos = (0, 0)
drone_pos = home_pos

battery = BATTERY_START
path = []
current_path = []

victims_found = []
detected_victims = []

returning_home = False
mission_complete = False


def generate_world():
    global real_map

    for y in range(GRID_SIZE):
        for x in range(GRID_SIZE):
            if random.random() < OBSTACLE_PROBABILITY:
                real_map[y, x] = OBSTACLE

    real_map[home_pos[1], home_pos[0]] = FREE

    placed = 0
    while placed < NUM_VICTIMS:
        x = random.randint(0, GRID_SIZE - 1)
        y = random.randint(0, GRID_SIZE - 1)

        if real_map[y, x] == FREE and (x, y) != home_pos:
            real_map[y, x] = VICTIM
            placed += 1


def in_bounds(pos):
    x, y = pos
    return 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE


def neighbors(pos):
    x, y = pos
    moves = [
        (x + 1, y),
        (x - 1, y),
        (x, y + 1),
        (x, y - 1)
    ]
    return [p for p in moves if in_bounds(p)]


def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def is_walkable(pos):
    x, y = pos

    if not in_bounds(pos):
        return False

    return known_map[y, x] in [FREE, VISITED, VICTIM]


def scan_area():
    global known_map, detected_victims

    x0, y0 = drone_pos

    for dy in range(-SENSOR_RANGE, SENSOR_RANGE + 1):
        for dx in range(-SENSOR_RANGE, SENSOR_RANGE + 1):
            x = x0 + dx
            y = y0 + dy

            if not in_bounds((x, y)):
                continue

            distance = abs(dx) + abs(dy)

            if distance <= SENSOR_RANGE:
                known_map[y, x] = real_map[y, x]

                if real_map[y, x] == VICTIM:
                    victim_pos = (x, y)

                    if victim_pos not in victims_found and victim_pos not in detected_victims:
                        detected_victims.append(victim_pos)
                        print(f"Victim detected at {victim_pos}")


def astar(start, goal):
    open_set = []
    heapq.heappush(open_set, (0, start))

    came_from = {}
    g_score = {start: 0}

    while open_set:
        _, current = heapq.heappop(open_set)

        if current == goal:
            result = []

            while current in came_from:
                result.append(current)
                current = came_from[current]

            result.reverse()
            return result

        for nxt in neighbors(current):
            if not is_walkable(nxt):
                continue

            new_cost = g_score[current] + 1

            if nxt not in g_score or new_cost < g_score[nxt]:
                came_from[nxt] = current
                g_score[nxt] = new_cost
                priority = new_cost + heuristic(nxt, goal)
                heapq.heappush(open_set, (priority, nxt))

    return []


def path_to_nearest_detected_victim():
    if not detected_victims:
        return None

    best_path = None
    best_victim = None
    best_length = float("inf")

    for victim in detected_victims:
        candidate = astar(drone_pos, victim)

        if candidate and len(candidate) < best_length:
            best_path = candidate
            best_victim = victim
            best_length = len(candidate)

    if best_path and best_victim:
        detected_victims.remove(best_victim)

    return best_path


def is_frontier(cell):
    x, y = cell

    if known_map[y, x] not in [FREE, VISITED]:
        return False

    for nx, ny in neighbors(cell):
        if known_map[ny, nx] == UNKNOWN:
            return True

    return False


def find_frontiers():
    frontiers = []

    for y in range(GRID_SIZE):
        for x in range(GRID_SIZE):
            if is_frontier((x, y)):
                frontiers.append((x, y))

    return frontiers


def choose_best_frontier():
    frontiers = find_frontiers()

    best_path = None
    best_length = float("inf")

    for frontier in frontiers:
        candidate = astar(drone_pos, frontier)

        if candidate and len(candidate) < best_length:
            best_path = candidate
            best_length = len(candidate)

    return best_path


def calculate_coverage():
    known_cells = np.sum(known_map != UNKNOWN)
    total_cells = GRID_SIZE * GRID_SIZE
    return round((known_cells / total_cells) * 100, 2)


def step():
    global drone_pos, battery, current_path
    global returning_home, mission_complete

    if battery <= 0 or mission_complete:
        return

    scan_area()

    x, y = drone_pos
    known_map[y, x] = VISITED

    if real_map[y, x] == VICTIM and drone_pos not in victims_found:
        victims_found.append(drone_pos)
        print(f"Victim rescued at {drone_pos}")

        if drone_pos in detected_victims:
            detected_victims.remove(drone_pos)

    if len(victims_found) == NUM_VICTIMS and not returning_home:
        print("All victims found. Returning to base using shortest known path.")
        current_path = astar(drone_pos, home_pos)
        returning_home = True

    if returning_home:
        if drone_pos == home_pos:
            mission_complete = True
            print("Drone returned to base. Mission complete.")
            return

        if not current_path:
            current_path = astar(drone_pos, home_pos)

            if not current_path:
                print("No known route back to base.")
                return

    else:
        if not current_path:
            current_path = path_to_nearest_detected_victim()

            if not current_path:
                current_path = choose_best_frontier()

            if not current_path:
                print("No more reachable frontiers.")
                return

    if current_path:
        drone_pos = current_path.pop(0)
        path.append(drone_pos)
        battery -= 1


def draw(frame):
    step()

    ax.clear()

    display = np.zeros((GRID_SIZE, GRID_SIZE, 3))

    for y in range(GRID_SIZE):
        for x in range(GRID_SIZE):
            cell = known_map[y, x]

            if cell == UNKNOWN:
                display[y, x] = [0.15, 0.15, 0.15]
            elif cell == FREE:
                display[y, x] = [0.9, 0.9, 0.9]
            elif cell == OBSTACLE:
                display[y, x] = [0.0, 0.0, 0.0]
            elif cell == VICTIM:
                display[y, x] = [1.0, 0.2, 0.2]
            elif cell == VISITED:
                display[y, x] = [0.55, 0.75, 1.0]

    ax.imshow(display)

    if len(path) > 1:
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        ax.plot(xs, ys, linewidth=1.4)

    if current_path:
        xs = [p[0] for p in current_path]
        ys = [p[1] for p in current_path]
        path_color = "#ff7f0e" if returning_home else "#1f77b4"
        ax.plot(xs, ys, linestyle="--", linewidth=1.2, color=path_color)

    if detected_victims:
        xs = [p[0] for p in detected_victims]
        ys = [p[1] for p in detected_victims]
        ax.scatter(xs, ys, s=90, marker="o")

    ax.scatter(home_pos[0], home_pos[1], s=130, marker="s")
    ax.scatter(drone_pos[0], drone_pos[1], s=140, marker="^")

    coverage = calculate_coverage()

    if mission_complete:
        status = "MISSION COMPLETE"
    elif returning_home:
        status = "RETURNING TO BASE"
    else:
        status = "SEARCHING"

    ax.set_title(
        f"{status} | "
        f"Victims: {len(victims_found)}/{NUM_VICTIMS} | "
        f"Battery: {battery} | "
        f"Coverage: {coverage}%"
    )

    ax.set_xticks([])
    ax.set_yticks([])


generate_world()
path.append(drone_pos)
scan_area()

fig, ax = plt.subplots(figsize=(7, 7))
ani = FuncAnimation(fig, draw, frames=3000, interval=70)
plt.show()