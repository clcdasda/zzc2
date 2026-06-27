import numpy as np
import heapq
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import time
import os

os.environ['MPLBACKEND'] = 'Agg'


class Dijkstra:
    def __init__(self, grid_size, obstacles):
        self.width, self.height = grid_size
        self.obstacles = set(obstacles)
        self.nodes_explored = 0

    def is_valid(self, pos):
        x, y = pos
        return (0 <= x < self.width and
                0 <= y < self.height and
                pos not in self.obstacles)

    def get_neighbors(self, pos):
        x, y = pos
        neighbors = [
            (x-1, y-1), (x, y-1), (x+1, y-1),
            (x-1, y),             (x+1, y),
            (x-1, y+1), (x, y+1), (x+1, y+1)
        ]
        valid = []
        for n in neighbors:
            if self.is_valid(n):
                dx = n[0] - x
                dy = n[1] - y
                if abs(dx) == 1 and abs(dy) == 1:
                    if (x + dx, y) not in self.obstacles and (x, y + dy) not in self.obstacles:
                        valid.append(n)
                else:
                    valid.append(n)
        return valid

    def get_cost(self, from_pos, to_pos):
        dx = abs(to_pos[0] - from_pos[0])
        dy = abs(to_pos[1] - from_pos[1])
        return 1.414 if (dx == 1 and dy == 1) else 1.0

    def find_path(self, start, goal):
        if not self.is_valid(start) or not self.is_valid(goal):
            return None

        dist = {start: 0}
        prev = {}
        pq = [(0, start)]
        visited = set()
        self.nodes_explored = 0

        while pq:
            d, u = heapq.heappop(pq)
            self.nodes_explored += 1

            if u in visited:
                continue
            visited.add(u)

            if u == goal:
                path = [goal]
                while path[-1] in prev:
                    path.append(prev[path[-1]])
                return path[::-1]

            for v in self.get_neighbors(u):
                if v in visited:
                    continue
                new_d = d + self.get_cost(u, v)
                if v not in dist or new_d < dist[v]:
                    dist[v] = new_d
                    prev[v] = u
                    heapq.heappush(pq, (new_d, v))
        return None


class AStar:
    def __init__(self, grid_size, obstacles):
        self.width, self.height = grid_size
        self.obstacles = set(obstacles)
        self.nodes_explored = 0

    def is_valid(self, pos):
        x, y = pos
        return (0 <= x < self.width and
                0 <= y < self.height and
                pos not in self.obstacles)

    def heuristic(self, pos, goal):
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])

    def get_neighbors(self, pos):
        x, y = pos
        neighbors = [
            (x-1, y-1), (x, y-1), (x+1, y-1),
            (x-1, y),             (x+1, y),
            (x-1, y+1), (x, y+1), (x+1, y+1)
        ]
        valid = []
        for n in neighbors:
            if self.is_valid(n):
                dx = n[0] - x
                dy = n[1] - y
                if abs(dx) == 1 and abs(dy) == 1:
                    if (x + dx, y) not in self.obstacles and (x, y + dy) not in self.obstacles:
                        valid.append(n)
                else:
                    valid.append(n)
        return valid

    def get_cost(self, from_pos, to_pos):
        dx = abs(to_pos[0] - from_pos[0])
        dy = abs(to_pos[1] - from_pos[1])
        return 1.414 if (dx == 1 and dy == 1) else 1.0

    def find_path(self, start, goal):
        if not self.is_valid(start) or not self.is_valid(goal):
            return None

        g = {start: 0}
        f = {start: self.heuristic(start, goal)}
        prev = {}
        pq = [(f[start], start)]
        closed = set()
        self.nodes_explored = 0

        while pq:
            _, u = heapq.heappop(pq)
            self.nodes_explored += 1

            if u in closed:
                continue
            closed.add(u)

            if u == goal:
                path = [goal]
                while path[-1] in prev:
                    path.append(prev[path[-1]])
                return path[::-1]

            for v in self.get_neighbors(u):
                if v in closed:
                    continue
                new_g = g[u] + self.get_cost(u, v)
                if v not in g or new_g < g[v]:
                    prev[v] = u
                    g[v] = new_g
                    f[v] = new_g + self.heuristic(v, goal)
                    heapq.heappush(pq, (f[v], v))
        return None


def create_simple_map():
    return {
        'name': 'Simple Map (15x15)',
        'grid_size': (15, 15),
        'obstacles': [(3,3),(3,4),(3,5), (7,7),(7,8),(7,9), (11,5),(11,6),(11,7)],
        'start': (0, 0),
        'goal': (14, 14)
    }


def create_medium_map():
    obstacles = []
    for i in range(5, 10): obstacles.append((5, i))
    for i in range(10, 15): obstacles.append((10, i)); obstacles.append((11, i))
    for i in range(5, 8): obstacles.append((15, i)); obstacles.append((16, i))
    for i in range(15, 20): obstacles.append((20, i))
    return {
        'name': 'Medium Map (25x25)',
        'grid_size': (25, 25),
        'obstacles': obstacles,
        'start': (0, 0),
        'goal': (24, 24)
    }


def create_complex_map():
    obstacles = []
    for i in range(5, 25):
        obstacles.append((i, 10)); obstacles.append((i, 20))
    for j in range(5, 25):
        obstacles.append((10, j)); obstacles.append((20, j))
    np.random.seed(42)
    for _ in range(20):
        x, y = np.random.randint(0, 30, 2)
        if (x, y) not in [(0,0),(29,29)]:
            obstacles.append((x, y))
    return {
        'name': 'Complex Map (30x30)',
        'grid_size': (30, 30),
        'obstacles': obstacles,
        'start': (0, 0),
        'goal': (29, 29)
    }


def create_maze_map():
    obstacles = []
    for i in range(20):
        if i != 0 and i != 19:
            obstacles.append((i, 0)); obstacles.append((i, 19))
            obstacles.append((0, i)); obstacles.append((19, i))
    for i in range(2, 18, 4):
        for j in range(2, 16): obstacles.append((i, j))
    for i in range(4, 18, 4):
        for j in range(4, 18): obstacles.append((i, j))
    return {
        'name': 'Maze Map (20x20)',
        'grid_size': (20, 20),
        'obstacles': obstacles,
        'start': (1, 1),
        'goal': (18, 18)
    }


def path_distance(path):
    d = 0
    for i in range(len(path) - 1):
        dx = abs(path[i+1][0] - path[i][0])
        dy = abs(path[i+1][1] - path[i][1])
        d += 1.414 if (dx == 1 and dy == 1) else 1.0
    return d


def visualize_comparison(grid_size, obstacles, paths, start, goal, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    algo_names = list(paths.keys())
    colors = ['#1f77b4', '#ff7f0e']

    for idx, ax in enumerate(axes):
        ax.set_xlim(-0.5, grid_size[0] - 0.5)
        ax.set_ylim(-0.5, grid_size[1] - 0.5)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title(algo_names[idx], fontsize=13, fontweight='bold')

        for i in range(grid_size[0]):
            for j in range(grid_size[1]):
                rect = patches.Rectangle((i-0.5, j-0.5), 1, 1,
                                         linewidth=0.3, edgecolor='lightgray', facecolor='white')
                ax.add_patch(rect)

        for obs in obstacles:
            rect = patches.Rectangle((obs[0]-0.5, obs[1]-0.5), 1, 1,
                                     linewidth=0.8, edgecolor='black', facecolor='gray')
            ax.add_patch(rect)

        ax.add_patch(plt.Circle(start, 0.3, color='green', zorder=5))
        ax.add_patch(plt.Circle(goal, 0.3, color='red', zorder=5))

        path = paths[algo_names[idx]]
        if path:
            px = [p[0] for p in path]
            py = [p[1] for p in path]
            ax.plot(px, py, color=colors[idx], linewidth=2.5, zorder=3)
            ax.plot(px, py, 'o', color=colors[idx], markersize=3, zorder=4)

    fig.suptitle('Algorithm Comparison: Dijkstra vs A*', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Comparison image saved: {save_path}")


def main():
    print("=" * 70)
    print("Demo 2: Multi-Map Testing + Dijkstra vs A* Comparison")
    print("=" * 70)

    maps = [create_simple_map(), create_medium_map(), create_complex_map(), create_maze_map()]
    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n{'Map':<25} {'Algo':<10} {'Time(ms)':<10} {'Nodes':<10} {'PathLen':<10} {'Dist':<10} {'Status'}")
    print("-" * 90)

    all_results = []

    for map_data in maps:
        gs = map_data['grid_size']
        obs = map_data['obstacles']
        s = map_data['start']
        g = map_data['goal']

        dijkstra = Dijkstra(gs, obs)
        t0 = time.time()
        dp = dijkstra.find_path(s, g)
        dt_d = (time.time() - t0) * 1000

        astar = AStar(gs, obs)
        t0 = time.time()
        ap = astar.find_path(s, g)
        dt_a = (time.time() - t0) * 1000

        status_d = "OK" if dp else "FAIL"
        status_a = "OK" if ap else "FAIL"

        print(f"{map_data['name']:<25} {'Dijkstra':<10} {dt_d:<10.2f} {dijkstra.nodes_explored:<10} "
              f"{len(dp) if dp else 0:<10} {path_distance(dp) if dp else 0:<10.2f} {status_d}")
        print(f"{'':<25} {'A*':<10} {dt_a:<10.2f} {astar.nodes_explored:<10} "
              f"{len(ap) if ap else 0:<10} {path_distance(ap) if ap else 0:<10.2f} {status_a}")
        print("-" * 90)

        all_results.append({
            'map': map_data['name'],
            'dijkstra_time': dt_d,
            'astar_time': dt_a,
            'dijkstra_nodes': dijkstra.nodes_explored,
            'astar_nodes': astar.nodes_explored,
            'dijkstra_path': dp,
            'astar_path': ap
        })

        if dp and ap:
            safe_name = map_data['name'].split()[0].lower()
            viz_path = os.path.join(save_dir, f"demo2_{safe_name}_comparison.png")
            visualize_comparison(gs, obs, {'Dijkstra': dp, 'A*': ap}, s, g, viz_path)

    print("\n" + "=" * 70)
    print("Performance Summary")
    print("=" * 70)
    print(f"\n{'Map':<25} {'Speedup(A*/Dij)':<18} {'Node Reduction':<18}")
    print("-" * 65)
    for r in all_results:
        speedup = r['dijkstra_time'] / r['astar_time'] if r['astar_time'] > 0 else float('inf')
        node_red = (1 - r['astar_nodes'] / r['dijkstra_nodes']) * 100 if r['dijkstra_nodes'] > 0 else 0
        print(f"{r['map']:<25} {speedup:<18.2f}x {node_red:<18.1f}%")

    print("\n[Success] Demo 2 completed! Results saved to:", save_dir)


if __name__ == "__main__":
    main()
