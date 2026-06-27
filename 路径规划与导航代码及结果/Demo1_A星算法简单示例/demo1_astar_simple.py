import numpy as np
import heapq
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import time
import os

os.environ['MPLBACKEND'] = 'Agg'


class AStar:
    def __init__(self, grid_size, obstacles):
        self.width, self.height = grid_size
        self.obstacles = set(obstacles)
        self.open_list = []
        self.closed_list = set()
        self.g_scores = {}
        self.f_scores = {}
        self.came_from = {}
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
        valid_neighbors = []
        for neighbor in neighbors:
            if self.is_valid(neighbor):
                dx = neighbor[0] - x
                dy = neighbor[1] - y
                if abs(dx) == 1 and abs(dy) == 1:
                    if (x + dx, y) not in self.obstacles and (x, y + dy) not in self.obstacles:
                        valid_neighbors.append(neighbor)
                else:
                    valid_neighbors.append(neighbor)
        return valid_neighbors

    def get_movement_cost(self, from_pos, to_pos):
        dx = abs(to_pos[0] - from_pos[0])
        dy = abs(to_pos[1] - from_pos[1])
        if dx == 1 and dy == 1:
            return 1.414
        else:
            return 1.0

    def reconstruct_path(self, current):
        path = [current]
        while current in self.came_from:
            current = self.came_from[current]
            path.append(current)
        return path[::-1]

    def find_path(self, start, goal):
        if not self.is_valid(start):
            print(f"Error: Start {start} is invalid")
            return None
        if not self.is_valid(goal):
            print(f"Error: Goal {goal} is invalid")
            return None

        self.open_list = []
        self.closed_list = set()
        self.g_scores = {start: 0}
        self.f_scores = {start: self.heuristic(start, goal)}
        self.came_from = {}
        self.nodes_explored = 0

        heapq.heappush(self.open_list, (self.f_scores[start], start))

        while self.open_list:
            current_f, current = heapq.heappop(self.open_list)
            self.nodes_explored += 1

            if current == goal:
                return self.reconstruct_path(current)

            self.closed_list.add(current)

            for neighbor in self.get_neighbors(current):
                if neighbor in self.closed_list:
                    continue

                tentative_g = self.g_scores[current] + self.get_movement_cost(current, neighbor)

                if neighbor not in self.g_scores or tentative_g < self.g_scores[neighbor]:
                    self.came_from[neighbor] = current
                    self.g_scores[neighbor] = tentative_g
                    self.f_scores[neighbor] = tentative_g + self.heuristic(neighbor, goal)
                    heapq.heappush(self.open_list, (self.f_scores[neighbor], neighbor))

        print("No valid path found")
        return None


def visualize_path(grid_size, obstacles, path, start, goal, save_path=None):
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))

    ax.set_xlim(-0.5, grid_size[0] - 0.5)
    ax.set_ylim(-0.5, grid_size[1] - 0.5)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)
    ax.set_title('A* Path Planning Result (Simple Map)', fontsize=14, fontweight='bold')

    for i in range(grid_size[0]):
        for j in range(grid_size[1]):
            rect = patches.Rectangle((i - 0.5, j - 0.5), 1, 1,
                                     linewidth=0.5, edgecolor='lightgray',
                                     facecolor='white')
            ax.add_patch(rect)

    for obs in obstacles:
        rect = patches.Rectangle((obs[0] - 0.5, obs[1] - 0.5), 1, 1,
                                 linewidth=1, edgecolor='black',
                                 facecolor='gray')
        ax.add_patch(rect)

    start_circle = plt.Circle(start, 0.3, color='green', zorder=5)
    goal_circle = plt.Circle(goal, 0.3, color='red', zorder=5)
    ax.add_patch(start_circle)
    ax.add_patch(goal_circle)

    ax.text(start[0], start[1] + 0.7, 'Start', ha='center', fontsize=10, fontweight='bold')
    ax.text(goal[0], goal[1] + 0.7, 'Goal', ha='center', fontsize=10, fontweight='bold')

    if path:
        path_x = [pos[0] for pos in path]
        path_y = [pos[1] for pos in path]
        ax.plot(path_x, path_y, 'b-', linewidth=2, zorder=3, label='Path')
        ax.plot(path_x, path_y, 'bo', markersize=4, zorder=4)

        path_length = len(path)
        total_distance = 0
        for i in range(len(path) - 1):
            dx = abs(path[i+1][0] - path[i][0])
            dy = abs(path[i+1][1] - path[i][1])
            if dx == 1 and dy == 1:
                total_distance += 1.414
            else:
                total_distance += 1.0

        info_text = f'Path Nodes: {path_length}\nPath Distance: {total_distance:.2f}'
        ax.text(0.02, 0.98, info_text,
                transform=ax.transAxes, fontsize=10,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    legend_elements = [
        patches.Patch(facecolor='gray', edgecolor='black', label='Obstacle'),
        patches.Patch(facecolor='green', label='Start'),
        patches.Patch(facecolor='red', label='Goal'),
        plt.Line2D([0], [0], color='blue', linewidth=2, label='Path')
    ]
    ax.legend(handles=legend_elements, loc='upper right')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Image saved to: {save_path}")

    plt.close()


def main():
    print("=" * 60)
    print("Demo 1: A* Path Planning - Simple Map")
    print("=" * 60)

    grid_size = (15, 15)
    obstacles = [
        (3, 3), (3, 4), (3, 5),
        (7, 7), (7, 8), (7, 9),
        (11, 5), (11, 6), (11, 7)
    ]
    start = (0, 0)
    goal = (14, 14)

    print(f"\nMap size: {grid_size}")
    print(f"Start: {start}")
    print(f"Goal: {goal}")
    print(f"Number of obstacles: {len(obstacles)}")

    astar = AStar(grid_size, obstacles)

    start_time = time.time()
    path = astar.find_path(start, goal)
    end_time = time.time()

    if path:
        print(f"\n[OK] Path found!")
        print(f"  Path length (nodes): {len(path)}")
        print(f"  Nodes explored: {astar.nodes_explored}")
        print(f"  Computation time: {(end_time - start_time)*1000:.2f} ms")

        total_distance = 0
        for i in range(len(path) - 1):
            dx = abs(path[i+1][0] - path[i][0])
            dy = abs(path[i+1][1] - path[i][1])
            if dx == 1 and dy == 1:
                total_distance += 1.414
            else:
                total_distance += 1.0
        print(f"  Actual path distance: {total_distance:.2f}")

        print(f"\nPath coordinates (first 10):")
        for i, pos in enumerate(path[:10]):
            print(f"  {i+1}. {pos}")
        if len(path) > 10:
            print(f"  ... ({len(path) - 10} more nodes)")

        save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
        os.makedirs(save_dir, exist_ok=True)
        save_file = os.path.join(save_dir, "demo1_astar_simple.png")
        visualize_path(grid_size, obstacles, path, start, goal, save_path=save_file)

        print(f"\n[Success] Demo 1 completed! Check result image: {save_file}")
    else:
        print("\n[FAIL] No path found")


if __name__ == "__main__":
    main()
