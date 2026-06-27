import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import time
import os

os.environ['MPLBACKEND'] = 'Agg'


class Node:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.parent = None
        self.cost = 0.0


class RRT:
    def __init__(self, start, goal, obstacle_list, rand_area,
                 expand_dis=3.0, path_resolution=0.5, goal_sample_rate=5, max_iter=5000):
        self.start = Node(start[0], start[1])
        self.goal = Node(goal[0], goal[1])
        self.min_rand_x, self.max_rand_x = rand_area[0], rand_area[1]
        self.min_rand_y, self.max_rand_y = rand_area[2], rand_area[3]
        self.expand_dis = expand_dis
        self.path_resolution = path_resolution
        self.goal_sample_rate = goal_sample_rate
        self.max_iter = max_iter
        self.obstacle_list = obstacle_list
        self.node_list = []
        self.iterations_used = 0

    def get_random_node(self):
        if np.random.randint(0, 100) > self.goal_sample_rate:
            rnd = Node(
                np.random.uniform(self.min_rand_x, self.max_rand_x),
                np.random.uniform(self.min_rand_y, self.max_rand_y)
            )
        else:
            rnd = Node(self.goal.x, self.goal.y)
        return rnd

    def get_nearest_node_index(self, rnd_node):
        dlist = [(node.x - rnd_node.x) ** 2 + (node.y - rnd_node.y) ** 2 for node in self.node_list]
        return dlist.index(min(dlist))

    @staticmethod
    def calc_distance_and_angle(from_node, to_node):
        dx = to_node.x - from_node.x
        dy = to_node.y - from_node.y
        d = np.hypot(dx, dy)
        theta = np.arctan2(dy, dx)
        return d, theta

    def steer(self, from_node, to_node, extend_length=float("inf")):
        new_node = Node(from_node.x, from_node.y)
        d, theta = self.calc_distance_and_angle(new_node, to_node)
        extend_length = min(extend_length, d)
        new_node.x += extend_length * np.cos(theta)
        new_node.y += extend_length * np.sin(theta)
        new_node.cost = from_node.cost + extend_length
        new_node.parent = from_node
        return new_node

    def check_collision(self, node):
        for (ox, oy, size) in self.obstacle_list:
            dx = ox - node.x
            dy = oy - node.y
            if dx * dx + dy * dy <= size * size:
                return False
        return True

    def check_segment_collision(self, from_node, to_node):
        if not self.check_collision(from_node) or not self.check_collision(to_node):
            return False
        d, theta = self.calc_distance_and_angle(from_node, to_node)
        steps = int(d / self.path_resolution)
        for i in range(steps + 1):
            x = from_node.x + i * self.path_resolution * np.cos(theta)
            y = from_node.y + i * self.path_resolution * np.sin(theta)
            tmp = Node(x, y)
            if not self.check_collision(tmp):
                return False
        return True

    def calc_dist_to_goal(self, x, y):
        dx = x - self.goal.x
        dy = y - self.goal.y
        return np.hypot(dx, dy)

    def generate_final_course(self, goal_ind):
        path = [(self.goal.x, self.goal.y)]
        node = self.node_list[goal_ind]
        while node.parent is not None:
            path.append((node.x, node.y))
            node = node.parent
        path.append((self.start.x, self.start.y))
        return path[::-1]

    def planning(self):
        self.node_list = [self.start]
        for i in range(self.max_iter):
            rnd_node = self.get_random_node()
            nearest_ind = self.get_nearest_node_index(rnd_node)
            nearest_node = self.node_list[nearest_ind]
            new_node = self.steer(nearest_node, rnd_node, self.expand_dis)

            if self.check_segment_collision(nearest_node, new_node):
                self.node_list.append(new_node)
                if self.calc_dist_to_goal(new_node.x, new_node.y) <= self.expand_dis:
                    final_node = self.steer(new_node, self.goal, self.expand_dis)
                    if self.check_segment_collision(new_node, final_node):
                        self.iterations_used = i + 1
                        return self.generate_final_course(len(self.node_list) - 1)

        self.iterations_used = self.max_iter
        return None


class RRTStar(RRT):
    def __init__(self, start, goal, obstacle_list, rand_area,
                 expand_dis=3.0, path_resolution=0.5, goal_sample_rate=5,
                 max_iter=5000, connect_circle_dist=10.0):
        super().__init__(start, goal, obstacle_list, rand_area,
                         expand_dis, path_resolution, goal_sample_rate, max_iter)
        self.connect_circle_dist = connect_circle_dist

    def find_near_nodes(self, new_node):
        nnode = len(self.node_list) + 1
        r = self.connect_circle_dist * np.sqrt((np.log(nnode) / nnode))
        dist_list = [(node.x - new_node.x) ** 2 + (node.y - new_node.y) ** 2 for node in self.node_list]
        near_inds = [dist_list.index(i) for i in dist_list if i <= r ** 2]
        return near_inds

    def calc_new_cost(self, from_node, to_node):
        d, _ = self.calc_distance_and_angle(from_node, to_node)
        return from_node.cost + d

    def propogate_cost_to_leaves(self, parent_node):
        for node in self.node_list:
            if node.parent == parent_node:
                node.cost = self.calc_new_cost(parent_node, node)
                self.propogate_cost_to_leaves(node)

    def planning(self):
        self.node_list = [self.start]
        for i in range(self.max_iter):
            rnd = self.get_random_node()
            nearest_ind = self.get_nearest_node_index(rnd)
            nearest_node = self.node_list[nearest_ind]
            new_node = self.steer(nearest_node, rnd, self.expand_dis)

            if self.check_segment_collision(nearest_node, new_node):
                near_inds = self.find_near_nodes(new_node)
                new_node = self.choose_parent(new_node, near_inds)
                if new_node:
                    self.node_list.append(new_node)
                    self.rewire(new_node, near_inds)

                last_index = self.search_best_goal_node()
                if last_index is not None:
                    self.iterations_used = i + 1
                    return self.generate_final_course(last_index)

        self.iterations_used = self.max_iter
        last_index = self.search_best_goal_node()
        if last_index is not None:
            return self.generate_final_course(last_index)
        return None

    def choose_parent(self, new_node, near_inds):
        if not near_inds:
            return new_node

        costs = []
        for i in near_inds:
            near_node = self.node_list[i]
            d, _ = self.calc_distance_and_angle(near_node, new_node)
            new_cost = near_node.cost + d
            if self.check_segment_collision(near_node, new_node):
                costs.append(new_cost)
            else:
                costs.append(float("inf"))

        min_cost = min(costs)
        if min_cost == float("inf"):
            return None

        min_ind = near_inds[costs.index(min_cost)]
        new_node.cost = min_cost
        new_node.parent = self.node_list[min_ind]
        return new_node

    def rewire(self, new_node, near_inds):
        for i in near_inds:
            near_node = self.node_list[i]
            edge_node = Node(new_node.x, new_node.y)
            d, _ = self.calc_distance_and_angle(new_node, near_node)
            edge_node.cost = new_node.cost + d
            edge_node.parent = new_node

            improved = edge_node.cost < near_node.cost
            if improved and self.check_segment_collision(new_node, near_node):
                near_node.parent = edge_node.parent
                near_node.cost = edge_node.cost
                self.propogate_cost_to_leaves(near_node)

    def search_best_goal_node(self):
        goal_inds = []
        for i, node in enumerate(self.node_list):
            if self.calc_dist_to_goal(node.x, node.y) <= self.expand_dis:
                goal_inds.append(i)

        if not goal_inds:
            return None

        safe_inds = []
        for i in goal_inds:
            temp_node = self.steer(self.node_list[i], self.goal, self.expand_dis)
            if self.check_segment_collision(self.node_list[i], temp_node):
                safe_inds.append(i)

        if not safe_inds:
            return None

        min_cost = min([self.node_list[i].cost for i in safe_inds])
        for i in safe_inds:
            if self.node_list[i].cost == min_cost:
                return i
        return None


def create_circular_obstacles():
    obstacles = [
        (5, 5, 1.5),
        (8, 10, 2.0),
        (12, 6, 1.8),
        (10, 14, 2.2),
        (15, 12, 1.5),
        (6, 15, 1.8),
        (18, 8, 2.0),
        (3, 12, 1.2),
        (14, 3, 1.5),
        (20, 18, 1.8),
    ]
    return obstacles


def visualize_rrt_result(rrt, path, start, goal, obstacles, title, save_path):
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))

    ax.set_xlim(-1, 26)
    ax.set_ylim(-1, 26)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')

    for (ox, oy, size) in obstacles:
        circle = plt.Circle((ox, oy), size, facecolor='gray', edgecolor='black', alpha=0.7)
        ax.add_patch(circle)

    for node in rrt.node_list:
        if node.parent:
            ax.plot([node.x, node.parent.x], [node.y, node.parent.y],
                    color='lightblue', linewidth=0.5, alpha=0.6)

    if path:
        px = [p[0] for p in path]
        py = [p[1] for p in path]
        ax.plot(px, py, 'r-', linewidth=2.5, label='Final Path')
        path_len = sum(np.hypot(px[i+1]-px[i], py[i+1]-py[i]) for i in range(len(px)-1))
        info = f'Path Length: {path_len:.2f}\nIterations: {rrt.iterations_used}\nNodes: {len(rrt.node_list)}'
        ax.text(0.02, 0.98, info, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    ax.plot(start[0], start[1], 'go', markersize=12, label='Start')
    ax.plot(goal[0], goal[1], 'ro', markersize=12, label='Goal')
    ax.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")
    return path_len if path else 0


def main():
    print("=" * 70)
    print("Demo 3: RRT & RRT* Sampling-Based Path Planning")
    print("=" * 70)

    np.random.seed(42)

    start = (1.0, 1.0)
    goal = (24.0, 24.0)
    obstacles = create_circular_obstacles()
    rand_area = [0, 25, 0, 25]

    print(f"\nStart: {start}")
    print(f"Goal: {goal}")
    print(f"Number of circular obstacles: {len(obstacles)}")
    print(f"Random sampling area: {rand_area}")

    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(save_dir, exist_ok=True)

    print("\n--- Running RRT (basic) ---")
    t0 = time.time()
    rrt = RRT(start=start, goal=goal, obstacle_list=obstacles,
              rand_area=rand_area, expand_dis=2.0, max_iter=3000)
    path_rrt = rrt.planning()
    t_rrt = (time.time() - t0) * 1000

    if path_rrt:
        len_rrt = sum(np.hypot(path_rrt[i+1][0]-path_rrt[i][0],
                               path_rrt[i+1][1]-path_rrt[i][1]) for i in range(len(path_rrt)-1))
        print(f"  [OK] Path found! Time: {t_rrt:.2f}ms, Iterations: {rrt.iterations_used}, "
              f"Tree nodes: {len(rrt.node_list)}, Path length: {len_rrt:.2f}")
    else:
        print(f"  [FAIL] No path found in {rrt.max_iter} iterations")
        len_rrt = 0

    save_rrt = os.path.join(save_dir, "demo3_rrt_basic.png")
    visualize_rrt_result(rrt, path_rrt, start, goal, obstacles,
                         "RRT - Basic Rapidly-exploring Random Tree", save_rrt)

    print("\n--- Running RRT* (optimal variant) ---")
    np.random.seed(42)
    t0 = time.time()
    rrt_star = RRTStar(start=start, goal=goal, obstacle_list=obstacles,
                       rand_area=rand_area, expand_dis=2.0, max_iter=3000)
    path_rrtstar = rrt_star.planning()
    t_rrtstar = (time.time() - t0) * 1000

    if path_rrtstar:
        len_rrtstar = sum(np.hypot(path_rrtstar[i+1][0]-path_rrtstar[i][0],
                                   path_rrtstar[i+1][1]-path_rrtstar[i][1])
                          for i in range(len(path_rrtstar)-1))
        print(f"  [OK] Path found! Time: {t_rrtstar:.2f}ms, Iterations: {rrt_star.iterations_used}, "
              f"Tree nodes: {len(rrt_star.node_list)}, Path length: {len_rrtstar:.2f}")
    else:
        print(f"  [FAIL] No path found in {rrt_star.max_iter} iterations")
        len_rrtstar = 0

    save_rrtstar = os.path.join(save_dir, "demo3_rrt_star.png")
    visualize_rrt_result(rrt_star, path_rrtstar, start, goal, obstacles,
                         "RRT* - Optimal Rapidly-exploring Random Tree", save_rrtstar)

    print("\n" + "=" * 70)
    print("Comparison Summary (RRT vs RRT*)")
    print("=" * 70)
    print(f"{'Metric':<25} {'RRT':<15} {'RRT*':<15}")
    print("-" * 55)
    print(f"{'Time (ms)':<25} {t_rrt:<15.2f} {t_rrtstar:<15.2f}")
    print(f"{'Iterations':<25} {rrt.iterations_used:<15} {rrt_star.iterations_used:<15}")
    print(f"{'Tree nodes':<25} {len(rrt.node_list):<15} {len(rrt_star.node_list):<15}")
    print(f"{'Path length':<25} {len_rrt:<15.2f} {len_rrtstar:<15.2f}")
    if len_rrt > 0 and len_rrtstar > 0:
        improvement = (len_rrt - len_rrtstar) / len_rrt * 100
        print(f"{'Path improvement':<25} {'-':<15} {improvement:<15.1f}%")

    print("\n[Success] Demo 3 completed! Results saved to:", save_dir)


if __name__ == "__main__":
    main()
