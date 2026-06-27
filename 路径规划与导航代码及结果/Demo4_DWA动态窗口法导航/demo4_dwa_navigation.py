import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
import time
import os

os.environ['MPLBACKEND'] = 'Agg'


class Config:
    def __init__(self):
        self.max_speed = 1.0
        self.min_speed = -0.5
        self.max_yawrate = 60.0 * np.pi / 180.0
        self.max_accel = 0.3
        self.max_dyawrate = 60.0 * np.pi / 180.0
        self.v_reso = 0.02
        self.yawrate_reso = 0.5 * np.pi / 180.0
        self.dt = 0.1
        self.predict_time = 4.0
        self.to_goal_cost_gain = 1.0
        self.speed_cost_gain = 1.0
        self.obs_cost_gain = 5.0
        self.robot_radius = 0.5


def motion(x, u, dt):
    x[0] += u[0] * dt * np.cos(x[2])
    x[1] += u[0] * dt * np.sin(x[2])
    x[2] += u[1] * dt
    x[3] = u[0]
    x[4] = u[1]
    return x


def calc_dynamic_window(x, config):
    Vs = [config.min_speed, config.max_speed,
          -config.max_yawrate, config.max_yawrate]
    Vd = [x[3] - config.max_accel * config.dt,
          x[3] + config.max_accel * config.dt,
          x[4] - config.max_dyawrate * config.dt,
          x[4] + config.max_dyawrate * config.dt]
    vr = [max(Vs[0], Vd[0]), min(Vs[1], Vd[1]),
          max(Vs[2], Vd[2]), min(Vs[3], Vd[3])]
    return vr


def predict_trajectory(x_init, v, y, config):
    x = np.array(x_init)
    traj = np.array(x)
    time = 0
    while time <= config.predict_time:
        x = motion(x, [v, y], config.dt)
        traj = np.vstack((traj, x))
        time += config.dt
    return traj


def calc_to_goal_cost(traj, goal):
    dx = goal[0] - traj[-1, 0]
    dy = goal[1] - traj[-1, 1]
    return np.hypot(dx, dy)


def calc_obs_cost(traj, ob, config):
    min_dist = float("inf")
    for i in range(len(traj[:, 1])):
        for j in range(len(ob[:, 0])):
            dist = np.hypot(traj[i, 0] - ob[j, 0], traj[i, 1] - ob[j, 1])
            if dist <= config.robot_radius:
                return float("inf")
            if min_dist >= dist:
                min_dist = dist
    return 1.0 / min_dist


def calc_final_input(x, u, dw, goal, ob, config):
    x_init = x[:]
    min_cost = float("inf")
    best_u = [0.0, 0.0]
    best_trajectory = np.array([x])

    for v in np.arange(dw[0], dw[1], config.v_reso):
        for y in np.arange(dw[2], dw[3], config.yawrate_reso):
            traj = predict_trajectory(x_init, v, y, config)
            to_goal_cost = config.to_goal_cost_gain * calc_to_goal_cost(traj, goal)
            speed_cost = config.speed_cost_gain * (config.max_speed - traj[-1, 3])
            ob_cost = config.obs_cost_gain * calc_obs_cost(traj, ob, config)
            final_cost = to_goal_cost + speed_cost + ob_cost
            if min_cost >= final_cost:
                min_cost = final_cost
                best_u = [v, y]
                best_trajectory = traj

    return best_u, best_trajectory


def dwa_control(x, u, goal, ob, config):
    dw = calc_dynamic_window(x, config)
    u, trajectory = calc_final_input(x, u, dw, goal, ob, config)
    return u, trajectory


def plot_robot(x, y, yaw, config, ax, color='blue'):
    circle = plt.Circle((x, y), config.robot_radius, color=color, alpha=0.8, zorder=5)
    ax.add_patch(circle)
    arrow_len = 1.0
    ax.arrow(x, y, arrow_len * np.cos(yaw), arrow_len * np.sin(yaw),
             head_width=0.2, head_length=0.2, fc='k', ec='k', zorder=6)


def create_static_obstacles():
    obstacles = np.array([
        [3.0, 3.0],
        [4.0, 5.0],
        [5.0, 7.0],
        [7.0, 8.0],
        [8.0, 4.0],
        [9.0, 10.0],
        [10.0, 6.0],
        [11.0, 12.0],
        [12.0, 3.0],
        [13.0, 9.0],
        [6.0, 12.0],
        [14.0, 6.0],
        [2.0, 8.0],
        [12.0, 14.0],
    ])
    return obstacles


def create_dynamic_obstacles():
    dyn_obs = []
    dyn_obs.append({'pos': np.array([5.0, 10.0]), 'vel': np.array([0.08, 0.05]), 'radius': 0.6})
    dyn_obs.append({'pos': np.array([10.0, 3.0]), 'vel': np.array([-0.06, 0.07]), 'radius': 0.5})
    dyn_obs.append({'pos': np.array([8.0, 13.0]), 'vel': np.array([0.05, -0.08]), 'radius': 0.55})
    return dyn_obs


def update_dynamic_obstacles(dyn_obs, max_xy=15.0, min_xy=0.0):
    for obs in dyn_obs:
        obs['pos'] += obs['vel']
        for i in range(2):
            if obs['pos'][i] < min_xy + obs['radius'] or obs['pos'][i] > max_xy - obs['radius']:
                obs['vel'][i] *= -1
                obs['pos'][i] = np.clip(obs['pos'][i], min_xy + obs['radius'], max_xy - obs['radius'])
    return dyn_obs


def main():
    print("=" * 70)
    print("Demo 4: Dynamic Window Approach (DWA) Local Navigation")
    print("=" * 70)

    config = Config()

    x = np.array([0.5, 0.5, np.pi / 4.0, 0.0, 0.0])
    goal = np.array([14.5, 14.5])
    static_obs = create_static_obstacles()
    dyn_obs = create_dynamic_obstacles()

    print(f"\nInitial state: pos=({x[0]:.1f}, {x[1]:.1f}), yaw={x[2]:.2f}rad")
    print(f"Goal: ({goal[0]}, {goal[1]})")
    print(f"Static obstacles: {len(static_obs)}")
    print(f"Dynamic obstacles: {len(dyn_obs)}")
    print(f"Robot max speed: {config.max_speed}, Predict time: {config.predict_time}s")

    u = np.array([0.0, 0.0])
    trajectory = np.array(x)
    predicted_trajs = []
    robot_states = [x.copy()]
    dyn_obs_history = [[obs['pos'].copy() for obs in dyn_obs]]
    all_obstacles_history = []

    max_iter = 600
    goal_reached = False
    iter_count = 0

    print("\nRunning DWA navigation simulation...")
    t0 = time.time()

    for i in range(max_iter):
        iter_count = i + 1
        current_dyn = update_dynamic_obstacles(dyn_obs)
        dyn_obs_history.append([obs['pos'].copy() for obs in current_dyn])

        all_obs = static_obs.copy()
        for obs in current_dyn:
            all_obs = np.vstack([all_obs, obs['pos']])
        all_obstacles_history.append(all_obs.copy())

        u, pred_traj = dwa_control(x, u, goal, all_obs, config)
        predicted_trajs.append(pred_traj.copy())

        x = motion(x, u, config.dt)
        trajectory = np.vstack((trajectory, x))
        robot_states.append(x.copy())

        dist_to_goal = np.hypot(x[0] - goal[0], x[1] - goal[1])
        if dist_to_goal <= config.robot_radius + 0.2:
            goal_reached = True
            print(f"\n[OK] Goal reached at iteration {i+1}!")
            break

        if (i + 1) % 100 == 0:
            dist = np.hypot(x[0] - goal[0], x[1] - goal[1])
            print(f"  Iter {i+1:4d}: pos=({x[0]:5.2f}, {x[1]:5.2f}), dist_to_goal={dist:.2f}")

    sim_time = (time.time() - t0) * 1000

    total_dist = 0
    for k in range(1, len(trajectory)):
        total_dist += np.hypot(trajectory[k,0]-trajectory[k-1,0], trajectory[k,1]-trajectory[k-1,1])

    print("\n" + "=" * 70)
    print("Navigation Summary")
    print("=" * 70)
    print(f"  Status: {'GOAL REACHED' if goal_reached else 'NOT REACHED (max iter)'}")
    print(f"  Iterations: {iter_count}")
    print(f"  Simulation time: {sim_time:.2f}ms")
    print(f"  Average iter time: {sim_time/iter_count:.3f}ms")
    print(f"  Total traveled distance: {total_dist:.2f}")
    print(f"  Final position: ({x[0]:.2f}, {x[1]:.2f})")
    print(f"  Distance to goal: {np.hypot(x[0]-goal[0], x[1]-goal[1]):.2f}")

    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(save_dir, exist_ok=True)

    print("\nGenerating result plots...")

    fig, axes = plt.subplots(1, 3, figsize=(24, 7))

    ax = axes[0]
    ax.set_xlim(-0.5, 15.5)
    ax.set_ylim(-0.5, 15.5)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title('Full Trajectory Overview', fontsize=12, fontweight='bold')
    for ob in static_obs:
        ax.add_patch(plt.Circle((ob[0], ob[1]), 0.4, facecolor='gray', edgecolor='black', alpha=0.7))
    ax.plot(trajectory[:, 0], trajectory[:, 1], 'b-', linewidth=1.5, label='Robot Path')
    ax.plot(trajectory[0, 0], trajectory[0, 1], 'go', markersize=10, label='Start')
    ax.plot(goal[0], goal[1], 'r*', markersize=15, label='Goal')
    ax.legend(loc='upper right', fontsize=9)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')

    ax = axes[1]
    ax.set_xlim(-0.5, 15.5)
    ax.set_ylim(-0.5, 15.5)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title('Dynamic Obstacle Trajectories', fontsize=12, fontweight='bold')
    for ob in static_obs:
        ax.add_patch(plt.Circle((ob[0], ob[1]), 0.4, facecolor='gray', edgecolor='black', alpha=0.5))
    colors_dyn = ['purple', 'orange', 'teal']
    for didx in range(len(dyn_obs_history[0])):
        positions = np.array([snapshot[didx] for snapshot in dyn_obs_history[:iter_count+1]])
        ax.plot(positions[:, 0], positions[:, 1], '--', color=colors_dyn[didx % len(colors_dyn)],
                linewidth=1.2, label=f'DynObs {didx+1}')
    ax.plot(trajectory[:, 0], trajectory[:, 1], 'b-', linewidth=1.5, label='Robot', alpha=0.8)
    ax.plot(goal[0], goal[1], 'r*', markersize=12, label='Goal')
    ax.legend(loc='upper right', fontsize=8)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')

    ax = axes[2]
    ax.set_title('Velocity Profiles', fontsize=12, fontweight='bold')
    t_axis = np.arange(len(trajectory)) * config.dt
    ax.plot(t_axis, trajectory[:, 3], 'b-', linewidth=1.5, label='Linear Vel. (v)')
    ax.plot(t_axis, trajectory[:, 4] * 180/np.pi, 'r-', linewidth=1.5, label='Angular Vel. (w, deg/s)')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Velocity')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=9)

    plt.tight_layout()
    plot_path = os.path.join(save_dir, "demo4_dwa_results.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved overview plots: {plot_path}")

    try:
        print("\nGenerating navigation animation frames (simplified)...")
        fig2, ax2 = plt.subplots(1, 1, figsize=(10, 10))
        frame_step = max(1, iter_count // 30)
        frames_to_plot = list(range(0, iter_count, frame_step))
        if frames_to_plot[-1] != iter_count - 1:
            frames_to_plot.append(iter_count - 1)

        cols = 6
        rows = (len(frames_to_plot) + cols - 1) // cols
        fig3, axes3 = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
        axes3 = axes3.flatten() if rows > 1 else [axes3]

        for fidx, frame_idx in enumerate(frames_to_plot):
            ax3 = axes3[fidx]
            ax3.set_xlim(-0.5, 15.5)
            ax3.set_ylim(-0.5, 15.5)
            ax3.set_aspect('equal')
            ax3.grid(True, alpha=0.2)
            ax3.set_title(f't={frame_idx * config.dt:.1f}s', fontsize=8)

            for ob in static_obs:
                ax3.add_patch(plt.Circle((ob[0], ob[1]), 0.4, facecolor='gray', alpha=0.5))
            if frame_idx < len(all_obstacles_history):
                pass
            if frame_idx < len(dyn_obs_history):
                for didx, dpos in enumerate(dyn_obs_history[frame_idx]):
                    r = dyn_obs[didx]['radius']
                    ax3.add_patch(plt.Circle((dpos[0], dpos[1]), r, facecolor=colors_dyn[didx%len(colors_dyn)],
                                             edgecolor='black', alpha=0.6))
            state = robot_states[frame_idx]
            plot_robot(state[0], state[1], state[2], config, ax3)
            if frame_idx > 0:
                ax3.plot(trajectory[:frame_idx+1, 0], trajectory[:frame_idx+1, 1], 'b-', linewidth=1, alpha=0.7)
            ax3.plot(goal[0], goal[1], 'r*', markersize=10)

        for fidx in range(len(frames_to_plot), len(axes3)):
            axes3[fidx].set_visible(False)

        fig3.suptitle('DWA Navigation Snapshots', fontsize=14, fontweight='bold')
        plt.tight_layout()
        anim_path = os.path.join(save_dir, "demo4_dwa_snapshots.png")
        plt.savefig(anim_path, dpi=120, bbox_inches='tight')
        plt.close()
        plt.close(fig2)
        print(f"  Saved navigation snapshots: {anim_path}")
    except Exception as e:
        print(f"  Warning: snapshot generation skipped: {e}")

    print("\n[Success] Demo 4 completed! Results saved to:", save_dir)


if __name__ == "__main__":
    main()
