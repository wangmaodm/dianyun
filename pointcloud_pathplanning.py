"""
3D点云生成与路径规划
- 生成含障碍物的3D点云环境
- 使用A*算法进行3D路径规划
- 可视化点云与规划路径
"""

import numpy as np
import heapq
import matplotlib.pyplot as plt


# ===================== 1. 生成3D点云环境 =====================

def generate_point_cloud(grid_size=20, obstacle_count=6, seed=42):
    """
    生成3D点云:
    - 地面点云
    - 随机长方体障碍物点云
    返回: points (N,3), obstacle_mask (N,) 标记障碍物点
    """
    np.random.seed(seed)
    points = []
    is_obstacle = []

    # 生成地面点云 (z=0平面)
    for x in np.linspace(0, grid_size, grid_size * 2):
        for y in np.linspace(0, grid_size, grid_size * 2):
            points.append([x, y, 0.0])
            is_obstacle.append(False)

    # 生成随机障碍物 (长方体)
    obstacles = []
    for _ in range(obstacle_count):
        cx = np.random.randint(3, grid_size - 3)
        cy = np.random.randint(3, grid_size - 3)
        dx = np.random.randint(1, 4)
        dy = np.random.randint(1, 4)
        dz = np.random.randint(2, 6)
        obstacles.append((cx, cy, dx, dy, dz))

        for x in np.linspace(cx - dx / 2, cx + dx / 2, dx * 3):
            for y in np.linspace(cy - dy / 2, cy + dy / 2, dy * 3):
                for z in np.linspace(0.5, dz, dz * 2):
                    if 0 <= x <= grid_size and 0 <= y <= grid_size:
                        points.append([x, y, z])
                        is_obstacle.append(True)

    return np.array(points), np.array(is_obstacle), obstacles


# ===================== 2. 构建3D占据网格 =====================

def build_occupancy_grid(obstacles, grid_size=20, resolution=1.0):
    """
    将障碍物映射到3D网格中, 返回占据矩阵
    """
    dim = int(grid_size / resolution) + 1
    grid = np.zeros((dim, dim, dim), dtype=bool)

    for (cx, cy, dx, dy, dz) in obstacles:
        x_min = max(0, int((cx - dx / 2) / resolution))
        x_max = min(dim - 1, int((cx + dx / 2) / resolution))
        y_min = max(0, int((cy - dy / 2) / resolution))
        y_max = min(dim - 1, int((cy + dy / 2) / resolution))
        z_min = max(0, int(0.5 / resolution))
        z_max = min(dim - 1, int(dz / resolution))
        grid[x_min:x_max + 1, y_min:y_max + 1, z_min:z_max + 1] = True

    return grid


# ===================== 3. A* 3D路径规划 =====================

def astar_3d(grid, start, goal):
    """
    在3D占据网格上运行A*算法
    start, goal: (x, y, z) 网格坐标
    """
    dim = grid.shape[0]
    # 6连通邻域
    neighbors = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]

    def heuristic(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])

    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0}

    while open_set:
        _, current = heapq.heappop(open_set)

        if current == goal:
            # 回溯路径
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path

        for dx, dy, dz in neighbors:
            nx, ny, nz = current[0] + dx, current[1] + dy, current[2] + dz
            neighbor = (nx, ny, nz)

            if not (0 <= nx < dim and 0 <= ny < dim and 0 <= nz < dim):
                continue
            if grid[nx, ny, nz]:
                continue

            tentative_g = g_score[current] + 1
            if tentative_g < g_score.get(neighbor, float('inf')):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_set, (f, neighbor))

    return None  # 无路径


# ===================== 4. 可视化 =====================

def visualize(points, is_obstacle, path, grid_size=20, resolution=1.0):
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制地面点云
    ground = points[~is_obstacle]
    ax.scatter(ground[:, 0], ground[:, 1], ground[:, 2],
               c='lightgray', s=1, alpha=0.3, label='地面')

    # 绘制障碍物点云
    obs = points[is_obstacle]
    ax.scatter(obs[:, 0], obs[:, 1], obs[:, 2],
               c='red', s=2, alpha=0.5, label='障碍物')

    # 绘制路径
    if path is not None:
        path_arr = np.array(path) * resolution
        ax.plot(path_arr[:, 0], path_arr[:, 1], path_arr[:, 2],
                'g-', linewidth=3, label='规划路径')
        ax.scatter(*path_arr[0], c='blue', s=100, marker='o', label='起点')
        ax.scatter(*path_arr[-1], c='green', s=100, marker='*', label='终点')
    else:
        print("未找到路径!")

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('3D点云路径规划 (A*)')
    ax.legend()
    plt.tight_layout()
    plt.savefig('path_planning_result.png', dpi=150)
    plt.show()


# ===================== 5. 主流程 =====================

def main():
    grid_size = 20
    resolution = 1.0

    print("=== 生成3D点云环境 ===")
    points, is_obstacle, obstacles = generate_point_cloud(grid_size=grid_size, obstacle_count=6)
    print(f"总点数: {len(points)}, 障碍物点数: {is_obstacle.sum()}, 地面点数: {(~is_obstacle).sum()}")

    print("\n=== 构建3D占据网格 ===")
    grid = build_occupancy_grid(obstacles, grid_size, resolution)
    dim = grid.shape[0]
    print(f"网格尺寸: {dim}x{dim}x{dim}, 障碍格数: {grid.sum()}")

    # 设置起点和终点 (网格坐标)
    start = (1, 1, 1)
    goal = (18, 18, 1)

    # 确保起点终点不在障碍物内
    grid[start[0], start[1], start[2]] = False
    grid[goal[0], goal[1], goal[2]] = False

    print(f"\n=== A*路径规划 ===")
    print(f"起点: {start}, 终点: {goal}")
    path = astar_3d(grid, start, goal)

    if path:
        print(f"路径长度: {len(path)} 步")
        print(f"路径前5步: {path[:5]} ...")
        print(f"路径后5步: ... {path[-5:]}")
    else:
        print("未找到可行路径!")

    print("\n=== 可视化 ===")
    visualize(points, is_obstacle, path, grid_size, resolution)
    print("结果已保存至 path_planning_result.png")


if __name__ == '__main__':
    main()
