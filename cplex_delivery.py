import pandas as pd
import numpy as np
import math
import sys
import os
import subprocess
import xml.etree.ElementTree as ET
import re

# Configuration
CPLEX_EXE_PATH = r"D:\soft\cplex\cplex\bin\x64_win64\cplex.exe"

# Try to import docplex and cplex
CPLEX_AVAILABLE = False
HAS_CPLEX_MODULE = False

try:
    from docplex.mp.model import Model
    CPLEX_AVAILABLE = True
except ImportError:
    print("Warning: 'docplex' library is not installed.")
    Model = None
    CPLEX_AVAILABLE = False

if CPLEX_AVAILABLE:
    try:
        import cplex
        HAS_CPLEX_MODULE = True
    except ImportError:
        if os.path.exists(CPLEX_EXE_PATH):
            print(f"Info: 'cplex' module not found, but executable found at {CPLEX_EXE_PATH}. Using local executable.")
        else:
            print("Warning: 'cplex' module not found AND 'cplex.exe' not found at default location.")
            print(f"Please install cplex python package or ensure cplex.exe is at {CPLEX_EXE_PATH}")
            CPLEX_AVAILABLE = False


# Reuse helper functions
def get_distance(lat1, lon1, lat2, lon2):
    mean_lat = (lat1 + lat2) / 2.0
    dx = (lon1 - lon2) * 111.32 * math.cos(math.radians(mean_lat))
    dy = (lat1 - lat2) * 111.32
    return math.sqrt(dx**2 + dy**2)

def find_dense_area(df):
    lats = df['pick_lat'].values
    lons = df['pick_lng'].values
    min_lat, max_lat = lats.min(), lats.max()
    min_lon, max_lon = lons.min(), lons.max()
    step = 0.002
    lat_bins = np.arange(min_lat, max_lat + step, step)
    lon_bins = np.arange(min_lon, max_lon + step, step)
    heatmap, _, _ = np.histogram2d(lats, lons, bins=[lat_bins, lon_bins])
    
    window_lat_steps = int(0.027 / step)
    window_lon_steps = int(0.035 / step)
    
    max_orders = 0
    best_center = (0, 0)
    best_bounds = (0, 0, 0, 0)
    
    H, W = heatmap.shape
    for i in range(H - window_lat_steps):
        for j in range(W - window_lon_steps):
            current_sum = np.sum(heatmap[i : i+window_lat_steps, j : j+window_lon_steps])
            if current_sum > max_orders:
                max_orders = current_sum
                center_lat = lat_bins[i] + (lat_bins[i+window_lat_steps] - lat_bins[i])/2
                center_lon = lon_bins[j] + (lon_bins[j+window_lon_steps] - lon_bins[j])/2
                best_center = (center_lat, center_lon)
                best_bounds = (lat_bins[i], lat_bins[i+window_lat_steps], lon_bins[j], lon_bins[j+window_lon_steps])
    
    print(f"Found densest area: Center=({best_center[0]:.4f}, {best_center[1]:.4f}), Orders approx={max_orders}")
    return best_center, best_bounds

class SimpleNode:
    def __init__(self, lat, lon, type, order_id):
        self.lat = lat
        self.lon = lon
        self.type = type
        self.order_id = order_id

def solve_with_subprocess(lp_file, sol_file, time_limit):
    """
    Fallback method to solve using CPLEX executable directly via subprocess.
    """
    if not os.path.exists(CPLEX_EXE_PATH):
        print(f"Error: CPLEX executable not found at {CPLEX_EXE_PATH}")
        return None

    # CPLEX commands
    commands = [
        f"set timelimit {time_limit}",
        f"read {lp_file}",
        "optimize",
        "display solution variables -", # Print non-zero variables to stdout
        "quit"
    ]
    
    # Run CPLEX
    try:
        process = subprocess.Popen(
            [CPLEX_EXE_PATH],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        input_str = "\n".join(commands) + "\n"
        stdout, stderr = process.communicate(input=input_str)
        
        # Parse stdout for solution
        # CPLEX output format for 'display solution variables -':
        # Variable Name           Solution Value
        # x_0_1                         1.000000
        
        active_arcs = set()
        for line in stdout.splitlines():
            line = line.strip()
            if not line: continue
            
            # Match lines like: name value
            parts = line.split()
            if len(parts) >= 2:
                name = parts[0]
                try:
                    val = float(parts[-1])
                    if val > 0.5:
                        match = re.match(r"x_(\d+)_(\d+)", name)
                        if match:
                            i = int(match.group(1))
                            j = int(match.group(2))
                            active_arcs.add((i, j))
                        elif name.startswith("dropped"):
                            # print(f"DEBUG: Dropped node {name}")
                            pass
                except ValueError:
                    continue # Header or other text
                    
        return active_arcs
            
    except Exception as e:
        print(f"Subprocess error: {e}")
        return None

def parse_cplex_solution(sol_file):
    """
    (Deprecated) Parses CPLEX solution XML file.
    Kept for reference or if we switch back to file-based.
    """
    active_arcs = set()
    try:
        tree = ET.parse(sol_file)
        root = tree.getroot()
        
        # Look for variables
        # <variable name="x_0_1" index="0" value="1"/>
        # Namespace might be present or not.
        
        for var in root.iter('variable'):
            val = float(var.get('value', 0))
            if val > 0.5:
                name = var.get('name')
                print(f"DEBUG: Found active var {name} = {val}")
                # Parse name x_i_j
                # Regex match
                match = re.match(r"x_(\d+)_(\d+)", name)
                if match:
                    i = int(match.group(1))
                    j = int(match.group(2))
                    active_arcs.add((i, j))
                elif name.startswith("dropped"):
                    # dropped_k
                    match_d = re.match(r"dropped_(\d+)", name)
                    if match_d:
                        k = int(match_d.group(1))
                        print(f"DEBUG: Node {k} was dropped.")
                    
        return active_arcs
    except Exception as e:
        print(f"Error parsing solution file: {e}")
        return None

def solve_cplex_vrp(orders_df, center, time_limit=60):
    if Model is None or not CPLEX_AVAILABLE:
        # print("CPLEX/Docplex 不可用。") # Squelch this too for simulation
        return None

    # 重置索引以确保 ID 从 0 开始连续
    orders_df = orders_df.reset_index(drop=True)
    num_orders = len(orders_df)
    print(f"正在使用 CPLEX 求解 {num_orders} 个订单的 VRP...")
    
    # Nodes: 0 (Depot), 1..N (Pick), N+1..2N (Drop), 2N+1 (End)
    # Actually, we can model End as a dummy node or just Open TSP.
    # Let's use 2N+1 as dummy end node to make flow conservation easy.
    
    # Coordinates
    nodes = {}
    nodes[0] = {'lat': center[0], 'lon': center[1], 'type': 'depot', 'demand': 0}
    
    for idx, row in orders_df.iterrows():
        # idx is 0..N-1
        # Pick: idx+1
        nodes[idx+1] = {'lat': row['pick_lat'], 'lon': row['pick_lng'], 'type': 'pick', 'demand': 1, 'order_id': idx}
        # Drop: idx+1+num_orders
        nodes[idx+1+num_orders] = {'lat': row['deliver_lat'], 'lon': row['deliver_lng'], 'type': 'drop', 'demand': -1, 'order_id': idx}
        
    end_node = 2 * num_orders + 1
    nodes[end_node] = {'lat': center[0], 'lon': center[1], 'type': 'end', 'demand': 0} # Location doesn't matter if dist is 0
    
    all_nodes = list(nodes.keys())
    # Sets
    P = list(range(1, num_orders + 1))
    D = list(range(num_orders + 1, 2 * num_orders + 1))
    PD = P + D
    
    # Distance Matrix
    dist = {}
    for i in all_nodes:
        for j in all_nodes:
            if i == j:
                dist[(i,j)] = 0
            elif i == end_node:
                dist[(i,j)] = 0 # Outgoing from end? Should be none.
            elif j == end_node:
                # Distance to end node is 0 (cost-free termination)
                dist[(i,j)] = 0
            else:
                dist[(i,j)] = get_distance(nodes[i]['lat'], nodes[i]['lon'], nodes[j]['lat'], nodes[j]['lon'])

    # Create Model
    mdl = Model('Delivery_VRP')
    
    # Variables
    # x_ij: 1 if arc (i,j) is used
    # Valid arcs:
    # 0 -> P (Start to Pick)
    # P -> P, P -> D
    # D -> P, D -> D
    # D -> End (Drop to End)
    # End -> None
    
    arcs = [(i,j) for i in all_nodes for j in all_nodes if i!=j and j!=0 and i!=end_node]
    x = mdl.binary_var_dict(arcs, name='x')
    
    # Dropped variables (Soft constraints)
    # dropped_k = 1 if node k is NOT visited
    dropped = mdl.binary_var_dict(PD, name='dropped')

    # u_i: Accumulate load at node i
    u = mdl.continuous_var_dict(all_nodes, lb=0, ub=5, name='u')
    
    # t_i: Arrival time/order at node i
    t = mdl.continuous_var_dict(all_nodes, lb=0, ub=2*num_orders+2, name='t')
    
    # Objective: Minimize total distance + Penalty for dropped orders
    # Penalty should be large (e.g. 1000 per dropped node)
    PENALTY = 10000.0
    mdl.minimize(
        mdl.sum(dist[i,j] * x[i,j] for i,j in arcs) + 
        mdl.sum(PENALTY * dropped[k] for k in PD)
    )
    
    # Constraints
    
    # 1. Flow Conservation
    # Start node 0: Out = 1 (Always start)
    mdl.add_constraint(mdl.sum(x[0, j] for j in all_nodes if (0,j) in arcs) == 1, "Start")
    
    # End node: In = 1 (Always end)
    mdl.add_constraint(mdl.sum(x[i, end_node] for i in all_nodes if (i,end_node) in arcs) == 1, "End")
    
    # Intermediate nodes (P U D): In + Dropped = 1, Out + Dropped = 1
    for k in PD:
        mdl.add_constraint(mdl.sum(x[i, k] for i in all_nodes if (i,k) in arcs) + dropped[k] == 1, f"In_{k}")
        mdl.add_constraint(mdl.sum(x[k, j] for j in all_nodes if (k,j) in arcs) + dropped[k] == 1, f"Out_{k}")
        
    # 2. Capacity (MTZ with Big-M)
    Q = 5
    M_load = Q + 5
    for i, j in arcs:
        # If x_ij = 1, then u_j >= u_i + demand_j
        # u_j >= u_i + demand_j - M * (1 - x_ij)
        demand_j = nodes[j]['demand']
        mdl.add_constraint(u[j] >= u[i] + demand_j - M_load * (1 - x[i,j]))
        
    mdl.add_constraint(u[0] == 0)
    
    # 3. Precedence (Pickup before Drop)
    # If Pickup is dropped, Drop MUST be dropped.
    # dropped[d] >= dropped[p]
    for i in range(num_orders):
        p_node = i + 1
        d_node = i + 1 + num_orders
        mdl.add_constraint(dropped[d_node] >= dropped[p_node])
        
        # Time precedence: t_d >= t_p + 1 ONLY if both visited?
        # Actually, if visited, we enforce it.
        # If not visited, t vars are free?
        # Let's use Big-M.
        # t_d >= t_p + 1 - M * dropped[d_node] (Relax if drop is not visited)
        # Note: If P is visited and D is visited, then dropped=0, so t_d >= t_p + 1.
        M_time = 2 * num_orders + 10
        mdl.add_constraint(t[d_node] >= t[p_node] + 1 - M_time * dropped[d_node])
        
    # 4. Time/Subtour elimination (MTZ with Big-M)
    # t_j >= t_i + 1 - M * (1 - x_ij)
    for i, j in arcs:
        mdl.add_constraint(t[j] >= t[i] + 1 - M_time * (1 - x[i,j]))
        
    # 5. Logic Cuts
    # Cannot go from 0 to Drop directly
    for d in D:
        if (0, d) in arcs:
             mdl.add_constraint(x[0, d] == 0)
             
    # Solve
    mdl.parameters.timelimit = time_limit
    
    print("模型构建完成。正在导出至 'delivery_vrp.lp'...")
    mdl.export_as_lp("delivery_vrp.lp")
    
    print("开始求解...")
    solution_found = False
    active_arcs_solution = set()
    objective_val = 0.0

    # Try standard solve first if module available
    if HAS_CPLEX_MODULE:
        try:
            solution = mdl.solve(log_output=True)
            if solution:
                solution_found = True
                objective_val = solution.objective_value
                # Extract arcs
                for (i, j) in arcs:
                    if solution[x[i,j]] > 0.5:
                        active_arcs_solution.add((i, j))
        except Exception as e:
            print(f"docplex solve failed: {e}")
            solution_found = False
    
    # Fallback to subprocess if not found
    if not solution_found:
        print("尝试使用本地 CPLEX 可执行文件求解...")
        active_arcs_solution = solve_with_subprocess("delivery_vrp.lp", "delivery_vrp.sol", time_limit)
        if active_arcs_solution:
            solution_found = True
            # We don't easily get objective value from parser yet, but we can compute it or ignore for route extraction
            # Just extract route
            
    if solution_found:
        print("找到解!")
        # print(f"总距离: {objective_val:.4f}")
        
        # Extract route
        current = 0
        route = []
        # Prevent infinite loop
        steps = 0
        max_steps = len(all_nodes) + 5
        
        while current != end_node and steps < max_steps:
            found_next = False
            for j in all_nodes:
                if (current, j) in active_arcs_solution:
                    if j != end_node:
                        route.append(j)
                    current = j
                    found_next = True
                    break
            if not found_next:
                print(f"Error: Path broken at node {current}")
                break
            steps += 1
        
        print("路线:", route)
        
        # Convert to objects
        final_route_objects = []
        for node_idx in route:
            n_data = nodes[node_idx]
            final_route_objects.append(SimpleNode(n_data['lat'], n_data['lon'], n_data['type'], n_data['order_id']))
        
        # Cleanup temporary files
        if os.path.exists("delivery_vrp.lp"):
            try:
                os.remove("delivery_vrp.lp")
            except:
                pass
            
        return final_route_objects
    else:
        print("未找到解 (或达到时间限制)。")
        # Cleanup temporary files
        if os.path.exists("delivery_vrp.lp"):
            try:
                os.remove("delivery_vrp.lp")
            except:
                pass
        return None

if __name__ == "__main__":
    file_path = 'data/order/order_20200301.txt'
    df = pd.read_csv(file_path)
    
    center, bounds = find_dense_area(df)
    
    df_filtered = df[
        (df['pick_lat'] >= bounds[0]) & (df['pick_lat'] <= bounds[1]) &
        (df['pick_lng'] >= bounds[2]) & (df['pick_lng'] <= bounds[3])
    ].copy()
    
    print(f"Total orders in dense area: {len(df_filtered)}")
    
    # Limit for CPLEX
    limit = 10
    print(f"Limiting to {limit} orders for CPLEX feasibility...")
    df_small = df_filtered.head(limit).reset_index(drop=True)
    
    solve_cplex_vrp(df_small, center)
