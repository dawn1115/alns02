import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import copy
import random
import math

# 1. Load Data
def load_data(filepath):
    # Columns based on the file content observed
    # courier_id,wave_index,tracking_id,weather_grade,pick_lng,pick_lat,deliver_lng,deliver_lat,create_time,confirm_time,assigned_time,promise_deliver_time,estimate_pick_time,aoi_id,shop_id
    df = pd.read_csv(filepath)
    return df

# Distance calculation (Approximate Euclidean in km)
def get_distance(lat1, lon1, lat2, lon2):
    # Mean latitude for longitude scaling
    mean_lat = (lat1 + lat2) / 2.0
    # 1 deg lat ~ 111.32 km
    # 1 deg lon ~ 111.32 * cos(lat) km
    dx = (lon1 - lon2) * 111.32 * math.cos(math.radians(mean_lat))
    dy = (lat1 - lat2) * 111.32
    return math.sqrt(dx**2 + dy**2)

# 2. Find Dense Area (3km x 3km)
def find_dense_area(df):
    # We focus on pickup locations
    lats = df['pick_lat'].values
    lons = df['pick_lng'].values
    
    min_lat, max_lat = lats.min(), lats.max()
    min_lon, max_lon = lons.min(), lons.max()
    
    # Define grid size (e.g., 0.002 degrees ~ 200m)
    step = 0.002
    
    lat_bins = np.arange(min_lat, max_lat + step, step)
    lon_bins = np.arange(min_lon, max_lon + step, step)
    
    # 2D Histogram
    heatmap, xedges, yedges = np.histogram2d(lats, lons, bins=[lat_bins, lon_bins])
    
    # 3km in degrees (approx)
    # At ~39 deg lat:
    # 3km lat ~ 3 / 111.32 = 0.027
    # 3km lon ~ 3 / (111.32 * cos(39)) ~ 3 / 86.5 = 0.0347
    
    window_lat_steps = int(0.027 / step)
    window_lon_steps = int(0.035 / step)
    
    max_orders = 0
    best_center = (0, 0)
    best_bounds = (0, 0, 0, 0) # min_lat, max_lat, min_lon, max_lon
    
    # Convolve/Sliding window
    # We can use integral image or just simple loop since grid isn't huge
    H, W = heatmap.shape
    
    for i in range(H - window_lat_steps):
        for j in range(W - window_lon_steps):
            # Sum window
            current_sum = np.sum(heatmap[i : i+window_lat_steps, j : j+window_lon_steps])
            if current_sum > max_orders:
                max_orders = current_sum
                # Center of the window
                center_lat = lat_bins[i] + (lat_bins[i+window_lat_steps] - lat_bins[i])/2
                center_lon = lon_bins[j] + (lon_bins[j+window_lon_steps] - lon_bins[j])/2
                best_center = (center_lat, center_lon)
                best_bounds = (lat_bins[i], lat_bins[i+window_lat_steps], lon_bins[j], lon_bins[j+window_lon_steps])
                
    print(f"找到最密集区域: 中心=({best_center[0]:.4f}, {best_center[1]:.4f}), 约 {max_orders} 个订单")
    return best_center, best_bounds

# Filter orders in bounds
def filter_orders(df, bounds):
    min_lat, max_lat, min_lon, max_lon = bounds
    mask = (df['pick_lat'] >= min_lat) & (df['pick_lat'] <= max_lat) & \
           (df['pick_lon'] >= min_lon) & (df['pick_lon'] <= max_lon)
    return df[mask].copy()

# 3. ALNS Solver
class Node:
    def __init__(self, id, type, lat, lon, order_id, promise_dt=None):
        self.id = id
        self.type = type # 'depot', 'pick', 'drop'
        self.lat = lat
        self.lon = lon
        self.order_id = order_id
        self.promise_dt = promise_dt

class ALNS_Solver:
    def __init__(self, orders_df, center, current_time=None, speed_kmh=20.0, ux_params=(0.5, 1.0), obj_weight=10.0):
        self.orders_df = orders_df.reset_index(drop=True)
        self.center = center
        self.current_time = current_time
        self.speed_kmh = speed_kmh
        self.ux_alpha, self.ux_beta = ux_params
        self.obj_weight = obj_weight
        
        self.nodes = []
        self.orders = []
        self.capacity = 5
        
        # Create nodes
        # Node 0: Depot
        self.nodes.append(Node(0, 'depot', center[0], center[1], -1))
        
        # Order nodes
        # We will use IDs: 1..N for pickups, N+1..2N for drops
        # order_id in dataframe will be mapped to 0..N-1 internal index
        
        self.num_orders = len(self.orders_df)
        
        # Add all Pickups first
        for idx, row in self.orders_df.iterrows():
            p_dt = row.get('promise_dt', None)
            self.nodes.append(Node(idx + 1, 'pick', row['pick_lat'], row['pick_lng'], idx, p_dt))
            
        # Add all Drops next
        for idx, row in self.orders_df.iterrows():
            p_dt = row.get('promise_dt', None)
            self.nodes.append(Node(idx + 1 + self.num_orders, 'drop', row['deliver_lat'], row['deliver_lng'], idx, p_dt))
            
        self.num_nodes = len(self.nodes)
        # self.dist_matrix = np.zeros((self.num_nodes, self.num_nodes))
        self.dist_matrix = [[0.0] * self.num_nodes for _ in range(self.num_nodes)]
        self._compute_dist_matrix()
        
    def _compute_dist_matrix(self):
        for i in range(self.num_nodes):
            for j in range(self.num_nodes):
                if i != j:
                    self.dist_matrix[i][j] = get_distance(
                        self.nodes[i].lat, self.nodes[i].lon,
                        self.nodes[j].lat, self.nodes[j].lon
                    )
                    
    def evaluate_objective(self, route):
        dist_km = self.get_route_distance(route)
        cost = dist_km * 3.0 # COST_PER_KM = 3.0
        
        if self.current_time is None:
            return cost
            
        ux_vals = []
        elapsed_min = 0.0
        last_node_idx = 0
        
        for node_idx in route:
            d = self.dist_matrix[last_node_idx][node_idx]
            travel_time = (d / self.speed_kmh) * 60.0
            elapsed_min += travel_time
            
            node = self.nodes[node_idx]
            if node.type == 'drop':
                delivered_dt = self.current_time + pd.Timedelta(minutes=elapsed_min)
                promise_dt = node.promise_dt
                
                if promise_dt is not None and not pd.isna(promise_dt):
                    early = max(0.0, (promise_dt - delivered_dt).total_seconds() / 60.0)
                    late = max(0.0, (delivered_dt - promise_dt).total_seconds() / 60.0)
                    val = math.exp(-self.ux_alpha * math.log1p(early) - self.ux_beta * math.log1p(late))
                    ux_vals.append(val)
            
            last_node_idx = node_idx
            
        if ux_vals:
            ux_score = sum(ux_vals) / len(ux_vals)
            return cost + self.obj_weight * (1.0 - ux_score)
        else:
            return cost

    def get_route_distance(self, route):
        dist = 0.0
        if not route:
            return 0.0
        
        # From depot to first
        dist += self.dist_matrix[0][route[0]]
        
        for i in range(len(route) - 1):
            dist += self.dist_matrix[route[i]][route[i+1]]
            
        return dist

    def is_feasible(self, route):
        load = 0
        picked = set()
        delivered = set()
        
        for node_idx in route:
            node = self.nodes[node_idx]
            if node.type == 'pick':
                load += 1
                picked.add(node.order_id)
            elif node.type == 'drop':
                load -= 1
                if node.order_id not in picked:
                    return False # Drop before pick
                delivered.add(node.order_id)
            
            if load > self.capacity:
                return False
                
        if len(delivered) != len(picked):
            return False # Should not happen in complete route
            
        return True
        
    def greedy_initial_solution(self):
        # Nearest Neighbor with lookahead/feasibility
        unvisited_picks = set(range(1, self.num_orders + 1))
        # ...
        
        # Re-implementing loop for clarity
        route = []
        current_node = 0
        load = 0
        picked = set()
        delivered = set()
        
        while len(route) < 2 * self.num_orders:
            best_dist = float('inf')
            best_node = -1
            
            # Check all Pickups
            if load < self.capacity:
                for i in range(1, self.num_orders + 1):
                    if i not in picked: # Not picked yet
                        dist = self.dist_matrix[current_node][i]
                        if dist < best_dist:
                            best_dist = dist
                            best_node = i
            
            # Check all Drops
            for i in range(1, self.num_orders + 1):
                if i in picked and i not in delivered:
                    drop_node_idx = i + self.num_orders
                    dist = self.dist_matrix[current_node][drop_node_idx]
                    if dist < best_dist:
                        best_dist = dist
                        best_node = drop_node_idx
            
            if best_node != -1:
                route.append(best_node)
                current_node = best_node
                node_type = self.nodes[best_node].type
                
                if node_type == 'pick':
                    load += 1
                    picked.add(best_node) # Using node index for set
                    # Actually picked logic above used 1..N which matches node index
                else:
                    load -= 1
                    delivered.add(best_node - self.num_orders) # Store pickup index to match
            else:
                break # Should not happen
                
        return route

    # --- ALNS Operators ---
    
    def destroy_random(self, route, q):
        # Remove q orders (pick and drop pair)
        new_route = list(route)
        orders_in_route = set()
        for node in new_route:
            if self.nodes[node].type == 'pick':
                orders_in_route.add(self.nodes[node].order_id)
        
        if not orders_in_route:
            return new_route, []
            
        q = min(q, len(orders_in_route))
        removed_orders = random.sample(list(orders_in_route), q)
        
        # Remove nodes associated with these orders
        final_route = []
        for node in new_route:
            if self.nodes[node].order_id not in removed_orders:
                final_route.append(node)
                
        return final_route, removed_orders

    def destroy_worst(self, route, q):
        # Remove orders that contribute most to the objective
        current_cost = self.evaluate_objective(route)
        savings = []
        
        # Identify all orders in current route
        orders_in_route = set()
        for node in route:
            if self.nodes[node].type == 'pick':
                orders_in_route.add(self.nodes[node].order_id)
        
        if not orders_in_route:
            return list(route), []
            
        q = min(q, len(orders_in_route))
        
        # Calculate savings for each order removal
        # This is expensive O(N*L), so we might approximate or use it sparingly
        # For small N (rider orders ~15) it's fast enough
        
        for order_id in orders_in_route:
            # Create temp route without this order
            temp_route = []
            for node in route:
                if self.nodes[node].order_id != order_id:
                    temp_route.append(node)
            
            cost_without = self.evaluate_objective(temp_route)
            save = current_cost - cost_without
            savings.append((order_id, save))
            
        # Sort by savings descending
        savings.sort(key=lambda x: x[1], reverse=True)
        
        # Introduce some randomness (Randomized Worst Removal)
        # Select from top items with probability
        removed_orders = []
        candidates = list(savings)
        
        while len(removed_orders) < q and candidates:
            # Pick from top 3 or so
            idx = int(random.random()**3 * len(candidates)) # Skew towards 0
            selected = candidates.pop(idx)
            removed_orders.append(selected[0])
            
        # Construct final route
        final_route = []
        for node in route:
            if self.nodes[node].order_id not in removed_orders:
                final_route.append(node)
                
        return final_route, removed_orders

    def repair_regret(self, route, removed_orders):
        # Regret-2 Heuristic
        # For each order, find best and 2nd best insertion cost
        # Regret = 2nd_Best - Best
        # Insert order with Max Regret
        
        new_route = list(route)
        unassigned = list(removed_orders)
        
        while unassigned:
            best_regret = -1
            best_order_to_insert = -1
            best_insertion_info = None # (pick_idx, drop_idx, cost_increase)
            
            for order_idx in unassigned:
                pick_node = order_idx + 1
                drop_node = order_idx + 1 + self.num_orders
                
                # Find all valid insertions and their costs
                valid_moves = []
                
                # Current route length
                L = len(new_route)
                base_cost = self.evaluate_objective(new_route)
                
                for i in range(L + 1):
                    # Check capacity at i? (simplified feasibility check in is_feasible)
                    for j in range(i, L + 1):
                        temp_route = new_route[:i] + [pick_node] + new_route[i:j] + [drop_node] + new_route[j:]
                        
                        if self.is_feasible(temp_route):
                            cost = self.evaluate_objective(temp_route)
                            increase = cost - base_cost
                            valid_moves.append((i, j, increase))
                            
                if not valid_moves:
                    # Cannot insert this order?
                    # Should not happen if capacity allows, unless route is full
                    continue
                    
                # Sort moves by cost increase
                valid_moves.sort(key=lambda x: x[2])
                
                best_move = valid_moves[0]
                best_cost_increase = best_move[2]
                
                if len(valid_moves) >= 2:
                    second_best_cost_increase = valid_moves[1][2]
                else:
                    second_best_cost_increase = best_cost_increase * 1.5 # Arbitrary penalty if only 1 option
                    
                regret = second_best_cost_increase - best_cost_increase
                
                if regret > best_regret:
                    best_regret = regret
                    best_order_to_insert = order_idx
                    best_insertion_info = best_move
            
            if best_order_to_insert != -1:
                # Perform insertion
                i, j, _ = best_insertion_info
                pick_node = best_order_to_insert + 1
                drop_node = best_order_to_insert + 1 + self.num_orders
                
                new_route.insert(j, drop_node)
                new_route.insert(i, pick_node)
                
                unassigned.remove(best_order_to_insert)
            else:
                # Could not insert any remaining order
                print(f"Failed to insert remaining orders: {unassigned}")
                break
                
        return new_route

    def repair_greedy(self, route, removed_orders):
        # Insert removed orders one by one into best position
        new_route = list(route)
        random.shuffle(removed_orders) # Randomize insertion order
        
        for order_idx in removed_orders:
            pick_node = order_idx + 1
            drop_node = order_idx + 1 + self.num_orders
            
            best_cost = float('inf')
            best_pos_pick = -1
            best_pos_drop = -1
            
            # Try all positions for pick
            # 0..len
            for i in range(len(new_route) + 1):
                # Check capacity constraint if we insert pick at i
                # Inserting pick at i means load increases from i onwards until drop
                # We need to verify capacity along the path
                
                # Optimization: Check basic validity first
                
                # Try all positions for drop > i
                for j in range(i, len(new_route) + 1):
                    # Construct temp route
                    temp_route = new_route[:i] + [pick_node] + new_route[i:j] + [drop_node] + new_route[j:]
                    
                    if self.is_feasible(temp_route):
                        cost = self.evaluate_objective(temp_route)
                        if cost < best_cost:
                            best_cost = cost
                            best_pos_pick = i
                            best_pos_drop = j
                            
            if best_pos_pick != -1:
                new_route.insert(best_pos_drop, drop_node) # Insert drop first (at higher index)
                new_route.insert(best_pos_pick, pick_node)
            else:
                # Should not happen if feasible solution exists
                print(f"Failed to insert order {order_idx}")
                
        return new_route

    def local_search_2opt(self, route):
        best_route = list(route)
        improved = True
        
        while improved:
            improved = False
            for i in range(len(best_route) - 2):
                for j in range(i + 2, len(best_route)):
                    if j - i == 1: continue # No change
                    
                    # 2-opt reversal: reverse segment [i+1, j]
                    # Original: ... i -> i+1 ... j -> j+1 ...
                    # New: ... i -> j ... i+1 -> j+1 ...
                    
                    new_route = best_route[:i+1] + best_route[i+1:j+1][::-1] + best_route[j+1:]
                    
                    if self.is_feasible(new_route):
                        cost = self.get_route_distance(new_route)
                        if cost < self.get_route_distance(best_route) - 1e-6:
                            best_route = new_route
                            improved = True
                            break # Restart search from improved solution
                if improved:
                    break
        return best_route

    def run(self):
        try:
            # print("正在生成贪心初始解...", flush=True)
            current_route = self.greedy_initial_solution()
            
            # Apply Local Search to Initial Solution immediately
            current_route = self.local_search_2opt(current_route)
        
            current_cost = self.evaluate_objective(current_route)
            # print(f"初始成本: {current_cost:.4f}", flush=True)
            
            if len(current_route) < 2 * self.num_orders:
                # print("贪心算法未能找到完整解。中止。", flush=True)
                return current_route
                
            best_route = list(current_route)
            best_cost = current_cost
            
            # Simulated Annealing parameters
            # Start with higher temperature for exploration
            T = 2000 
            
            # Adaptive iterations based on problem size
            if self.num_orders > 50:
                iterations = 3000
            elif self.num_orders > 20:
                iterations = 2000
            elif self.num_orders > 10:
                iterations = 1000
            elif self.num_orders > 5:
                iterations = 500
            else:
                iterations = 200 # Minimum iterations increased from 100
                
            # Adjust alpha based on iterations to ensure cooling happens
            # T_end = T_start * alpha^iterations
            # alpha = (T_end / T_start) ^ (1/iterations)
            # T_start = 2000, T_end = 1
            alpha = (1.0 / 2000.0) ** (1.0 / iterations)
            
            # print(f"开始 ALNS 优化 ({iterations} 次迭代)...", flush=True)
            
            # Simulated Annealing loop
            for i in range(iterations):
                T = T * alpha
                
                # Dynamic destroy size
                # Sometimes destroy more to escape local optima
                if i % 100 == 0:
                    # Aggressive destroy
                    lower = min(4, self.num_orders)
                    upper = min(8, self.num_orders)
                    q = random.randint(lower, upper)
                else:
                    q = random.randint(1, min(4, self.num_orders))
                
                # Select destroy/repair operators
                # 20% random destroy, 80% worst destroy
                # 50% greedy repair, 50% regret repair
                
                destroy_op = self.destroy_random if random.random() < 0.2 else self.destroy_worst
                repair_op = self.repair_greedy if random.random() < 0.5 else self.repair_regret
                
                destroyed_route, removed_orders = destroy_op(current_route, q)
                new_route = repair_op(destroyed_route, removed_orders)
                
                new_cost = self.get_route_distance(new_route)
                
                # Acceptance criteria
                accept = False
                if new_cost < current_cost:
                    accept = True
                else:
                    diff = new_cost - current_cost
                    prob = math.exp(-diff / T)
                    if random.random() < prob:
                        accept = True
            
                if accept:
                    current_route = new_route
                    current_cost = new_cost
                    
                    # Intensification: Apply 2-opt only on improvement
                    if current_cost < best_cost:
                        # Try to improve the new best solution further
                        refined_route = self.local_search_2opt(current_route)
                        refined_cost = self.get_route_distance(refined_route)
                        if refined_cost < current_cost:
                            current_route = refined_route
                            current_cost = refined_cost
                        
                        best_route = list(current_route)
                        best_cost = current_cost
                        # print(f"迭代 {i}: 新的最佳成本 = {best_cost:.4f}", flush=True)
                
            # Final polish
            best_route = self.local_search_2opt(best_route)

            return best_route
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"ALNS CRASHED: {e}")
            return []


if __name__ == "__main__":
    file_path = 'data/order/order_20200301.txt'
    # Try reading first to check columns again (I saw them in LS but let's be safe)
    # The file seemed to have no header in the LS output "1->..." but maybe it does or I need to assign names.
    # The Read tool output showed: 1->courier_id... which looks like line number then content.
    # But the content itself started with courier_id... so it has a header.
    
    df = pd.read_csv(file_path)
    print(f"Total orders: {len(df)}")
    
    center, bounds = find_dense_area(df)
    
    # Filter
    # Careful with column names, assuming they match
    df_filtered = df[
        (df['pick_lat'] >= bounds[0]) & (df['pick_lat'] <= bounds[1]) &
        (df['pick_lng'] >= bounds[2]) & (df['pick_lng'] <= bounds[3])
    ].copy()
    
    print(f"Orders in dense area: {len(df_filtered)}")
    
    # 3. Solve VRP
    solver = ALNS_Solver(df_filtered, center)
    solver.run()
