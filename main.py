import pandas as pd
import numpy as np
import time
import math
import os
import datetime
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
import warnings
import copy

# Import algorithms
import alns_delivery
import cplex_delivery

# Constants
COST_PER_KM = 3.0
REVENUE_PER_KM = 4.0
NUM_RIDERS = 5
RIDER_SPEED_KMH = 20.0
SIM_START_TIME = "08:00:00"
SIM_END_TIME = "20:00:00"
TIME_WINDOW_MIN = 10
env_nr = os.environ.get('NUM_RIDERS')
if env_nr:
    try:
        NUM_RIDERS = int(env_nr)
    except:
        pass
UX_ALPHA = 0.5
UX_BETA = 1.0
env_alpha = os.environ.get('UX_ALPHA')
env_beta = os.environ.get('UX_BETA')
if env_alpha:
    try:
        UX_ALPHA = float(env_alpha)
    except:
        pass
if env_beta:
    try:
        UX_BETA = float(env_beta)
    except:
        pass
DEFAULT_RIDER_LIST = [3, 5, 10]
OBJ_UX_WEIGHT = 10.0

class RiderAgent:
    def __init__(self, rider_id, start_pos):
        self.id = rider_id
        self.pos = start_pos # (lat, lng)
        self.inventory = [] # list of order_ids currently carried
        self.current_route = [] # list of node objects or indices
        self.total_dist = 0.0
        self.completed_orders = 0
        self.route_history = [] # For debugging/viz

    def update_position(self, new_pos, dist):
        self.pos = new_pos
        self.total_dist += dist

def run_simulation(algo_name, df_area_init, riders_init, start_dt, end_dt):
    print(f"\n====== 开始模拟: {algo_name} ======")
    
    # Deep copy state
    df_area = df_area_init.copy()
    riders = copy.deepcopy(riders_init)
    
    current_time = start_dt + pd.Timedelta(minutes=TIME_WINDOW_MIN) # First planning
    
    total_revenue_dist = 0.0
    
    # Track stats for final report
    start_sim_time = time.time()
    if 'delivered_dt' not in df_area.columns:
        df_area['delivered_dt'] = pd.NaT
    
    while current_time <= end_dt:
        print(f"[{algo_name}] 时间: {current_time.time()}", flush=True)
        
        # 1. Identify Available Orders
        if 'status' not in df_area.columns:
            df_area['status'] = 'new'
            df_area['assigned_rider'] = -1
        
        mask_new = (df_area['dt'] <= current_time) & (df_area['status'] == 'new')
        new_indices = df_area[mask_new].index
        df_area.loc[new_indices, 'status'] = 'pending'
        
        pending_mask = df_area['status'] == 'pending'
        pending_orders = df_area[pending_mask].copy()
        
        # print(f"  待分配订单: {len(pending_orders)}")
        
        # Distribute Pending Orders (Clustering)
        if len(pending_orders) > 0:
            n_clusters = min(NUM_RIDERS, len(pending_orders))
            if n_clusters > 0:
                X = pending_orders[['pick_lat', 'pick_lng']].values
                
                # K-Means seeded with rider positions
                rider_positions = np.array([[r.pos[0], r.pos[1]] for r in riders])
                
                # Handle edge case where n_clusters < NUM_RIDERS (fewer orders than riders)
                # Just use regular KMeans if seeded fails or logic complex
                # Seeded KMeans requires n_clusters = n_init_centers usually?
                # Actually, if we want to assign to riders, we should cluster into min(N, Riders)
                # If we have 10 riders but 2 orders, we make 2 clusters.
                # Which riders get them? The closest ones.
                
                if len(pending_orders) >= NUM_RIDERS:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=ConvergenceWarning)
                        kmeans = KMeans(n_clusters=NUM_RIDERS, init=rider_positions, n_init=1)
                        pending_orders['temp_rider_id'] = kmeans.fit_predict(X)
                else:
                    # Assign to nearest rider directly
                    pending_orders['temp_rider_id'] = -1
                    for idx, row in pending_orders.iterrows():
                        min_d = float('inf')
                        best_r = 0
                        for r in riders:
                            d = alns_delivery.get_distance(row['pick_lat'], row['pick_lng'], r.pos[0], r.pos[1])
                            if d < min_d:
                                min_d = d
                                best_r = r.id
                        pending_orders.at[idx, 'temp_rider_id'] = best_r

                # Update global assignment
                for idx, row in pending_orders.iterrows():
                    df_area.at[idx, 'assigned_rider'] = row['temp_rider_id']
        
        # 2. Plan and Move
        for rider in riders:
            # Prepare Data
            my_pending = df_area[
                (df_area['assigned_rider'] == rider.id) & 
                (df_area['status'] == 'pending')
            ].copy()
            
            my_inventory_ids = rider.inventory
            
            # Combine inventory and pending
            # NOTE: For CPLEX, we must limit the number of orders to prevent timeout/dropped orders
            # Inventory MUST be included. Pending can be sliced.
            
            my_inventory_df = pd.DataFrame()
            if my_inventory_ids:
                my_inventory_df = df_area[df_area['tracking_id'].isin(my_inventory_ids)].copy()
                # Treat inventory as picking from current location
                my_inventory_df['pick_lat'] = rider.pos[0]
                my_inventory_df['pick_lng'] = rider.pos[1]
            
            if algo_name == 'CPLEX':
                # Limit total orders (Inventory + Pending) to ~10
                # Priority: Inventory > Pending
                remaining_slots = 10 - len(my_inventory_df)
                if remaining_slots < 0: remaining_slots = 0 # Should process inventory at least?
                
                # If inventory is huge, we might still have issues, but let's assume inventory < 10
                if len(my_pending) > remaining_slots:
                    # Take head (could be improved to take closest)
                    my_pending_use = my_pending.head(remaining_slots).copy()
                else:
                    my_pending_use = my_pending.copy()
            else:
                my_pending_use = my_pending.copy()
            
            if len(my_inventory_df) > 0:
                combined_orders = pd.concat([my_inventory_df, my_pending_use], ignore_index=True)
            else:
                combined_orders = my_pending_use
                
            if len(combined_orders) == 0:
                continue
                
            # EXECUTE ALGORITHM
            route_nodes = [] # List of objects with lat, lon, order_id (local idx)
            
            try:
                if algo_name == 'ALNS':
                    print(f"DEBUG: Rider {rider.id} running ALNS with {len(combined_orders)} orders")
                    solver = alns_delivery.ALNS_Solver(combined_orders, rider.pos)
                    solver.num_orders = len(combined_orders)
                    # Suppress output?
                    # We can capture stdout but maybe too complex. Just let it print or modify ALNS to be quiet.
                    # Assuming ALNS prints a lot.
                    route_indices = solver.run()
                    print(f"DEBUG: Rider {rider.id} ALNS finished")
                    # Convert indices to objects
                    for idx in route_indices:
                        n = solver.nodes[idx]
                        route_nodes.append(n) # ALNS Node object
                        
                elif algo_name == 'CPLEX':
                    # CPLEX Solver
                    # Returns list of SimpleNode objects
                    # Time limit small for simulation speed
                    route_nodes = cplex_delivery.solve_cplex_vrp(combined_orders, rider.pos, time_limit=5)
                    if route_nodes is None:
                        # Failed or no solution?
                        # If failed, rider does nothing this turn?
                        # Or we fallback to greedy?
                        # Let's assume stay put.
                        route_nodes = []
                    elif len(route_nodes) == 0:
                         # CPLEX returned empty route (maybe dropped all?)
                         pass
                        
            except Exception as e:
                print(f"Rider {rider.id} Error ({algo_name}): {e}")
                route_nodes = []

            # 3. Simulate Movement
            if not route_nodes:
                continue
                
            max_dist = RIDER_SPEED_KMH * (TIME_WINDOW_MIN / 60.0)
            current_dist = 0.0
            time_consumed_min = 0.0
            last_pos = rider.pos
            finished_step = False
            
            # Note: route_nodes is a list of objects (Node or SimpleNode)
            # Both have lat, lon, type, order_id (local index in combined_orders)
            
            for node in route_nodes:
                if finished_step:
                    continue
                
                # Handle 'lon' vs 'lng' attribute name difference if any
                # ALNS Node has 'lat', 'lon' (I changed main.py previously to use .lon)
                # CPLEX SimpleNode has 'lat', 'lon'
                n_lat = node.lat
                n_lon = node.lon
                
                dist = alns_delivery.get_distance(last_pos[0], last_pos[1], n_lat, n_lon)
                
                if current_dist + dist <= max_dist:
                    current_dist += dist
                    time_consumed_min += (dist / RIDER_SPEED_KMH) * 60.0
                    rider.total_dist += dist
                    last_pos = (n_lat, n_lon)
                    
                    # Process Action
                    local_idx = node.order_id
                    # order_id in combined_orders
                    if local_idx < len(combined_orders):
                        tracking_id = combined_orders.iloc[local_idx]['tracking_id']
                        
                        real_idx = df_area[df_area['tracking_id'] == tracking_id].index
                        if len(real_idx) > 0:
                            idx = real_idx[0]
                            if node.type == 'pick':
                                df_area.at[idx, 'status'] = 'picked'
                                if tracking_id not in rider.inventory:
                                    rider.inventory.append(tracking_id)
                            elif node.type == 'drop':
                                df_area.at[idx, 'status'] = 'delivered'
                                if tracking_id in rider.inventory:
                                    rider.inventory.remove(tracking_id)
                                rider.completed_orders += 1
                                df_area.at[idx, 'delivered_dt'] = current_time + pd.Timedelta(minutes=time_consumed_min)
                                # Revenue
                                r = df_area.loc[idx]
                                total_revenue_dist += alns_delivery.get_distance(r['pick_lat'], r['pick_lng'], r['deliver_lat'], r['deliver_lng'])
                else:
                    ratio = (max_dist - current_dist) / dist
                    new_lat = last_pos[0] + (n_lat - last_pos[0]) * ratio
                    new_lng = last_pos[1] + (n_lon - last_pos[1]) * ratio
                    rider.pos = (new_lat, new_lng)
                    rider.total_dist += (max_dist - current_dist)
                    finished_step = True
            
            if not finished_step:
                rider.pos = last_pos

        current_time += pd.Timedelta(minutes=TIME_WINDOW_MIN)

    # Calculate Stats
    total_delivered = df_area[df_area['status'] == 'delivered'].shape[0]
    gross_revenue = total_revenue_dist * REVENUE_PER_KM
    total_cost = sum(r.total_dist for r in riders) * COST_PER_KM
    profit = gross_revenue - total_cost
    if 'promise_dt' in df_area.columns:
        ddf = df_area[df_area['status'] == 'delivered'][['promise_dt', 'delivered_dt']].dropna()
        if len(ddf) > 0:
            early = np.maximum(0.0, (ddf['promise_dt'] - ddf['delivered_dt']).dt.total_seconds().values / 60.0)
            late = np.maximum(0.0, (ddf['delivered_dt'] - ddf['promise_dt']).dt.total_seconds().values / 60.0)
            ux_vals = np.exp(-UX_ALPHA * np.log1p(early) - UX_BETA * np.log1p(late))
            ux_score = float(np.mean(ux_vals))
        else:
            ux_score = float('nan')
    else:
        ux_score = float('nan')
    # Use (1 - UX) so that minimizing objective maximizes UX
    objective = total_cost + OBJ_UX_WEIGHT * (1.0 - ux_score) if not np.isnan(ux_score) else total_cost
    
    print(f"\n[{algo_name}] 模拟结束。耗时: {time.time()-start_sim_time:.2f}s")
    print(f"  已配送: {total_delivered}/{len(df_area)}")
    print(f"  净利润: {profit:.2f}")
    
    return {
        'algorithm': algo_name,
        'total_orders': len(df_area),
        'delivered': total_delivered,
        'revenue': gross_revenue,
        'cost': total_cost,
        'profit': profit,
        'ux': ux_score,
        'objective': objective,
        'riders': riders
    }

def main():
    global NUM_RIDERS
    print("=== 动态路线优化模拟系统 (ALNS vs CPLEX) ===")
    print(f"参数: 窗口={TIME_WINDOW_MIN}分钟, 速度={RIDER_SPEED_KMH}km/h, 骑手={NUM_RIDERS}")
    
    # 1. Load Data
    data_path = r'c:\Users\jinch\Desktop\Take_away_platform\2.0\data\dataset.csv'
    if not os.path.exists(data_path):
        print(f"错误: 未在 {data_path} 找到数据文件")
        return

    print(f"正在加载数据...")
    df = pd.read_csv(data_path)
    
    # Rename columns to English standard
    # id,发出时刻,取货点-经度,取货点-维度,送货点-经度,送货点-维度,货物重量,天气,商家确认时间,骑手接单时间,平台承诺送达时间,平台预估取餐时间,取餐 AOI（行政/商圈）ID,商家 ID,订单属性
    # to: tracking_id, create_time, pick_lng, pick_lat, deliver_lng, deliver_lat, promise_deliver_time (optional)
    
    df = df.rename(columns={
        'id': 'tracking_id',
        '发出时刻': 'create_time',
        '取货点-经度': 'pick_lng',
        '取货点-维度': 'pick_lat',
        '送货点-经度': 'deliver_lng',
        '送货点-维度': 'deliver_lat',
        '平台承诺送达时间': 'promise_deliver_time'
    })
    
    # Time conversion
    # create_time in dataset is timestamp
    df['dt'] = pd.to_datetime(df['create_time'], unit='s') + pd.Timedelta(hours=8)
    if 'promise_deliver_time' in df.columns:
        df['promise_dt'] = pd.to_datetime(df['promise_deliver_time'], unit='s') + pd.Timedelta(hours=8)
    
    # Filter Area
    # Lat: 39.18466 - 39.21169 , Lng: 121.41785 - 121.45271
    lat_min, lat_max = 39.18466, 39.21169
    lng_min, lng_max = 121.41785, 121.45271
    
    df_area = df[
        (df['pick_lat'] >= lat_min) & (df['pick_lat'] <= lat_max) &
        (df['pick_lng'] >= lng_min) & (df['pick_lng'] <= lng_max)
    ].copy().reset_index(drop=True)
    
    print(f"筛选区域内订单数: {len(df_area)}")
    
    if len(df_area) == 0:
        print("无符合区域条件的订单。退出。")
        return
        
    # Determine simulation time from data
    start_dt = df_area['dt'].min()
    end_dt = df_area['dt'].max() + pd.Timedelta(minutes=30) # Add buffer
    
    # Optional: Limit duration for testing
    env_dur = os.environ.get('SIM_DURATION_HOURS')
    if env_dur:
        try:
            dur_h = float(env_dur)
            end_dt = min(end_dt, start_dt + pd.Timedelta(hours=dur_h))
            print(f"DEBUG: Limiting simulation to {dur_h} hours.")
        except:
            pass
            
    print(f"模拟时间段: {start_dt} 至 {end_dt}")
    
    # Center for riders
    center = (df_area['pick_lat'].mean(), df_area['pick_lng'].mean())
    
    # Skip old filtering logic
    # df_filtered = df[(df['dt'] >= start_dt) & (df['dt'] <= end_dt)].copy().reset_index(drop=True)
    # ...
    # center, bounds = alns_delivery.find_dense_area(df_filtered)
    # df_area = ...
    
    nr_list_env = os.environ.get('NUM_RIDERS_LIST')
    csv_rows = []
    rider_list = []
    if nr_list_env:
        for s in nr_list_env.split(','):
            try:
                rider_list.append(int(s.strip()))
            except:
                print(f"DEBUG: Invalid rider count string: {s}")
    else:
        rider_list = DEFAULT_RIDER_LIST
    for nr_val in rider_list:
        NUM_RIDERS = nr_val
        riders_init_loop = [RiderAgent(i, center) for i in range(NUM_RIDERS)]
        try:
            res_alns_loop = run_simulation('ALNS', df_area, riders_init_loop, start_dt, end_dt)
            res_cplex_loop = run_simulation('CPLEX', df_area, riders_init_loop, start_dt, end_dt)
            for res in [res_alns_loop, res_cplex_loop]:
                csv_rows.append({
                    'Algorithm': res['algorithm'],
                    'Total Orders': res['total_orders'],
                    'Delivered': res['delivered'],
                    'Revenue': res['revenue'],
                    'Cost': res['cost'],
                    'Profit': res['profit'],
                    'UX': res['ux'],
                    'Objective': res['objective'],
                    'RiderCount': nr_val
                })
            
            # Save incrementally
            pd.DataFrame(csv_rows).to_csv('simulation_comparison_new.csv', index=False)
            print(f"DEBUG: Saved intermediate results to 'simulation_comparison_new.csv'")
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"ERROR in batch run for {NUM_RIDERS} riders: {e}")
            
    pd.DataFrame(csv_rows).to_csv('simulation_comparison_new.csv', index=False)
    print("\n已保存综合结果至 'simulation_comparison_new.csv'")
    return

if __name__ == "__main__":
    main()
