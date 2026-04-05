import networkx as nx

def build_city_map():
    G = nx.Graph()
    # (Start, End, Distance in km)
    edges = [
        ('Ambulance_Base', 'Chowk_1', 4),
        ('Chowk_1', 'Hospital_A', 10),
        ('Chowk_1', 'Hospital_B', 15),
        ('Ambulance_Base', 'Hospital_B', 22)
    ]
    G.add_weighted_edges_from(edges)
    return G

def find_best_route(G, traffic_prob):
    # Dynamic Cost Calculation: Distance + (Traffic Prob * Penalty)
    # Agar traffic high hai, toh rasta 'mehenga' ho jayega
    penalty_factor = 20 # 20 mins extra penalty for high traffic
    
    for u, v, data in G.edges(data=True):
        data['dynamic_cost'] = data['weight'] + (traffic_prob * penalty_factor)
    
    # UCS - Finding shortest path based on dynamic_cost
    path_a = nx.shortest_path_length(G, source='Ambulance_Base', target='Hospital_A', weight='dynamic_cost')
    path_b = nx.shortest_path_length(G, source='Ambulance_Base', target='Hospital_B', weight='dynamic_cost')
    
    return path_a, path_b