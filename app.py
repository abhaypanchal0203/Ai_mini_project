import matplotlib
matplotlib.use('Agg')
from flask import Flask, render_template, request
from brain import get_traffic_inference, predict_traffic
import folium
import requests 
import io, base64
import matplotlib.pyplot as plt
import networkx as nx  # <-- NAYI LIBRARY DIRECTED GRAPH KE LIYE
from geopy.geocoders import Nominatim

app = Flask(__name__)
infer_engine = get_traffic_inference()
geolocator = Nominatim(user_agent="ambulance_ai_project")

# Mumbai ke real hospitals
HOSPITALS = {
    "Hospital A (Nanavati)": [19.1025, 72.8454],
    "Hospital B (Lilavati)": [19.0510, 72.8282],
    "Hospital C (KEM)": [19.0020, 72.8420]
}

def get_real_route(start_coords, end_coords):
    url = f"http://router.project-osrm.org/route/v1/driving/{start_coords[1]},{start_coords[0]};{end_coords[1]},{end_coords[0]}?overview=full&geometries=geojson"
    try:
        response = requests.get(url).json()
        if response.get('code') == 'Ok':
            dist = response['routes'][0]['distance'] / 1000.0 
            base_time = response['routes'][0]['duration'] / 60.0 
            route_geom = response['routes'][0]['geometry'] 
            return dist, base_time, route_geom
    except Exception as e:
        print("OSRM API Error:", e)
    return None, None, None

@app.route('/')
def index():
    return render_template('index.html', selected_rain=0, selected_peak=0)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        manual_loc = request.form.get('manual_loc', '').strip()
        lat_str = request.form.get('lat', '')
        lng_str = request.form.get('lng', '')

        accident_coords = None
        display_name = ""

        if lat_str and lng_str:
            accident_coords = [float(lat_str), float(lng_str)]
            display_name = "Live GPS Location"
        elif manual_loc:
            search_query = manual_loc
            if "mumbai" not in search_query.lower():
                search_query += ", Mumbai, India"
            
            location = geolocator.geocode(search_query, timeout=10)
            if location:
                accident_coords = [location.latitude, location.longitude]
                display_name = manual_loc.upper()
            else:
                return "❌ Location not found. Please type a valid area name (e.g., 'Andheri') or use GPS."
        else:
            return "❌ Error: Please enter a location or fetch GPS."

        # AI Traffic Logic
        rain = int(request.form['rain'])
        peak_hour = int(request.form['peak_hour'])
        prob = predict_traffic(rain, peak_hour, infer_engine)
        
        results = []
        for h_name, h_coords in HOSPITALS.items():
            dist, base_time, route_geom = get_real_route(accident_coords, h_coords)
            if dist is None: continue
            travel_time = base_time * (1 + (prob * 1.5))
            
            results.append({
                "name": h_name,
                "coords": h_coords,
                "dist": round(dist, 2),
                "time": round(travel_time, 2),
                "route_geom": route_geom 
            })

        if not results:
            return "❌ Route API Error. Please check your internet connection."

        best_hosp = min(results, key=lambda x: x['time'])

        # Map Generate (Folium)
        m = folium.Map(location=accident_coords, zoom_start=13)
        folium.Marker(accident_coords, popup=f"🚨 ACCIDENT: {display_name}", icon=folium.Icon(color="red", icon="info-sign")).add_to(m)
        
        for res in results:
            color = "green" if res == best_hosp else "blue"
            icon_type = "ok-sign" if res == best_hosp else "plus"
            folium.Marker(res['coords'], popup=f"{res['name']} ({res['time']} mins)", icon=folium.Icon(color=color, icon=icon_type)).add_to(m)
            
            if res == best_hosp:
                route_coords = [[coord[1], coord[0]] for coord in res['route_geom']['coordinates']]
                folium.PolyLine(route_coords, color="#10b981", weight=6, opacity=0.9).add_to(m)

        map_html = m._repr_html_()

        # Traffic Graph
        plt.figure(figsize=(5, 2))
        plt.bar(['Traffic Probability'], [prob*100], color='#ef4444', width=0.5)
        plt.ylim(0, 100)
        plt.title("Live AI Traffic Risk", color='#1e293b', fontweight='bold')
        plt.tight_layout()
        img = io.BytesIO()
        plt.savefig(img, format='png', bbox_inches='tight')
        img.seek(0)
        plot_url = base64.b64encode(img.getvalue()).decode()
        plt.close()

        # ---------------------------------------------------------
        # NEW: DIRECTED GRAPH (Dijkstra Visualization)
        # ---------------------------------------------------------
        plt.figure(figsize=(8, 4))
        G = nx.DiGraph()
        pos = {}
        edge_labels = {}
        
        acc_node = "🚨 Start"
        pos[acc_node] = (0, 0)
        
        y_pos = [1, 0, -1] # Y-axis positions for 3 paths
        best_index = results.index(best_hosp)
        
        for i, res in enumerate(results):
            h_name = res['name'].split(" ")[0] # Only take "Hospital" + Letter
            mid_node = f"Node {i+1}" # Waypoint to show graph structure
            
            # Split time to show edge weights conceptually
            t1 = round(res['time'] * 0.4, 1)
            t2 = round(res['time'] * 0.6, 1)
            
            G.add_edge(acc_node, mid_node, weight=t1)
            G.add_edge(mid_node, h_name, weight=t2)
            
            pos[mid_node] = (1, y_pos[i])
            pos[h_name] = (2, y_pos[i])
            
            edge_labels[(acc_node, mid_node)] = f"{t1}m"
            edge_labels[(mid_node, h_name)] = f"{t2}m"

        best_h_name = best_hosp['name'].split(" ")[0]
        best_mid = f"Node {best_index+1}"
        
        # Color coding for optimal path vs others
        node_colors = ['#10b981' if node in [acc_node, best_mid, best_h_name] else '#cbd5e1' for node in G.nodes()]
        edge_colors = ['#10b981' if (u==acc_node and v==best_mid) or (u==best_mid and v==best_h_name) else '#94a3b8' for u,v in G.edges()]
        edge_widths = [3.0 if c == '#10b981' else 1.0 for c in edge_colors]

        # Draw the Directed Graph
        nx.draw(G, pos, with_labels=True, node_color=node_colors, edge_color=edge_colors, 
                width=edge_widths, node_size=2500, font_size=9, font_weight="bold", 
                arrowsize=20, edgecolors="#334155")
        
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=9, font_color="#dc2626")
        
        plt.title("Routing Graph (Optimal Path Calculation)", color='#1e293b', fontweight='bold')
        plt.tight_layout()
        img2 = io.BytesIO()
        plt.savefig(img2, format='png', bbox_inches='tight', dpi=150)
        img2.seek(0)
        optimal_plot_url = base64.b64encode(img2.getvalue()).decode()
        plt.close()
        # ---------------------------------------------------------

        return render_template('index.html', 
                               manual_loc=manual_loc,
                               selected_rain=rain, 
                               selected_peak=peak_hour,
                               results=results, 
                               best=best_hosp,
                               prob=round(prob*100, 2),
                               map_html=map_html,
                               plot_url=plot_url,
                               optimal_plot_url=optimal_plot_url)
    except Exception as e:
        print("ERROR:", e)
        return f"Ek error aaya hai: {e}. Check terminal."

if __name__ == '__main__':
    app.run(debug=True)