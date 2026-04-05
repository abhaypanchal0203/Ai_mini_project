import matplotlib
matplotlib.use('Agg')
from flask import Flask, render_template, request
from brain import get_traffic_inference, predict_traffic
import folium
import requests 
import io, base64
import matplotlib.pyplot as plt
from geopy.geocoders import Nominatim # Text address ko map location banane ke liye

app = Flask(__name__)
infer_engine = get_traffic_inference()
geolocator = Nominatim(user_agent="ambulance_ai_project")

# Mumbai ke real hospitals
HOSPITALS = {
    "Hospital A (Nanavati)": [19.1025, 72.8454],
    "Hospital B (Lilavati)": [19.0510, 72.8282],
    "Hospital C (KEM)": [19.0020, 72.8420]
}

# OSRM API se Asli Sadak ka rasta nikalne wala function
def get_real_route(start_coords, end_coords):
    url = f"http://router.project-osrm.org/route/v1/driving/{start_coords[1]},{start_coords[0]};{end_coords[1]},{end_coords[0]}?overview=full&geometries=geojson"
    try:
        response = requests.get(url).json()
        if response.get('code') == 'Ok':
            dist = response['routes'][0]['distance'] / 1000.0 # km
            base_time = response['routes'][0]['duration'] / 60.0 # mins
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
        # 1. Location Data Handle Karna (Manual vs GPS)
        manual_loc = request.form.get('manual_loc', '').strip()
        lat_str = request.form.get('lat', '')
        lng_str = request.form.get('lng', '')

        accident_coords = None
        display_name = ""

        # Agar GPS use kiya gaya hai
        if lat_str and lng_str:
            accident_coords = [float(lat_str), float(lng_str)]
            display_name = "Live GPS Location"
        
        # Agar Manual text type kiya hai
        elif manual_loc:
            # Smart Search Query Logic
            search_query = manual_loc
            if "mumbai" not in search_query.lower():
                search_query += ", Mumbai, India"
            
            # Timeout 10 seconds kar diya taaki API fail na ho
            location = geolocator.geocode(search_query, timeout=10)
            if location:
                accident_coords = [location.latitude, location.longitude]
                display_name = manual_loc.upper()
            else:
                return "❌ Location not found. Please type a valid area name (e.g., 'Andheri') or use GPS."
        else:
            return "❌ Error: Please enter a location or fetch GPS."

        # 2. AI Traffic Logic
        rain = int(request.form['rain'])
        peak_hour = int(request.form['peak_hour'])
        prob = predict_traffic(rain, peak_hour, infer_engine)
        
        # 3. Hospitals ka distance nikalna
        results = []
        for h_name, h_coords in HOSPITALS.items():
            dist, base_time, route_geom = get_real_route(accident_coords, h_coords)
            
            if dist is None: 
                continue
                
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

        # 4. Light Map Generate
        m = folium.Map(location=accident_coords, zoom_start=13)
        folium.Marker(accident_coords, popup=f"🚨 ACCIDENT: {display_name}", icon=folium.Icon(color="red", icon="info-sign")).add_to(m)
        
        for res in results:
            color = "green" if res == best_hosp else "blue"
            icon_type = "ok-sign" if res == best_hosp else "plus"
            folium.Marker(res['coords'], popup=f"{res['name']} ({res['time']} mins)", 
                          icon=folium.Icon(color=color, icon=icon_type)).add_to(m)
            
            if res == best_hosp:
                route_coords = [[coord[1], coord[0]] for coord in res['route_geom']['coordinates']]
                folium.PolyLine(route_coords, color="#10b981", weight=6, opacity=0.9).add_to(m)

        map_html = m._repr_html_()

        # 5. Clean Light Theme Graph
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

        return render_template('index.html', 
                               manual_loc=manual_loc,
                               selected_rain=rain, 
                               selected_peak=peak_hour,
                               results=results, 
                               best=best_hosp,
                               prob=round(prob*100, 2),
                               map_html=map_html,
                               plot_url=plot_url)
    except Exception as e:
        print("ERROR:", e)
        return f"Ek error aaya hai: {e}. Check terminal."

if __name__ == '__main__':
    app.run(debug=True)