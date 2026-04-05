from brain import get_traffic_inference, predict_traffic
from map_router import build_city_map, find_best_route

# Initializing
print("--- Emergency Router AI Initializing ---")
infer_engine = get_traffic_inference()
city_map = build_city_map()

# Scenario: Baarish ho rahi hai (1) aur Accident hua hai (1)
prob = predict_traffic(is_raining=1, is_accident=1, infer_engine=infer_engine)
print(f"Current High Traffic Probability: {prob*100}%")

cost_a, cost_b = find_best_route(city_map, prob)

print(f"\nFinal Estimated Time to Hospital A: {cost_a:.2f} mins")
print(f"Final Estimated Time to Hospital B: {cost_b:.2f} mins")

if cost_a < cost_b:
    print(">>> RECOMMENDATION: GO TO HOSPITAL A")
else:
    print(">>> RECOMMENDATION: GO TO HOSPITAL B")