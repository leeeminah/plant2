import pickle
with open('/workspace/plant2/PlanT/mpc/routes/town04_raceline_mincurv13_1.pkl', 'rb') as f:
    data = pickle.load(f)

raceline = data['raceline']
velocities = [wp['velocity'] for wp in raceline]
print(f"min: {min(velocities)*3.6:.1f} km/h")
print(f"max: {max(velocities)*3.6:.1f} km/h")
print(f"mean: {sum(velocities)/len(velocities)*3.6:.1f} km/h")