#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt

print("="*60)
print("PERFORMANCE COMPARISON: MPC vs PlanT")
print("="*60)

# ==================== Load Data ====================
mpc_data = np.load('mpc_profiling.npz')
plant_data = np.load('plant_profiling.npz')

mpc_times = mpc_data['mpc_times']
mpc_total = mpc_data['total_times']

plant_times = plant_data['plant_times']
plant_total = plant_data['total_times']

print(f"✅ Loaded MPC data ({len(mpc_times)} samples)")
print(f"✅ Loaded PlanT data ({len(plant_times)} samples)")

# ==================== 1. Inference Time ====================
print("\n" + "="*60)
print("1. INFERENCE TIME COMPARISON")
print("="*60)

print(f"\nMPC Solve Time:")
print(f"  Mean:   {mpc_times.mean():.2f} ms")
print(f"  Median: {np.median(mpc_times):.2f} ms")
print(f"  P95:    {np.percentile(mpc_times, 95):.2f} ms")
print(f"  Min:    {mpc_times.min():.2f} ms")
print(f"  Max:    {mpc_times.max():.2f} ms")

print(f"\nPlanT Inference Time:")
print(f"  Mean:   {plant_times.mean():.2f} ms")
print(f"  Median: {np.median(plant_times):.2f} ms")
print(f"  P95:    {np.percentile(plant_times, 95):.2f} ms")
print(f"  Min:    {plant_times.min():.2f} ms")
print(f"  Max:    {plant_times.max():.2f} ms")

# ==================== 2. Speedup ====================
print("\n" + "="*60)
print("2. SPEEDUP ANALYSIS")
print("="*60)

speedup = mpc_times.mean() / plant_times.mean()
print(f"\nSpeedup: {speedup:.1f}x faster")
print(f"  PlanT is {speedup:.1f}x faster than MPC")

# ==================== 3. Frequency ====================
print("\n" + "="*60)
print("3. CONTROL FREQUENCY")
print("="*60)

mpc_freq = 1000 / mpc_times.mean()
plant_freq = 1000 / plant_times.mean()

print(f"\nTheoretical Max Frequency:")
print(f"  MPC:   {mpc_freq:.1f} Hz")
print(f"  PlanT: {plant_freq:.1f} Hz")

print(f"\nReal-time Capability (10 Hz target):")
print(f"  MPC:   {'✅ Yes' if mpc_freq >= 10 else '❌ No'} ({mpc_freq:.1f} Hz)")
print(f"  PlanT: {'✅ Yes' if plant_freq >= 10 else '❌ No'} ({plant_freq:.1f} Hz)")

# ==================== 4. Total Step Time ====================
print("\n" + "="*60)
print("4. TOTAL STEP TIME")
print("="*60)

print(f"\nMPC Total Step:")
print(f"  Mean: {mpc_total.mean():.2f} ms")

print(f"\nPlanT Total Step:")
print(f"  Mean: {plant_total.mean():.2f} ms")

# ==================== 5. Summary Table ====================
print("\n" + "="*60)
print("5. SUMMARY TABLE")
print("="*60)

print("\n{:<25} {:<20} {:<20}".format("Metric", "MPC", "PlanT"))
print("-" * 65)
print("{:<25} {:<20} {:<20}".format("Method", "Optimization", "Neural Network"))
print("{:<25} {:<20.2f} {:<20.2f}".format("Inference (ms)", mpc_times.mean(), plant_times.mean()))
print("{:<25} {:<20.2f} {:<20.2f}".format("Total Step (ms)", mpc_total.mean(), plant_total.mean()))
print("{:<25} {:<20.1f} {:<20.1f}".format("Max Freq (Hz)", mpc_freq, plant_freq))
print("{:<25} {:<20} {:<20}".format("Speedup", "1.0x", f"{speedup:.1f}x"))

print("\n" + "="*60)
print("Comparison complete!")
print("="*60)