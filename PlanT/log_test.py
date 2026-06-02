from tensorboard.backend.event_processing import event_accumulator
import os

log_dir = "/workspace/plant2/PlanT/outputs/PlanT2_train/DEBUG/2026-02-11_01-28-01/lightning_logs/version_0"
files = os.listdir(log_dir)
event_file = [f for f in files if "events.out.tfevents" in f][0]

ea = event_accumulator.EventAccumulator(os.path.join(log_dir, event_file))
ea.Reload()

print("Available scalar tags:")
print(ea.Tags()["scalars"])

# 예시: train/loss_all 출력
for tag in ea.Tags()["scalars"]:
    events = ea.Scalars(tag)
    print(f"\nTag: {tag}")
    print(f"Last value: {events[-1].value}")
    print(f"Min value: {min(e.value for e in events)}")
