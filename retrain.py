import subprocess
import sys

print("=" * 50)
print("RETRAIN PIPELINE STARTING")
print("=" * 50)

print("\n[1/2] Training models...")
result = subprocess.run(["python", "train.py"], check=False)
if result.returncode != 0:
    print("Training failed. Aborting.")
    sys.exit(1)

print("\n[2/2] Promoting best model...")
result = subprocess.run(["python", "promote.py"], check=False)
if result.returncode != 0:
    print("Promotion failed. Aborting.")
    sys.exit(1)

print("\n" + "=" * 50)
print("RETRAIN PIPELINE COMPLETE")
print("=" * 50)