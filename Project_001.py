# =====================================================================
# ☐ Project 001: Multidimensional Sensor Matrix Flattening & Normalization
# Lab Execution Focus: Vectorized operations to clean shaky IMU data.
# Target Tech Stack: NumPy, Random State
# VictoryAI — Day 1 Challenge Complete!
# =====================================================================

import numpy as np
import matplotlib.pyplot as plt

# 1. Initialize Random State for reproducibility (Target Tech Stack)
rng = np.random.default_rng(seed=42)

# 2. Simulate raw, uncalibrated 3-axis accelerometer and gyroscope data streams (shape: 10000, 6)
# Note: Added the missing zero to match the required 10,000 steps!
raw_sensor_data = rng.uniform(low=-15.0, high=15.0, size=(10000, 6))
print("Shape of the raw data: ",raw_sensor_data.shape)

print("--- STEP 1: RAW SENSOR INGESTION ---")
print("First raw sensor reading:", raw_sensor_data[0])
print("Shape of data stream matrix:", raw_sensor_data.shape)
print("-" * 50)

# 3. Isolate variance across columns (axis=0 tracks columns/channels)
variance = np.var(raw_sensor_data, axis=0)
print("\n--- STEP 2: VARIANCE ISOLATION ---")
print("Variance across 6 channels:", np.round(variance, 4))
print("-" * 50)

# 4. Zero-Mean Centering
mean = np.mean(raw_sensor_data, axis=0)
centered_data = raw_sensor_data - mean

print("\n--- STEP 3: MEAN CENTERING ---")
print("Original Mean per channel:", np.round(mean, 4))
print("Centered mean:", np.round(np.mean(centered_data, axis=0), 4))
print("-" * 50)

# 5. Range Compression to [-1, 1] using Min-Max scaling
mins = np.min(centered_data, axis=0)
maxs = np.max(centered_data, axis=0)
normalized_data = 2 * (centered_data - mins) / (maxs - mins) - 1

print("\n--- STEP 4: VECTORIZED COMPRESSION ---")
print("Normalized data (Timestamp 0):", np.round(normalized_data[0], 4))
# Checking global extremes to verify strict [-1, 1] boundaries
print("Global Normalized Minimum value:", np.min(normalized_data))
print("Global Normalized Maximum value:", np.max(normalized_data))
print("-" * 50)

# 6. Matrix Flattening (Final Step for Hardware Buffering)
flattened_sensor_stream = normalized_data.flatten()
print("\n--- STEP 5: HARDWARE DATA FLATTENING ---")
print("Shape of flattened array stream:", flattened_sensor_stream.shape)
print("First 12 elements of contiguous stream:\n", np.round(flattened_sensor_stream[:12], 4))
print("="*50)

# Create a wide window for our plot
plt.figure(figsize=(12,6))

#Subplot 1: The Raw Data
plt.subplot(1,2,1) # 1 row, 2 cols, 1st graph
plt.plot(raw_sensor_data[:100,2],color="red", linewidth=2, label="Raw Z-axis")
plt.title("Raw sensor data", fontsize=14, fontweight="bold")
plt.xlabel("Time (milliseconds)")
plt.ylabel("Sensor amplitude")
plt.axhline(0,color="black", linewidth=1)# Draw a center line at 0
plt.grid(True,linestyle="--", alpha=0.7)
plt.legend()

#Subplot 2: The Clean Normalised Data
plt.subplot(1,2,2) # 1 row, 2 cols, 1st graph
plt.plot(normalized_data[:100,2],color="green", linewidth=2, label="Normalized Z-axis")
plt.title("Clean data", fontsize=14, fontweight="bold")
plt.xlabel("Time (milliseconds)")
plt.ylabel("Normalized Range")
plt.axhline(0,color="black", linewidth=1)# Draw a center line at 0
plt.grid(True,linestyle="--", alpha=0.7)
plt.legend()

# Adjust layout and display the gragh on the screen
plt.tight_layout()
plt.show()