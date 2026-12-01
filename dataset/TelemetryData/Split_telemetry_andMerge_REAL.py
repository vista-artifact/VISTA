import pandas as pd
import glob
import os

# 1. Configuration: the per-run ns-3 CSVs of Real/ -> one row per (scene, UAV), next to this script
HERE = os.path.dirname(os.path.abspath(__file__))
input_folder = os.path.join(HERE, 'Real', 'real2_runs')
output_file = os.path.join(HERE, 'combined_real2uav_telemetry.csv')

# Define the metrics common to both UAVs (without the prefix)
uav_metrics = [
    'active', 'device_count', 'altitude_m', 'avg_slant_dist_m', 
    'injected_load_kbps', 'rx_throughput_kbps', 'avg_e2e_delay_ms', 'pkt_loss_rate'
]

all_dataframes = []

# 2. Process each CSV file
# This looks for all files ending in .csv in the folder
csv_files = sorted(glob.glob(os.path.join(input_folder, "*.csv")))

print(f"Found {len(csv_files)} files. Processing...")

for file_path in csv_files:
    try:
        df = pd.read_csv(file_path)
        
        # --- Process UAV 1 ---
        # Select scene, uav1 metrics, and the EV data where UAV1 is the sender
        uav1_cols = ['scene'] + [f'uav1_{m}' for m in uav_metrics] + \
                    ['ev_1to2_rx_kbps', 'ev_1to2_avg_e2e_delay_ms', 'ev_1to2_loss_rate']
        
        uav1 = df[uav1_cols].copy()
        uav1.columns = ['scene'] + uav_metrics + ['ev_tx_kbps', 'ev_tx_delay_ms', 'ev_tx_loss']
        uav1['uav_id'] = 1
        uav1['source_file'] = os.path.basename(file_path) # Track which file this came from

        # --- Process UAV 2 ---
        # Select scene, uav2 metrics, and the EV data where UAV2 is the sender
        uav2_cols = ['scene'] + [f'uav2_{m}' for m in uav_metrics] + \
                    ['ev_2to1_rx_kbps', 'ev_2to1_avg_e2e_delay_ms', 'ev_2to1_loss_rate']
        
        uav2 = df[uav2_cols].copy()
        uav2.columns = ['scene'] + uav_metrics + ['ev_tx_kbps', 'ev_tx_delay_ms', 'ev_tx_loss']
        uav2['uav_id'] = 2
        uav2['source_file'] = os.path.basename(file_path)

        # Combine UAV1 and UAV2 for this specific file
        file_combined = pd.concat([uav1, uav2], ignore_index=True)
        
        # Add to our master list
        all_dataframes.append(file_combined)
        
    except Exception as e:
        print(f"Error processing {file_path}: {e}")

# 3. Merge everything and save
if all_dataframes:
    final_df = pd.concat(all_dataframes, ignore_index=True)
    
    # Reorder columns to make it readable
    cols_order = ['scene', 'source_file', 'uav_id'] + uav_metrics + ['ev_tx_kbps', 'ev_tx_delay_ms', 'ev_tx_loss']
    final_df = final_df[cols_order]
    
    final_df.to_csv(output_file, index=False)
    print(f"Success! Final file saved as: {output_file}")
    print(f"Total rows: {len(final_df)}")
else:
    print("No CSV files were processed.")