import pandas as pd
import glob
import os

# 1. Configuration: the per-run ns-3 CSVs of Sim3/ -> one row per (scene, UAV), next to this script
HERE = os.path.dirname(os.path.abspath(__file__))
input_folder = os.path.join(HERE, 'Sim3', 'sim3_perframe_runs')
output_file = os.path.join(HERE, 'combined_Sim3uav_telemetry.csv')

# Define the metrics common to the 3 UAVs
uav_metrics = [
    'device_count', 'altitude_m', 'avg_slant_dist_m', 
    'injected_load_kbps', 'rx_throughput_kbps', 'avg_e2e_delay_ms', 'true_loss_rate'
]

all_dataframes = []

# 2. Process each CSV file
csv_files = sorted(glob.glob(os.path.join(input_folder, "*.csv")))

print(f"Found {len(csv_files)} files. Processing...")

for file_path in csv_files:
    try:
        df = pd.read_csv(file_path)
        
        # Loop through UAV IDs 1, 2, and 3
        for i in range(1, 4):
            # Identify columns for this specific UAV (e.g., uav1_altitude_m)
            prefix = f'uav{i}_'
            uav_cols = ['scene'] + [prefix + m for m in uav_metrics]
            
            # Extract and rename columns
            uav_subset = df[uav_cols].copy()
            uav_subset.columns = ['scene'] + uav_metrics
            
            # Add identification metadata
            uav_subset['uav_id'] = i
            uav_subset['source_file'] = os.path.basename(file_path)
            
            all_dataframes.append(uav_subset)
            
    except Exception as e:
        print(f"Error processing {file_path}: {e}")

# 3. Merge everything and save
if all_dataframes:
    final_df = pd.concat(all_dataframes, ignore_index=True)
    
    # Reorder columns: Scene/ID info first, then metrics
    cols_order = ['scene', 'source_file', 'uav_id'] + uav_metrics
    final_df = final_df[cols_order]
    
    final_df.to_csv(output_file, index=False)
    print(f"Success! Final file saved as: {output_file}")
    print(f"Total rows in final file: {len(final_df)}")
else:
    print("No CSV files were processed.")