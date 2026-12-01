import pandas as pd
import glob
import os

# 1. Configuration: the per-run ns-3 CSVs of Sim5/ -> one row per (scene, UAV), next to this script
HERE = os.path.dirname(os.path.abspath(__file__))
input_folder = os.path.join(HERE, 'Sim5', 'sim5_perframe_runs')
output_file = os.path.join(HERE, 'combined_Sim5uav_telemetry.csv')

# Metrics that are unique to each UAV (prefixed with uav1_, uav2_, etc.)
uav_metrics = [
    'device_count', 'avg_slant_dist_m', 'injected_load_kbps', 
    'rx_throughput_kbps', 'avg_e2e_delay_ms', 'true_loss_rate'
]

# Columns that are shared for the entire row/scene
shared_metrics = ['scene', 'altitude_m']

all_dataframes = []

# 2. Process each CSV file
csv_files = sorted(glob.glob(os.path.join(input_folder, "*.csv")))

print(f"Found {len(csv_files)} files. Processing...")

for file_path in csv_files:
    try:
        df = pd.read_csv(file_path)
        
        # Loop through UAV IDs 1 to 5
        for i in range(1, 6):
            prefix = f'uav{i}_'
            
            # Select shared columns + the specific columns for this UAV
            uav_cols = shared_metrics + [prefix + m for m in uav_metrics]
            
            # Extract data
            uav_subset = df[uav_cols].copy()
            
            # Rename columns to generic names (remove 'uav1_')
            uav_subset.columns = shared_metrics + uav_metrics
            
            # Add metadata
            uav_subset['uav_id'] = i
            uav_subset['source_file'] = os.path.basename(file_path)
            
            all_dataframes.append(uav_subset)
            
    except Exception as e:
        print(f"Error processing {file_path}: {e}")

# 3. Merge and Save
if all_dataframes:
    final_df = pd.concat(all_dataframes, ignore_index=True)
    
    # Organize columns: Metadata first, then metrics
    cols_order = ['scene', 'source_file', 'uav_id', 'altitude_m'] + uav_metrics
    final_df = final_df[cols_order]
    
    final_df.to_csv(output_file, index=False)
    print(f"Success! Final file saved as: {output_file}")
    print(f"Total rows (Scenes x 5): {len(final_df)}")
else:
    print("No CSV files found.")