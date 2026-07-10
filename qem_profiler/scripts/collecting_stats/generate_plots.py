#!/usr/bin/env python3
"""
Script to generate plots from IBM QPU statistics CSV files.
Generates plots for pending jobs and various error metrics over time.
"""

import pandas as pd
import matplotlib.pyplot as plt
import glob
from datetime import datetime
import os

# Set style for better-looking plots
plt.style.use('seaborn-v0_8-darkgrid')

def load_all_csv_files(pattern='ibm_qpu_stats_*.csv'):
    """Load all CSV files matching the pattern and combine them."""
    all_files = sorted(glob.glob(pattern))
    
    if not all_files:
        raise FileNotFoundError(f"No CSV files found matching pattern: {pattern}")
    
    print(f"Found {len(all_files)} CSV files")
    
    # Read and combine all CSV files
    dfs = []
    for file in all_files:
        df = pd.read_csv(file)
        dfs.append(df)
    
    combined_df = pd.concat(dfs, ignore_index=True)
    
    # Convert collected_at to datetime
    combined_df['collected_at'] = pd.to_datetime(combined_df['collected_at'])
    
    # Sort by time
    combined_df = combined_df.sort_values('collected_at')
    
    print(f"Total records loaded: {len(combined_df)}")
    print(f"QPUs found: {combined_df['name'].unique()}")
    
    return combined_df

def create_plot(df, metric, title, ylabel, filename):
    """Create a time series plot for a specific metric across all QPUs."""
    plt.figure(figsize=(14, 8))
    
    # Get unique QPUs
    qpus = df['name'].unique()
    
    # Plot each QPU as a separate line
    for qpu in qpus:
        qpu_data = df[df['name'] == qpu].copy()
        # Remove NaN values for this metric
        qpu_data = qpu_data.dropna(subset=[metric])
        
        if len(qpu_data) > 0:
            plt.plot(qpu_data['collected_at'], qpu_data[metric], 
                    marker='o', linestyle='-', label=qpu, alpha=0.7, markersize=4)
    
    plt.xlabel('Time', fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Saved: {filename}")
    plt.close()

def create_pending_jobs_plot(df, filename='pending_jobs.png'):
    """Create a plot for pending jobs across all QPUs."""
    plt.figure(figsize=(14, 8))
    
    # Get unique QPUs
    qpus = df['name'].unique()
    
    # Plot each QPU as a separate line
    for qpu in qpus:
        qpu_data = df[df['name'] == qpu].copy()
        # Remove NaN values for pending_jobs
        qpu_data = qpu_data.dropna(subset=['pending_jobs'])
        
        if len(qpu_data) > 0:
            plt.plot(qpu_data['collected_at'], qpu_data['pending_jobs'], 
                    marker='o', linestyle='-', label=qpu, alpha=0.7, markersize=4)
    
    plt.xlabel('Time', fontsize=12)
    plt.ylabel('Number of Pending Jobs', fontsize=12)
    plt.title('Pending Jobs Over Time by QPU', fontsize=14, fontweight='bold')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Saved: {filename}")
    plt.close()

def main():
    """Main function to generate all plots."""
    print("=" * 60)
    print("IBM QPU Statistics Plot Generator")
    print("=" * 60)
    
    # Create output directory for plots
    output_dir = 'plots'
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nOutput directory: {output_dir}/")
    
    # Load all CSV data
    print("\nLoading CSV files...")
    df = load_all_csv_files()
    
    print(f"\nTime range: {df['collected_at'].min()} to {df['collected_at'].max()}")
    
    # Generate all plots
    print("\nGenerating plots...")
    print("-" * 60)
    
    # 1. Pending jobs plot
    create_pending_jobs_plot(df, f'{output_dir}/pending_jobs.png')
    
    # 2. 2q_error plots
    create_plot(df, '2q_error_median', 
                '2-Qubit Error Median Over Time by QPU',
                '2Q Error Median',
                f'{output_dir}/2q_error_median.png')
    
    create_plot(df, '2q_error_mean',
                '2-Qubit Error Mean Over Time by QPU',
                '2Q Error Mean',
                f'{output_dir}/2q_error_mean.png')
    
    create_plot(df, '2q_error_std',
                '2-Qubit Error Standard Deviation Over Time by QPU',
                '2Q Error Std Dev',
                f'{output_dir}/2q_error_std.png')
    
    # 3. readout_error plots
    create_plot(df, 'readout_error_median',
                'Readout Error Median Over Time by QPU',
                'Readout Error Median',
                f'{output_dir}/readout_error_median.png')
    
    create_plot(df, 'readout_error_mean',
                'Readout Error Mean Over Time by QPU',
                'Readout Error Mean',
                f'{output_dir}/readout_error_mean.png')
    
    create_plot(df, 'readout_error_std',
                'Readout Error Standard Deviation Over Time by QPU',
                'Readout Error Std Dev',
                f'{output_dir}/readout_error_std.png')
    
    # 4. id_error plots
    create_plot(df, 'id_error_median',
                'Identity Error Median Over Time by QPU',
                'ID Error Median',
                f'{output_dir}/id_error_median.png')
    
    create_plot(df, 'id_error_mean',
                'Identity Error Mean Over Time by QPU',
                'ID Error Mean',
                f'{output_dir}/id_error_mean.png')
    
    create_plot(df, 'id_error_std',
                'Identity Error Standard Deviation Over Time by QPU',
                'ID Error Std Dev',
                f'{output_dir}/id_error_std.png')
    
    print("-" * 60)
    print(f"\n✓ All plots generated successfully in '{output_dir}/' directory!")
    print("=" * 60)

if __name__ == '__main__':
    main()