#!/usr/bin/env python3
"""
IBM Quantum Platform QPU Statistics Collector

This script collects statistics for all IBM QPUs including:
- Pending jobs (queue size)
- 2Q error (median, mean, std dev, percentiles: 25th, 75th, 90th, 95th, 99th)
- Readout error (median, mean, std dev, percentiles: 25th, 75th, 90th, 95th, 99th)
- ID error (median, mean, std dev, percentiles: 25th, 75th, 90th, 95th, 99th)

Can be run as a cron job to collect stats periodically.

Usage:
    python collect_ibm_qpu_stats.py [--output OUTPUT_DIR] [--apikey APIKEY_FILE]

Example cron job (every 5 minutes):
    */5 * * * * /usr/bin/python3 /path/to/collect_ibm_qpu_stats.py --output /path/to/output
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional

import numpy as np
import pandas as pd
import requests
from qiskit_ibm_runtime import QiskitRuntimeService

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# List of all known IBM Quantum backends
ALL_QPU_NAMES = [
    # Open plan backends (us-east)
    'ibm_kingston', 'ibm_fez', 'ibm_marrakesh',
    # Premium backends (us-east)
    'ibm_boston', 'ibm_pittsburgh', 'ibm_miami',
    # Premium backends (eu-de)
    'ibm_aachen', 'ibm_berlin'
]


def calculate_statistics(values: List[float]) -> Dict[str, Optional[float]]:
    """Calculate median, mean, standard deviation, and percentiles for a list of values."""
    if not values:
        return {
            'median': None,
            'mean': None,
            'std': None,
            'p25': None,
            'p75': None,
            'p90': None,
            'p95': None,
            'p99': None
        }
    
    values_array = np.array(values)
    return {
        'median': float(np.median(values_array)),
        'mean': float(np.mean(values_array)),
        'std': float(np.std(values_array)),
        'p25': float(np.percentile(values_array, 25)),
        'p75': float(np.percentile(values_array, 75)),
        'p90': float(np.percentile(values_array, 90)),
        'p95': float(np.percentile(values_array, 95)),
        'p99': float(np.percentile(values_array, 99))
    }


def fetch_public_properties(backend_name: str) -> Optional[Dict]:
    """Fetch backend properties from IBM's public API."""
    # EU backends (eu-de region) use a different subdomain
    eu_backends = ['ibm_aachen', 'ibm_berlin']
    
    if backend_name in eu_backends:
        base_url = "https://eu-de.quantum.cloud.ibm.com"
    else:
        base_url = "https://quantum.cloud.ibm.com"
    
    try:
        url = f"{base_url}/api/v1/public/backends/{backend_name}/properties"
        response = requests.get(url, timeout=10)
        
        if response.status_code == 200:
            return response.json()
        else:
            return None
    except Exception as e:
        logger.warning(f"Error fetching properties for {backend_name}: {e}")
        return None


def extract_2q_gate_errors(properties: Dict) -> List[float]:
    """Extract all 2-qubit gate errors from properties."""
    errors = []
    if not properties or 'gates' not in properties:
        return errors
    
    for gate in properties['gates']:
        # Check if it's a 2-qubit gate
        if len(gate.get('qubits', [])) == 2:
            for param in gate.get('parameters', []):
                if param.get('name') == 'gate_error':
                    errors.append(param.get('value', 0))
                    break
    
    return errors


def extract_readout_errors(properties: Dict) -> List[float]:
    """Extract all readout errors from properties."""
    errors = []
    if not properties or 'qubits' not in properties:
        return errors
    
    for qubit in properties['qubits']:
        for param in qubit:
            if param.get('name') == 'readout_error':
                errors.append(param.get('value', 0))
                break
    
    return errors


def extract_id_gate_errors(properties: Dict) -> List[float]:
    """Extract all identity (ID) gate errors from properties."""
    errors = []
    if not properties or 'gates' not in properties:
        return errors
    
    for gate in properties['gates']:
        if gate.get('gate') == 'id' and len(gate.get('qubits', [])) == 1:
            for param in gate.get('parameters', []):
                if param.get('name') == 'gate_error':
                    errors.append(param.get('value', 0))
                    break
    
    return errors


def get_pending_jobs_for_backend(backend_name: str, accessible_backends: List) -> Optional[int]:
    """Get pending jobs for accessible backends only."""
    for backend in accessible_backends:
        if backend.name == backend_name:
            try:
                status = backend.status()
                return status.pending_jobs
            except:
                return None
    return None


def collect_qpu_stats(backend_name: str, accessible_backends: List) -> Optional[Dict[str, Any]]:
    """Collect all statistics for a single QPU using public API."""
    # Determine region based on backend name
    eu_backends = ['ibm_aachen', 'ibm_berlin']
    region = 'eu-de' if backend_name in eu_backends else 'us-east'
    
    # Fetch properties from public API
    properties = fetch_public_properties(backend_name)
    
    if not properties:
        return None
    
    stats = {
        'name': backend_name,
        'region': region,
    }
    
    # Try to get pending jobs (only works for accessible backends)
    stats['pending_jobs'] = get_pending_jobs_for_backend(backend_name, accessible_backends)
    
    # Extract error statistics
    two_q_errors = extract_2q_gate_errors(properties)
    readout_errors = extract_readout_errors(properties)
    id_errors = extract_id_gate_errors(properties)
    
    # Calculate statistics for each error type
    two_q_stats = calculate_statistics(two_q_errors)
    readout_stats = calculate_statistics(readout_errors)
    id_stats = calculate_statistics(id_errors)
    
    # Add to stats dictionary
    stats['2q_error_median'] = two_q_stats['median']
    stats['2q_error_mean'] = two_q_stats['mean']
    stats['2q_error_std'] = two_q_stats['std']
    stats['2q_error_p25'] = two_q_stats['p25']
    stats['2q_error_p75'] = two_q_stats['p75']
    stats['2q_error_p90'] = two_q_stats['p90']
    stats['2q_error_p95'] = two_q_stats['p95']
    stats['2q_error_p99'] = two_q_stats['p99']
    
    stats['readout_error_median'] = readout_stats['median']
    stats['readout_error_mean'] = readout_stats['mean']
    stats['readout_error_std'] = readout_stats['std']
    stats['readout_error_p25'] = readout_stats['p25']
    stats['readout_error_p75'] = readout_stats['p75']
    stats['readout_error_p90'] = readout_stats['p90']
    stats['readout_error_p95'] = readout_stats['p95']
    stats['readout_error_p99'] = readout_stats['p99']
    
    stats['id_error_median'] = id_stats['median']
    stats['id_error_mean'] = id_stats['mean']
    stats['id_error_std'] = id_stats['std']
    stats['id_error_p25'] = id_stats['p25']
    stats['id_error_p75'] = id_stats['p75']
    stats['id_error_p90'] = id_stats['p90']
    stats['id_error_p95'] = id_stats['p95']
    stats['id_error_p99'] = id_stats['p99']
    
    # Add last update time and collection timestamp
    stats['last_update'] = properties.get('last_update_date', 'unknown')
    stats['collected_at'] = datetime.utcnow().isoformat() + 'Z'
    
    return stats


def main():
    parser = argparse.ArgumentParser(
        description='Collect IBM Quantum QPU statistics'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='/home/ayushb/data/cron_jobs/error_stats_pending_jobs/',
        help='Output directory for CSV file (default: current directory)'
    )
    parser.add_argument(
        '--apikey',
        type=str,
        default='/home/ayushb/Github/xlab/llqm/apikey.json',
        help='Path to apikey.json file (default: ../../apikey.json)'
    )
    parser.add_argument(
        '--filename',
        type=str,
        default=None,
        help='Output filename (default: ibm_qpu_stats_TIMESTAMP.csv)'
    )
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Suppress progress messages'
    )
    
    args = parser.parse_args()
    
    if args.quiet:
        logger.setLevel(logging.WARNING)
    
    # Load API key
    try:
        apikey_path = Path(args.apikey)
        with open(apikey_path, 'r') as f:
            data = json.load(f)
        token = data['apikey']
        logger.info("API Key loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load API key from {args.apikey}: {e}")
        sys.exit(1)
    
    # Initialize service for accessible backends
    try:
        service = QiskitRuntimeService(token=token)
        accessible_backends = service.backends(simulator=False)
        logger.info(f"Found {len(accessible_backends)} accessible backends")
    except Exception as e:
        logger.error(f"Failed to initialize QiskitRuntimeService: {e}")
        sys.exit(1)
    
    # Collect stats for all QPUs
    logger.info(f"Collecting statistics for {len(ALL_QPU_NAMES)} QPUs...")
    all_stats = []
    
    for backend_name in ALL_QPU_NAMES:
        logger.info(f"Processing {backend_name}...")
        try:
            stats = collect_qpu_stats(backend_name, accessible_backends)
            if stats:
                all_stats.append(stats)
                pending = stats['pending_jobs'] if stats['pending_jobs'] is not None else 'N/A (locked)'
                logger.info(f"  ✓ Success - Pending jobs: {pending}")
            else:
                logger.warning(f"  ✗ No data available for {backend_name}")
        except Exception as e:
            logger.error(f"  ✗ Error processing {backend_name}: {e}")
    
    if not all_stats:
        logger.error("No statistics collected. Exiting.")
        sys.exit(1)
    
    logger.info(f"Successfully collected data for {len(all_stats)} QPUs")
    
    # Create DataFrame
    df = pd.DataFrame(all_stats)
    
    # Reorder columns for better readability
    column_order = [
        'collected_at', 'name', 'region', 'pending_jobs',
        '2q_error_median', '2q_error_mean', '2q_error_std',
        '2q_error_p25', '2q_error_p75', '2q_error_p90', '2q_error_p95', '2q_error_p99',
        'readout_error_median', 'readout_error_mean', 'readout_error_std',
        'readout_error_p25', 'readout_error_p75', 'readout_error_p90', 'readout_error_p95', 'readout_error_p99',
        'id_error_median', 'id_error_mean', 'id_error_std',
        'id_error_p25', 'id_error_p75', 'id_error_p90', 'id_error_p95', 'id_error_p99',
        'last_update'
    ]
    
    df = df[column_order]
    
    # Generate output filename
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.filename:
        output_file = output_dir / args.filename
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = output_dir / f'ibm_qpu_stats_{timestamp}.csv'
    
    # Save to CSV
    df.to_csv(output_file, index=False)
    logger.info(f"Data exported to: {output_file}")
    
    # Print summary
    logger.info(f"\nSummary:")
    logger.info(f"  Total QPUs: {len(df)}")
    logger.info(f"  QPUs with pending jobs data: {df['pending_jobs'].notna().sum()}")
    logger.info(f"  Output file: {output_file}")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())