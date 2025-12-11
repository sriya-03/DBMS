import json
import sys
from pathlib import Path

def format_results_for_slides(json_file):
    """Extract and format all results for presentation slides"""

    with open(json_file, 'r') as f:
        results = json.load(f)
    
    print("=" * 80)
    print("BENCHMARK RESULTS - READY FOR YOUR SLIDES")
    print("=" * 80)
    print()
    
    print("=" * 80)
    print("SLIDE 7: QUERY PERFORMANCE")
    print("=" * 80)
    print()
    print("Copy this table into your slide:")
    print()
    print("| Configuration      | Avg Latency (ms) | P95 (ms) | P99 (ms) | Speedup  |")
    print("|--------------------|------------------|----------|----------|----------|")
    
    seq_result = next((r for r in results if r['index_type'] == 'none'), None)
    baseline_latency = seq_result['avg_latency_ms'] if seq_result else None
    
    for result in results:
        name = result['config_name']
        avg = result['avg_latency_ms']
        p95 = result['p95_latency_ms']
        p99 = result['p99_latency_ms']
        
        if baseline_latency and result['index_type'] != 'none':
            speedup = baseline_latency / avg
            speedup_str = f"{speedup:.1f}x"
        else:
            speedup_str = "1.0x"
        
        print(f"| {name:18} | {avg:16.1f} | {p95:8.1f} | {p99:8.1f} | {speedup_str:8} |")
    
    print()
    print("Key talking points for Slide 7:")
    print("-" * 80)
    
    if seq_result:
        print(f"• Sequential scan baseline: {seq_result['avg_latency_ms']:.1f}ms")
    
    hnsw_results = [r for r in results if 'HNSW' in r['config_name']]
    if hnsw_results:
        best_hnsw = min(hnsw_results, key=lambda x: x['avg_latency_ms'])
        if baseline_latency:
            speedup = baseline_latency / best_hnsw['avg_latency_ms']
            print(f"• Best HNSW: {best_hnsw['config_name']} at {best_hnsw['avg_latency_ms']:.1f}ms ({speedup:.1f}x speedup)")
    
    ivf_results = [r for r in results if 'IVFFlat' in r['config_name'] or 'IVF' in r['config_name']]
    if ivf_results:
        best_ivf = min(ivf_results, key=lambda x: x['avg_latency_ms'])
        if baseline_latency:
            speedup = baseline_latency / best_ivf['avg_latency_ms']
            print(f"• Best IVFFlat: {best_ivf['config_name']} at {best_ivf['avg_latency_ms']:.1f}ms ({speedup:.1f}x speedup)")
    
    if hnsw_results and ivf_results:
        best_hnsw = min(hnsw_results, key=lambda x: x['avg_latency_ms'])
        best_ivf = min(ivf_results, key=lambda x: x['avg_latency_ms'])
        ratio = best_ivf['avg_latency_ms'] / best_hnsw['avg_latency_ms']
        print(f"• HNSW vs IVFFlat: {ratio:.1f}x faster")
    
    print()

    print("=" * 80)
    print("SLIDE 8: SEARCH ACCURACY")
    print("=" * 80)
    print()
    print("Copy this table into your slide:")
    print()
    print("| Configuration      | Recall@10 | Meets Target (≥0.95)? |")
    print("|--------------------|-----------|------------------------|")
    
    for result in results:
        name = result['config_name']
        recall = result.get('recall_at_10')
        
        if recall is not None:
            meets_target = "✓ Yes" if recall >= 0.95 else "✗ No"
            print(f"| {name:18} | {recall:9.3f} | {meets_target:22} |")
        else:
            print(f"| {name:18} | {'N/A':9} | {'(Ground truth)':22} |")
    
    print()
    print("Key talking points for Slide 8:")
    print("-" * 80)
    
    recall_results = [r for r in results if r.get('recall_at_10') is not None]
    if recall_results:
        avg_recall = sum(r['recall_at_10'] for r in recall_results) / len(recall_results)
        min_recall = min(r['recall_at_10'] for r in recall_results)
        max_recall = max(r['recall_at_10'] for r in recall_results)
        
        print(f"• Average recall across all indexes: {avg_recall:.3f}")
        print(f"• Recall range: {min_recall:.3f} to {max_recall:.3f}")
        
        high_recall = [r for r in recall_results if r['recall_at_10'] >= 0.95]
        print(f"• {len(high_recall)}/{len(recall_results)} configurations achieved ≥0.95 recall")
    
    print()
    
    print("=" * 80)
    print("SLIDE 9: RESOURCE CONSUMPTION")
    print("=" * 80)
    print()
    print("Copy this table into your slide:")
    print()
    print("| Configuration      | Build Time (s) | Index Size    |")
    print("|--------------------|----------------|---------------|")
    
    for result in results:
        name = result['config_name']
        build_time = result.get('index_build_time_s', 0)
        index_size = result.get('index_size', 'N/A')
        
        if build_time > 0:
            print(f"| {name:18} | {build_time:14.1f} | {str(index_size):13} |")
        else:
            print(f"| {name:18} | {'N/A':14} | {'N/A':13} |")
    
    print()
    print("Key talking points for Slide 9:")
    print("-" * 80)
    
    index_results = [r for r in results if r.get('index_build_time_s', 0) > 0]
    if len(index_results) >= 2:
        hnsw_build = [r for r in index_results if 'HNSW' in r['config_name']]
        ivf_build = [r for r in index_results if 'IVFFlat' in r['config_name'] or 'IVF' in r['config_name']]
        
        if hnsw_build and ivf_build:
            avg_hnsw_build = sum(r['index_build_time_s'] for r in hnsw_build) / len(hnsw_build)
            avg_ivf_build = sum(r['index_build_time_s'] for r in ivf_build) / len(ivf_build)
            ratio = avg_hnsw_build / avg_ivf_build
            print(f"• HNSW build time: {ratio:.1f}x longer than IVFFlat")
            print(f"• Average HNSW: {avg_hnsw_build:.1f}s vs IVFFlat: {avg_ivf_build:.1f}s")
    
    print()
    
    print("=" * 80)
    print("SLIDE 10: QUERY PLANNER ANALYSIS")
    print("=" * 80)
    print()
    print("Copy this table into your slide:")
    print()
    print("| Configuration      | Estimated Cost | Actual Cost | Error (%)  |")
    print("|--------------------|----------------|-------------|------------|")
    
    for result in results:
        name = result['config_name']
        est_cost = result.get('avg_estimated_cost')
        act_cost = result.get('avg_actual_cost')
        error = result.get('cost_estimation_error')
        
        if est_cost is not None and act_cost is not None and error is not None:
            print(f"| {name:18} | {est_cost:14.1f} | {act_cost:11.1f} | {error:10.1f} |")
    
    print()
    print("Key talking points for Slide 10:")
    print("-" * 80)
    
    error_results = [r for r in results if r.get('cost_estimation_error') is not None]
    if error_results:
        avg_error = sum(r['cost_estimation_error'] for r in error_results) / len(error_results)
        print(f"• Average cost estimation error: {avg_error:.1f}%")
        
        seq_error = next((r['cost_estimation_error'] for r in error_results if r['index_type'] == 'none'), None)
        if seq_error is not None:
            print(f"• Sequential scan error: {seq_error:.1f}% (most accurate)")
        
        index_errors = [r for r in error_results if r['index_type'] != 'none']
        if index_errors:
            avg_index_error = sum(r['cost_estimation_error'] for r in index_errors) / len(index_errors)
            print(f"• Average ANN index error: {avg_index_error:.1f}%")
            print(f"• Query planner consistently {'underestimates' if avg_index_error > 0 else 'overestimates'} ANN costs")
    
    print()
    
    print("=" * 80)
    print("BONUS: HYPOTHESIS VALIDATION (FOR SLIDE 11)")
    print("=" * 80)
    print()
    
    if hnsw_results and ivf_results and baseline_latency:
        best_hnsw = min(hnsw_results, key=lambda x: x['avg_latency_ms'])
        best_ivf = min(ivf_results, key=lambda x: x['avg_latency_ms'])
        
        speedup_vs_ivf = best_ivf['avg_latency_ms'] / best_hnsw['avg_latency_ms']
        print(f"Performance Prediction (10-50x faster than IVFFlat):")
        print(f"  Actual: {speedup_vs_ivf:.1f}x faster")
        print(f"  Status: {'✓ SUPPORTED' if 10 <= speedup_vs_ivf <= 50 else '✗ NOT IN RANGE'}")
        print()
    
    recall_results = [r for r in results if r.get('recall_at_10') is not None and r['index_type'] != 'none']
    if recall_results:
        all_high_recall = all(r['recall_at_10'] >= 0.95 for r in recall_results)
        avg_recall = sum(r['recall_at_10'] for r in recall_results) / len(recall_results)
        print(f"Accuracy Prediction (Recall ≥ 0.95):")
        print(f"  Actual: {avg_recall:.3f} average recall")
        print(f"  Status: {'✓ SUPPORTED' if all_high_recall else '✗ SOME BELOW TARGET'}")
        print()
    
    if error_results:
        index_errors = [r for r in error_results if r['index_type'] != 'none']
        if index_errors:
            avg_error = sum(r['cost_estimation_error'] for r in index_errors) / len(index_errors)
            print(f"Cost Estimation Prediction (20-40% underestimation):")
            print(f"  Actual: {avg_error:.1f}% error")
            print(f"  Status: {'✓ SUPPORTED' if 20 <= avg_error <= 40 else '✗ OUTSIDE RANGE'}")
    
    print()
    print("=" * 80)
    print("ALL RESULTS EXTRACTED!")
    print("=" * 80)
    print()
    print("Next steps:")
    print("1. Copy the tables above into your PowerPoint slides 7-10")
    print("2. Insert the PNG graphs from your benchmark_visualization file")
    print("3. Use the 'Key talking points' as your speaking notes")
    print()


def main():
    """Main function to find and process JSON file"""
    
    json_files = list(Path('.').glob('benchmark_results_*.json'))
    
    if not json_files:
        print("ERROR: No benchmark results JSON files found!")
        print()
        print("Looking for files matching: benchmark_results_*.json")
        print("Current directory:", Path.cwd())
        print()
        print("Make sure you:")
        print("1. Ran the benchmark script (vector_benchmark.py)")
        print("2. Are in the same directory as the JSON file")
        print()
        return

    json_file = max(json_files, key=lambda p: p.stat().st_mtime)
    
    print(f"\nFound benchmark results: {json_file.name}")
    print(f"Processing...\n")
    
    format_results_for_slides(json_file)


if __name__ == "__main__":
    main()