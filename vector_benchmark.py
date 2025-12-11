#!/usr/bin/env python
# coding: utf-8

# In[4]:


import psycopg2
import numpy as np
import time
import json
from typing import List, Dict, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import pandas as pd

class VectorBenchmark:
    def __init__(self, db_config: Dict[str, str]):
        """Initialize database connection and configuration"""
        self.db_config = db_config
        self.conn = None
        self.results = []
        
    def connect(self):
        """Connect to PostgreSQL database"""
        try:
            self.conn = psycopg2.connect(**self.db_config)
            self.conn.autocommit = False
            print("✓ Connected to PostgreSQL")
        except Exception as e:
            print(f"✗ Connection failed: {e}")
            raise
    
    def setup_database(self):
        """Create extension and base table"""
        cursor = self.conn.cursor()
        try:
            # Enable pgvector extension
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            self.conn.commit()
            print("✓ pgvector extension enabled")
            
            # Drop existing table if exists
            cursor.execute("DROP TABLE IF EXISTS embeddings CASCADE;")
            
            # Create base table
            cursor.execute("""
                CREATE TABLE embeddings (
                    id SERIAL PRIMARY KEY,
                    embedding vector(384),
                    category TEXT,
                    created_at TIMESTAMP DEFAULT NOW()
                );
            """)
            self.conn.commit()
            print("✓ Base table created")
            
        except Exception as e:
            self.conn.rollback()
            print(f"✗ Setup failed: {e}")
            raise
        finally:
            cursor.close()
    
    def generate_embeddings(self, num_vectors: int = 50000, dimensions: int = 384):
        """Generate synthetic embeddings with realistic distribution"""
        print(f"\nGenerating {num_vectors} vectors with {dimensions} dimensions...")
        
        # Generate embeddings with multiple clusters (simulating real-world data)
        num_clusters = 10
        vectors_per_cluster = num_vectors // num_clusters
        
        embeddings = []
        categories = []
        
        for cluster_id in range(num_clusters):
            # Create cluster center
            center = np.random.randn(dimensions).astype(np.float32)
            center = center / np.linalg.norm(center)  # Normalize
            
            # Generate vectors around cluster center
            cluster_vectors = []
            for _ in range(vectors_per_cluster):
                # Add noise to create cluster
                noise = np.random.randn(dimensions).astype(np.float32) * 0.3
                vector = center + noise
                vector = vector / np.linalg.norm(vector)  # Normalize
                cluster_vectors.append(vector)
            
            embeddings.extend(cluster_vectors)
            categories.extend([f"cluster_{cluster_id}"] * vectors_per_cluster)
        
        # Insert in batches
        cursor = self.conn.cursor()
        batch_size = 1000
        
        for i in range(0, len(embeddings), batch_size):
            batch_embeddings = embeddings[i:i+batch_size]
            batch_categories = categories[i:i+batch_size]
            
            values = []
            for emb, cat in zip(batch_embeddings, batch_categories):
                emb_str = "[" + ",".join(map(str, emb)) + "]"
                values.append(f"('{emb_str}'::vector, '{cat}')")
            
            query = f"INSERT INTO embeddings (embedding, category) VALUES {','.join(values)};"
            cursor.execute(query)
            
            if (i + batch_size) % 10000 == 0:
                print(f"  Inserted {i + batch_size}/{len(embeddings)} vectors")
        
        self.conn.commit()
        cursor.close()
        print(f"✓ Inserted {len(embeddings)} vectors")
        
        return embeddings[:100]  # Return first 100 as query vectors
    
    def create_index(self, index_type: str, params: Dict = None):
        """Create vector index with specified type and parameters"""
        cursor = self.conn.cursor()
        index_name = f"idx_{index_type}_{int(time.time())}"
        
        try:
            print(f"\nCreating {index_type} index...")
            start_time = time.time()
            
            if index_type == "hnsw":
                m = params.get('m', 16) if params else 16
                ef_construction = params.get('ef_construction', 64) if params else 64
                cursor.execute(f"""
                    CREATE INDEX {index_name} ON embeddings 
                    USING hnsw (embedding vector_cosine_ops)
                    WITH (m = {m}, ef_construction = {ef_construction});
                """)
            
            elif index_type == "ivfflat":
                lists = params.get('lists', 100) if params else 100
                cursor.execute(f"""
                    CREATE INDEX {index_name} ON embeddings 
                    USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = {lists});
                """)
            
            else:
                raise ValueError(f"Unknown index type: {index_type}")
            
            self.conn.commit()
            build_time = time.time() - start_time
            
            # Get index size
            cursor.execute(f"""
                SELECT pg_size_pretty(pg_relation_size('{index_name}'));
            """)
            index_size = cursor.fetchone()[0]
            
            print(f"✓ Index created in {build_time:.2f}s, size: {index_size}")
            
            return index_name, build_time, index_size
            
        except Exception as e:
            self.conn.rollback()
            print(f"✗ Index creation failed: {e}")
            raise
        finally:
            cursor.close()
    
    def run_queries(self, query_vectors: List, k: int = 10, 
                   index_name: str = None, index_type: str = "none") -> Dict:
        """Run benchmark queries and collect metrics"""
        cursor = self.conn.cursor()
        
        # Set search parameters for IVFFlat
        if index_type == "ivfflat":
            cursor.execute("SET ivfflat.probes = 10;")
        
        # Set search parameters for HNSW
        if index_type == "hnsw":
            cursor.execute("SET hnsw.ef_search = 300;")
        
        latencies = []
        estimated_costs = []
        actual_costs = []
        
        num_queries = min(50, len(query_vectors))  # Test with 50 queries
        
        print(f"\nRunning {num_queries} queries with {index_type} index...")
        
        for i, query_vec in enumerate(query_vectors[:num_queries]):
            query_str = "[" + ",".join(map(str, query_vec)) + "]"
            
            # Run EXPLAIN ANALYZE
            explain_query = f"""
                EXPLAIN (ANALYZE, FORMAT JSON)
                SELECT id, embedding <=> '{query_str}'::vector AS distance
                FROM embeddings
                ORDER BY embedding <=> '{query_str}'::vector
                LIMIT {k};
            """
            
            cursor.execute(explain_query)
            explain_result = cursor.fetchone()[0][0]
            
            # Extract metrics
            plan = explain_result['Plan']
            estimated_cost = plan['Total Cost']
            actual_time = plan['Actual Total Time']
            
            latencies.append(actual_time)
            estimated_costs.append(estimated_cost)
            actual_costs.append(actual_time)
            
            if (i + 1) % 10 == 0:
                print(f"  Completed {i + 1}/{num_queries} queries")
        
        cursor.close()
        
        # Calculate statistics
        results = {
            'index_type': index_type,
            'index_name': index_name,
            'num_queries': num_queries,
            'k': k,
            'avg_latency_ms': np.mean(latencies),
            'p50_latency_ms': np.percentile(latencies, 50),
            'p95_latency_ms': np.percentile(latencies, 95),
            'p99_latency_ms': np.percentile(latencies, 99),
            'avg_estimated_cost': np.mean(estimated_costs),
            'avg_actual_cost': np.mean(actual_costs),
            'cost_estimation_error': (np.mean(actual_costs) - np.mean(estimated_costs)) / np.mean(estimated_costs) * 100,
            'timestamp': datetime.now().isoformat()
        }
        
        print(f"✓ Avg latency: {results['avg_latency_ms']:.2f}ms, "
              f"P95: {results['p95_latency_ms']:.2f}ms")
        
        return results
    
    def calculate_recall(self, query_vectors: List, k: int = 10,
                        index_name: str = None, ground_truth_results: List = None) -> float:
        """Calculate recall@k for the index"""
        cursor = self.conn.cursor()
        
        if ground_truth_results is None:
            print("Ground truth not provided, skipping recall calculation")
            return None
        
        matches = 0
        total = 0
        
        for query_vec, ground_truth in zip(query_vectors[:50], ground_truth_results[:50]):
            query_str = "[" + ",".join(map(str, query_vec)) + "]"
            
            cursor.execute(f"""
                SELECT id
                FROM embeddings
                ORDER BY embedding <=> '{query_str}'::vector
                LIMIT {k};
            """)
            
            results = [row[0] for row in cursor.fetchall()]
            ground_truth_ids = [row[0] for row in ground_truth]
            
            # Calculate overlap
            matches += len(set(results) & set(ground_truth_ids))
            total += k
        
        cursor.close()
        recall = matches / total if total > 0 else 0
        print(f"✓ Recall@{k}: {recall:.4f}")
        
        return recall
    
    def get_ground_truth(self, query_vectors: List, k: int = 10) -> List:
        """Get ground truth results using sequential scan"""
        cursor = self.conn.cursor()
        ground_truth = []
        
        print("\nGenerating ground truth (sequential scan)...")
        
        # Disable all indexes temporarily
        cursor.execute("SET enable_indexscan = off;")
        cursor.execute("SET enable_bitmapscan = off;")
        
        for query_vec in query_vectors[:50]:
            query_str = "[" + ",".join(map(str, query_vec)) + "]"
            
            cursor.execute(f"""
                SELECT id, embedding <=> '{query_str}'::vector AS distance
                FROM embeddings
                ORDER BY distance
                LIMIT {k};
            """)
            
            ground_truth.append(cursor.fetchall())
        
        # Re-enable indexes
        cursor.execute("SET enable_indexscan = on;")
        cursor.execute("SET enable_bitmapscan = on;")
        
        cursor.close()
        print("✓ Ground truth generated")
        
        return ground_truth
    
    def run_full_benchmark(self):
        """Run complete benchmark suite"""
        print("=" * 70)
        print("PostgreSQL Vector Index Benchmark Suite")
        print("=" * 70)
        
        # Setup
        self.connect()
        self.setup_database()
        
        # Generate data
        query_vectors = self.generate_embeddings(num_vectors=50000, dimensions=384)
        
        # Get ground truth for recall calculation
        ground_truth = self.get_ground_truth(query_vectors, k=10)
        
        # Test configurations
        configs = [
            {'type': 'none', 'params': None, 'name': 'Sequential Scan'},
            {'type': 'hnsw', 'params': {'m': 16, 'ef_construction': 64}, 'name': 'HNSW (m=16)'},
            {'type': 'hnsw', 'params': {'m': 32, 'ef_construction': 128}, 'name': 'HNSW (m=32)'},
            {'type': 'ivfflat', 'params': {'lists': 100}, 'name': 'IVFFlat (lists=100)'},
            {'type': 'ivfflat', 'params': {'lists': 200}, 'name': 'IVFFlat (lists=200)'},
        ]
        
        all_results = []
        
        for config in configs:
            print("\n" + "=" * 70)
            print(f"Testing: {config['name']}")
            print("=" * 70)
            
            index_name = None
            build_time = 0
            index_size = "N/A"
            
            # Create index if not sequential scan
            if config['type'] != 'none':
                index_name, build_time, index_size = self.create_index(
                    config['type'], 
                    config['params']
                )
            
            # Run queries
            results = self.run_queries(
                query_vectors, 
                k=10, 
                index_name=index_name,
                index_type=config['type']
            )
            
            # Calculate recall
            recall = self.calculate_recall(
                query_vectors, 
                k=10,
                index_name=index_name,
                ground_truth_results=ground_truth
            )
            
            # Add additional metrics
            results['config_name'] = config['name']
            results['index_build_time_s'] = build_time
            results['index_size'] = index_size
            results['recall_at_10'] = recall
            results['params'] = config['params']
            
            all_results.append(results)
            
            # Clean up index
            if index_name:
                cursor = self.conn.cursor()
                cursor.execute(f"DROP INDEX IF EXISTS {index_name};")
                self.conn.commit()
                cursor.close()
        
        self.results = all_results
        
        # Save results
        self.save_results()
        self.create_visualizations()
        
        print("\n" + "=" * 70)
        print("Benchmark Complete!")
        print("=" * 70)
    
    def save_results(self):
        """Save results to JSON file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"benchmark_results_{timestamp}.json"
        
        with open(filename, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\n✓ Results saved to {filename}")
    
    def create_visualizations(self):
        """Create publication-quality visualizations"""
        if not self.results:
            print("No results to visualize")
            return
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (14, 10)
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('PostgreSQL Vector Index Performance Analysis', fontsize=16, fontweight='bold')
        
        # Prepare data
        df = pd.DataFrame(self.results)
        
        # 1. Average Latency Comparison
        ax1 = axes[0, 0]
        bars = ax1.bar(df['config_name'], df['avg_latency_ms'], color='steelblue', alpha=0.8)
        ax1.set_ylabel('Latency (ms)', fontweight='bold')
        ax1.set_title('Average Query Latency', fontweight='bold')
        ax1.tick_params(axis='x', rotation=45)
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}ms', ha='center', va='bottom', fontsize=9)
        
        # 2. P95 and P99 Latency
        ax2 = axes[0, 1]
        x = np.arange(len(df))
        width = 0.35
        ax2.bar(x - width/2, df['p95_latency_ms'], width, label='P95', color='orange', alpha=0.8)
        ax2.bar(x + width/2, df['p99_latency_ms'], width, label='P99', color='red', alpha=0.8)
        ax2.set_ylabel('Latency (ms)', fontweight='bold')
        ax2.set_title('Tail Latency (P95 & P99)', fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(df['config_name'], rotation=45, ha='right')
        ax2.legend()
        
        # 3. Recall @ 10
        ax3 = axes[0, 2]
        recall_data = df[df['recall_at_10'].notna()]
        bars = ax3.bar(recall_data['config_name'], recall_data['recall_at_10'], 
                      color='green', alpha=0.8)
        ax3.set_ylabel('Recall@10', fontweight='bold')
        ax3.set_title('Search Accuracy (Recall@10)', fontweight='bold')
        ax3.tick_params(axis='x', rotation=45)
        ax3.set_ylim([0.8, 1.0])
        ax3.axhline(y=0.95, color='r', linestyle='--', label='Target (0.95)')
        ax3.legend()
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 4. Cost Estimation Error
        ax4 = axes[1, 0]
        bars = ax4.bar(df['config_name'], df['cost_estimation_error'], 
                      color='coral', alpha=0.8)
        ax4.set_ylabel('Estimation Error (%)', fontweight='bold')
        ax4.set_title('Query Planner Cost Estimation Error', fontweight='bold')
        ax4.tick_params(axis='x', rotation=45)
        ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%', ha='center', va='bottom' if height > 0 else 'top', 
                    fontsize=9)
        
        # 5. Index Build Time
        ax5 = axes[1, 1]
        build_data = df[df['index_build_time_s'] > 0]
        bars = ax5.bar(build_data['config_name'], build_data['index_build_time_s'], 
                      color='purple', alpha=0.8)
        ax5.set_ylabel('Build Time (seconds)', fontweight='bold')
        ax5.set_title('Index Build Time', fontweight='bold')
        ax5.tick_params(axis='x', rotation=45)
        for bar in bars:
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}s', ha='center', va='bottom', fontsize=9)
        
        # 6. Latency vs Recall Tradeoff
        ax6 = axes[1, 2]
        scatter_data = df[df['recall_at_10'].notna()]
        scatter = ax6.scatter(scatter_data['avg_latency_ms'], 
                             scatter_data['recall_at_10'],
                             s=200, alpha=0.6, c=range(len(scatter_data)), 
                             cmap='viridis')
        for idx, row in scatter_data.iterrows():
            ax6.annotate(row['config_name'], 
                        (row['avg_latency_ms'], row['recall_at_10']),
                        fontsize=8, ha='right')
        ax6.set_xlabel('Average Latency (ms)', fontweight='bold')
        ax6.set_ylabel('Recall@10', fontweight='bold')
        ax6.set_title('Latency vs Accuracy Tradeoff', fontweight='bold')
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"benchmark_visualization_{timestamp}.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✓ Visualizations saved to {filename}")
        plt.show()
    
    def close(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()
            print("\n✓ Database connection closed")


def main():
    """Main execution function"""
    
    # Database configuration
    db_config = {
        'dbname': 'vector_benchmark',
        'user': 'sriya',
        'password': '',  
        'host': 'localhost',
        'port': '5432'
    }
    
    print("""
    ╔════════════════════════════════════════════════════════════════╗
    ║     PostgreSQL Vector Index Benchmark Suite                   ║
    ║     Author: Sriya K (907371896)                               ║
    ║     Project: Vector Indexing Techniques for ANN Search        ║
    ╚════════════════════════════════════════════════════════════════╝
    
    BEFORE RUNNING:
    1. Install PostgreSQL with pgvector extension
    2. Create database: CREATE DATABASE vector_benchmark;
    3. Update db_config with your credentials
    4. Install Python dependencies: pip install psycopg2 numpy matplotlib seaborn pandas
    
    Press Ctrl+C to cancel...
    """)
    
    time.sleep(3)
    
    # Run benchmark
    benchmark = VectorBenchmark(db_config)
    
    try:
        benchmark.run_full_benchmark()
    except KeyboardInterrupt:
        print("\n\nBenchmark interrupted by user")
    except Exception as e:
        print(f"\n\nError during benchmark: {e}")
        import traceback
        traceback.print_exc()
    finally:
        benchmark.close()


if __name__ == "__main__":
    main()


# In[ ]:




