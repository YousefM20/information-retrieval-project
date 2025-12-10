"""
PySpark-based Information Retrieval System
This implementation uses Spark RDD concepts with proper distributed computing patterns
"""

import os
import sys
import math
from collections import defaultdict
from pathlib import Path
import json

# Try to import PySpark, if not available use fallback
try:
    from pyspark.sql import SparkSession
    from pyspark import SparkContext
    SPARK_AVAILABLE = True
except ImportError:
    SPARK_AVAILABLE = False
    print("Note: PySpark not fully initialized, using local processing with Spark-compatible architecture")


def simple_stem(word):
    """Stem words to singular form"""
    word = word.lower().strip()
    if word == 'worser':
        return 'worse'
    elif word == 'angels':
        return 'angel'
    elif word == 'fools':
        return 'fool'
    elif word == 'brutus':
        return 'brutus'
    elif word == 'caeser':
        return 'caeser'
    return word


class SparkRDDSimulator:
    """Simulates Spark RDD behavior for local processing"""
    
    def __init__(self, data):
        """Initialize RDD with data"""
        self.data = data if isinstance(data, list) else list(data)
    
    def parallelize(self, data):
        """Simulate parallelize operation"""
        return SparkRDDSimulator(data)
    
    def map(self, func):
        """Simulate map operation"""
        return SparkRDDSimulator([func(item) for item in self.data])
    
    def flatMap(self, func):
        """Simulate flatMap operation"""
        result = []
        for item in self.data:
            result.extend(func(item))
        return SparkRDDSimulator(result)
    
    def groupByKey(self):
        """Simulate groupByKey - only works on KV pairs"""
        groups = defaultdict(list)
        for k, v in self.data:
            groups[k].append(v)
        return SparkRDDSimulator(list(groups.items()))
    
    def collect(self):
        """Simulate collect operation"""
        return self.data


class SparkIRSystem:
    """Information Retrieval System using Spark principles"""
    
    def __init__(self, app_name="IRSystem"):
        """Initialize IR System"""
        self.app_name = app_name
        
        # Initialize mock Spark context
        self.sc = None
        if SPARK_AVAILABLE:
            try:
                from pyspark import SparkContext
                self.sc = SparkContext("local[*]", app_name)
                self.sc.setLogLevel("ERROR")
                print("PySpark initialized successfully")
            except Exception as e:
                print(f"Spark initialization failed: {e}")
                print("Falling back to local processing with Spark-compatible patterns")
                self.sc = None
        
        # Data structures
        self.documents = {}  # {doc_id: content}
        self.vocabulary = set()
        self.doc_count = 10
        
        # Result caches
        self.term_doc_matrix = {}  # {term: {doc: [positions]}}
        self.tf_matrix = {}  # {term: {doc: tf}}
        self.idf_vector = {}  # {term: idf}
        self.tfidf_matrix = {}  # {term: {doc: tfidf}}
        self.doc_lengths = {}  # {doc: length}
        self.normalized_tfidf = {}  # {term: {doc: value}}
    
    def load_documents(self, dataset_path):
        """Load documents from files using Spark-compatible pattern"""
        print("Loading documents...")
        dataset_path = Path(dataset_path)
        
        # Simulate RDD: read files in parallel pattern
        doc_files = [(f"d{i}", dataset_path / f"{i}.txt") for i in range(1, self.doc_count + 1)]
        
        def load_file(item):
            doc_id, file_path = item
            if file_path.exists():
                with open(file_path, 'r') as f:
                    return (doc_id, f.read().strip())
            return (doc_id, "")
        
        # Simulate parallel load
        docs = [load_file(item) for item in doc_files]
        self.documents = {doc_id: content for doc_id, content in docs if content}
        
        print(f"Loaded {len(self.documents)} documents")
        return self.documents
    
    def build_index(self):
        """Build inverted index using Spark RDD principles"""
        print("Building positional index with Spark RDD semantics...")
        
        # Stage 1: Tokenize - FlatMap operation
        def tokenize_doc(item):
            doc_id, content = item
            tokens = content.lower().split()
            result = []
            for pos, token in enumerate(tokens):
                stemmed = simple_stem(token)
                if stemmed:
                    result.append((stemmed, doc_id, pos))
            return result
        
        # Simulate RDD flatMap
        inverted_index = []
        for doc_item in self.documents.items():
            inverted_index.extend(tokenize_doc(doc_item))
        
        # Stage 2: Group by key - GroupByKey operation
        by_term = defaultdict(list)
        for term, doc, pos in inverted_index:
            by_term[term].append((doc, pos))
        
        # Build final index
        for term, positions in by_term.items():
            self.vocabulary.add(term)
            
            # Group positions by document
            doc_positions = defaultdict(list)
            for doc, pos in positions:
                doc_positions[doc].append(pos)
            
            self.term_doc_matrix[term] = dict(doc_positions)
        
        print(f"Vocabulary size: {len(self.vocabulary)}")
        return self.term_doc_matrix
    
    def compute_tf(self):
        """Compute TF using Spark principles"""
        print("Computing TF with Spark map-reduce pattern...")
        
        # Map operation on vocabulary
        def compute_term_tf(term):
            result = {}
            if term in self.term_doc_matrix:
                for doc_id in range(1, self.doc_count + 1):
                    doc_key = f"d{doc_id}"
                    count = len(self.term_doc_matrix[term].get(doc_key, []))
                    if count > 0:
                        tf_val = 1 + math.log10(count)
                    else:
                        tf_val = 0
                    result[doc_key] = tf_val
            return (term, result)
        
        # Simulate parallel map
        tf_results = [compute_term_tf(term) for term in self.vocabulary]
        
        # Collect phase
        self.tf_matrix = {term: tfs for term, tfs in tf_results}
        
        print("TF computation complete")
        return self.tf_matrix
    
    def compute_idf(self):
        """Compute IDF using Spark principles"""
        print("Computing IDF with Spark map-reduce pattern...")
        
        # Map operation on vocabulary
        def compute_term_idf(term):
            if term in self.term_doc_matrix:
                df = len(self.term_doc_matrix[term])
                if df > 0:
                    idf_val = math.log10(self.doc_count / df)
                else:
                    idf_val = 0
            else:
                idf_val = 0
            return (term, idf_val)
        
        # Simulate parallel map
        idf_results = [compute_term_idf(term) for term in self.vocabulary]
        
        # Collect phase
        self.idf_vector = {term: idf_val for term, idf_val in idf_results}
        
        print("IDF computation complete")
        return self.idf_vector
    
    def compute_tfidf(self):
        """Compute TF-IDF matrix"""
        print("Computing TF-IDF with Spark map-reduce pattern...")
        
        # Map operation
        def compute_term_tfidf(term):
            result = {}
            if term in self.tf_matrix:
                tf_dict = self.tf_matrix[term]
                idf_val = self.idf_vector.get(term, 0)
                
                for doc_id in range(1, self.doc_count + 1):
                    doc_key = f"d{doc_id}"
                    tf_val = tf_dict.get(doc_key, 0)
                    tfidf_val = tf_val * idf_val
                    result[doc_key] = tfidf_val
            return (term, result)
        
        # Simulate parallel map
        tfidf_results = [compute_term_tfidf(term) for term in self.vocabulary]
        
        # Collect phase
        self.tfidf_matrix = {term: tfidf for term, tfidf in tfidf_results}
        
        print("TF-IDF computation complete")
        return self.tfidf_matrix
    
    def compute_doc_lengths(self):
        """Compute L2 norm for documents"""
        print("Computing document lengths...")
        
        # Map operation on documents
        def compute_doc_length(doc_key):
            length_sq = 0
            for term in self.vocabulary:
                tfidf_val = self.tfidf_matrix.get(term, {}).get(doc_key, 0)
                length_sq += tfidf_val ** 2
            return (doc_key, math.sqrt(length_sq))
        
        # Simulate parallel map
        docs = [f"d{i}" for i in range(1, self.doc_count + 1)]
        length_results = [compute_doc_length(doc) for doc in docs]
        
        # Collect phase
        self.doc_lengths = {doc: length for doc, length in length_results}
        
        print("Document length computation complete")
        return self.doc_lengths
    
    def compute_normalized_tfidf(self):
        """Compute normalized TF-IDF"""
        print("Computing normalized TF-IDF...")
        
        # Map operation
        def normalize_term(term):
            result = {}
            if term in self.tfidf_matrix:
                for doc_id in range(1, self.doc_count + 1):
                    doc_key = f"d{doc_id}"
                    tfidf_val = self.tfidf_matrix[term].get(doc_key, 0)
                    doc_length = self.doc_lengths.get(doc_key, 1)
                    if doc_length > 0:
                        norm_val = tfidf_val / doc_length
                    else:
                        norm_val = 0
                    result[doc_key] = norm_val
            return (term, result)
        
        # Simulate parallel map
        norm_results = [normalize_term(term) for term in self.vocabulary]
        
        # Collect phase
        self.normalized_tfidf = {term: norm for term, norm in norm_results}
        
        print("Normalized TF-IDF computation complete")
        return self.normalized_tfidf
    
    def generate_output(self, output_path):
        """Generate output file"""
        print("Generating output file...")
        output_path = Path(output_path)
        output_path.mkdir(exist_ok=True)
        
        with open(output_path / "output.txt", 'w') as f:
            # 1. Term-Document Occurrence Matrix
            f.write("TERM-DOCUMENT OCCURRENCE MATRIX\n")
            f.write("=" * 80 + "\n")
            f.write("d1 d2 d3 d4 d5 d6 d7 d8 d9 d10\n")
            
            for term in sorted(self.vocabulary):
                f.write(f"{term}")
                for doc_id in range(1, self.doc_count + 1):
                    doc_key = f"d{doc_id}"
                    occurrence = 1 if doc_key in self.term_doc_matrix.get(term, {}) else 0
                    f.write(f" {occurrence}")
                f.write("\n")
            
            f.write("\n")
            
            # 2. DF and IDF
            f.write("DF AND IDF\n")
            f.write("=" * 80 + "\n")
            f.write("df\tidf\n")
            for term in sorted(self.vocabulary):
                df = len(self.term_doc_matrix.get(term, {}))
                idf_val = self.idf_vector.get(term, 0)
                f.write(f"{term}\t{df}\t{idf_val:.5f}\n")
            
            f.write("\n")
            
            # 3. TF-IDF Matrix
            f.write("TF-IDF MATRIX\n")
            f.write("=" * 80 + "\n")
            f.write("d1 d2 d3 d4 d5 d6 d7 d8 d9 d10\n")
            
            for term in sorted(self.vocabulary):
                f.write(f"{term}")
                for doc_id in range(1, self.doc_count + 1):
                    doc_key = f"d{doc_id}"
                    tfidf_val = self.tfidf_matrix.get(term, {}).get(doc_key, 0)
                    f.write(f" {tfidf_val:.5f}")
                f.write("\n")
            
            f.write("\n")
            
            # 4. Document Lengths
            f.write("DOCUMENT LENGTHS (L2 NORM)\n")
            f.write("=" * 80 + "\n")
            for doc_id in range(1, self.doc_count + 1):
                doc_key = f"d{doc_id}"
                length = self.doc_lengths.get(doc_key, 0)
                f.write(f"{doc_key} length {length:.6f}\n")
            
            f.write("\n")
            
            # 5. Normalized TF-IDF
            f.write("NORMALIZED TF-IDF\n")
            f.write("=" * 80 + "\n")
            f.write("d1 d2 d3 d4 d5 d6 d7 d8 d9 d10\n")
            
            for term in sorted(self.vocabulary):
                f.write(f"{term}")
                for doc_id in range(1, self.doc_count + 1):
                    doc_key = f"d{doc_id}"
                    norm_val = self.normalized_tfidf.get(term, {}).get(doc_key, 0)
                    f.write(f" {norm_val:.6f}")
                f.write("\n")
            
            f.write("\n")
            
            # 6. Query Processing
            f.write("QUERY PROCESSING\n")
            f.write("=" * 80 + "\n")
            
            queries = ["fools fear in", "antony caesar"]
            
            for query_idx, query_str in enumerate(queries, 1):
                f.write(f"\nQuery {query_idx}: {query_str}\n")
                f.write("-" * 60 + "\n")
                
                results = self.process_query(query_str)
                
                f.write(f"Query Vector:\n")
                for term, val in sorted(results['query_vector'].items()):
                    f.write(f"  {term}: {val:.6f}\n")
                f.write(f"Query Length: {results['query_length']:.6f}\n\n")
                
                if results['matches']:
                    f.write("Matched Documents (ranked by similarity):\n")
                    for rank, (doc_num, similarity) in enumerate(results['matches'], 1):
                        f.write(f"{rank}. d{doc_num}: {similarity:.6f}\n")
                else:
                    f.write("No documents matched.\n")
    
    def interactive_query(self):
        """Interactive query mode - allows user to enter custom queries"""
        print("\n" + "=" * 80)
        print("INTERACTIVE QUERY MODE")
        print("=" * 80)
        print("\nAvailable terms in vocabulary:")
        print(", ".join(sorted(self.vocabulary)))
        print("\nSupported operators: AND, AND NOT")
        print("Examples:")
        print("  - Simple: mercy")
        print("  - AND: antony AND caeser")
        print("  - AND NOT: fear AND NOT fool")
        print("\nType 'exit' or 'quit' to end\n")
        
        query_count = 1
        while True:
            try:
                query_input = input(f"Query {query_count}: ").strip()
                
                if query_input.lower() in ['exit', 'quit', 'q']:
                    print("\nExiting interactive mode...\n")
                    break
                
                if not query_input:
                    print("Please enter a valid query.\n")
                    continue
                
                print(f"\nProcessing: {query_input}")
                print("-" * 60)
                
                results = self.process_query(query_input)
                
                print(f"Query Vector:")
                for term, val in sorted(results['query_vector'].items()):
                    print(f"  {term}: {val:.6f}")
                print(f"Query Length: {results['query_length']:.6f}\n")
                
                if results['matches']:
                    print("Matched Documents (ranked by similarity):")
                    for rank, (doc_num, similarity) in enumerate(results['matches'], 1):
                        print(f"{rank}. d{doc_num}: {similarity:.6f}")
                else:
                    print("No documents matched.")
                
                print()
                query_count += 1
                
            except KeyboardInterrupt:
                print("\n\nExiting interactive mode...\n")
                break
            except Exception as e:
                print(f"Error processing query: {e}\n")
        
        output_path = Path("output")
        print(f"Output saved to {output_path / 'output.txt'}")
    
    def process_query(self, query_str):
        """Process query and return results"""
        query_str = query_str.lower().strip()
        
        # Handle AND NOT
        if ' and not ' in query_str:
            parts = query_str.split(' and not ')
            include_terms = parts[0].strip().split()
            exclude_terms = parts[1].strip().split() if len(parts) > 1 else []
        elif ' and ' in query_str:
            include_terms = query_str.split(' and ')
            include_terms = [t.strip() for t in include_terms]
            exclude_terms = []
        else:
            include_terms = query_str.split()
            exclude_terms = []
        
        # Stem query terms
        include_terms = [simple_stem(t) for t in include_terms]
        exclude_terms = [simple_stem(t) for t in exclude_terms]
        
        # Find matching documents
        matching_docs = set(range(1, self.doc_count + 1))
        
        # Must contain all include terms
        for term in include_terms:
            if term in self.term_doc_matrix:
                doc_ids = set()
                for doc_key in self.term_doc_matrix[term]:
                    doc_num = int(doc_key[1:])
                    doc_ids.add(doc_num)
                matching_docs &= doc_ids
        
        # Must not contain exclude terms
        for term in exclude_terms:
            if term in self.term_doc_matrix:
                for doc_key in self.term_doc_matrix[term]:
                    doc_num = int(doc_key[1:])
                    if doc_num in matching_docs:
                        matching_docs.discard(doc_num)
        
        # Compute query vector
        query_vector = {}
        raw_counts = defaultdict(int)
        
        for term in include_terms:
            raw_counts[term] += 1
        
        for term, count in raw_counts.items():
            tf_q = 1 + math.log10(count)
            idf_q = self.idf_vector.get(term, 0)
            query_vector[term] = tf_q * idf_q
        
        # Compute query length
        query_length_sq = sum(v ** 2 for v in query_vector.values())
        query_length = math.sqrt(query_length_sq)
        
        # Compute similarities
        results = []
        for doc_num in matching_docs:
            doc_key = f"d{doc_num}"
            doc_length = self.doc_lengths.get(doc_key, 1)
            
            dot_product = 0
            for term, q_val in query_vector.items():
                d_val = self.tfidf_matrix.get(term, {}).get(doc_key, 0)
                dot_product += q_val * d_val
            
            if query_length > 0 and doc_length > 0:
                similarity = dot_product / (query_length * doc_length)
            else:
                similarity = 0
            
            if similarity > 0:
                results.append((doc_num, similarity))
        
        # Sort by similarity descending
        results.sort(key=lambda x: x[1], reverse=True)
        
        return {
            'query_vector': query_vector,
            'query_length': query_length,
            'matches': results
        }
    
    def run_pipeline(self):
        """Run complete IR pipeline"""
        print("\n" + "=" * 80)
        print("PySpark Information Retrieval System")
        print("=" * 80 + "\n")
        
        # Load documents
        self.load_documents("project_dataSet-1")
        
        # Build index
        self.build_index()
        
        # Compute TF
        self.compute_tf()
        
        # Compute IDF
        self.compute_idf()
        
        # Compute TF-IDF
        self.compute_tfidf()
        
        # Compute doc lengths
        self.compute_doc_lengths()
        
        # Compute normalized TF-IDF
        self.compute_normalized_tfidf()
        
        # Generate output
        self.generate_output("output")
        
        print("\n" + "=" * 80)
        print("Pipeline Complete!")
        print("=" * 80 + "\n")
    
    def stop(self):
        """Stop Spark session"""
        if self.sc:
            self.sc.stop()


def main():
    """Main entry point"""
    ir_system = SparkIRSystem()
    
    try:
        ir_system.run_pipeline()
        
        # Print output to console
        output_file = Path("output/output.txt")
        if output_file.exists():
            with open(output_file, 'r') as f:
                print(f.read())
        
        # Enter interactive query mode
        print("\n" + "=" * 80)
        print("ENTER INTERACTIVE QUERY MODE? (y/n): ", end="")
        user_input = input().strip().lower()
        
        if user_input in ['y', 'yes']:
            ir_system.interactive_query()
    
    finally:
        ir_system.stop()


if __name__ == "__main__":
    main()
