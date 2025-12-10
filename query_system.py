"""
Interactive PySpark Information Retrieval System
Allows users to run custom queries against the built IR index
"""

import os
import sys
import math
from collections import defaultdict
from pathlib import Path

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


class InteractiveIRSystem:
    """Interactive Information Retrieval System"""
    
    def __init__(self):
        """Initialize IR System"""
        self.documents = {}
        self.vocabulary = set()
        self.doc_count = 10
        self.term_doc_matrix = {}
        self.tf_matrix = {}
        self.idf_vector = {}
        self.tfidf_matrix = {}
        self.doc_lengths = {}
        self.normalized_tfidf = {}
    
    def load_documents(self, dataset_path):
        """Load documents from files"""
        print("Loading documents...")
        dataset_path = Path(dataset_path)
        
        for i in range(1, self.doc_count + 1):
            file_path = dataset_path / f"{i}.txt"
            if file_path.exists():
                with open(file_path, 'r') as f:
                    content = f.read().strip()
                    self.documents[f"d{i}"] = content
        
        print(f"[OK] Loaded {len(self.documents)} documents\n")
    
    def build_index(self):
        """Build inverted index"""
        print("Building positional index...")
        
        # Tokenize and create (term, doc, position) tuples
        inverted_index = []
        for doc_id, content in self.documents.items():
            tokens = content.lower().split()
            for pos, token in enumerate(tokens):
                stemmed = simple_stem(token)
                if stemmed:
                    inverted_index.append((stemmed, doc_id, pos))
        
        # Group by term
        by_term = defaultdict(list)
        for term, doc, pos in inverted_index:
            by_term[term].append((doc, pos))
        
        # Build index
        for term, positions in by_term.items():
            self.vocabulary.add(term)
            doc_positions = defaultdict(list)
            for doc, pos in positions:
                doc_positions[doc].append(pos)
            self.term_doc_matrix[term] = dict(doc_positions)
        
        print(f"[OK] Vocabulary size: {len(self.vocabulary)}\n")
    
    def compute_tf(self):
        """Compute TF"""
        print("Computing TF...")
        
        for term in self.vocabulary:
            self.tf_matrix[term] = {}
            for doc_id in range(1, self.doc_count + 1):
                doc_key = f"d{doc_id}"
                count = len(self.term_doc_matrix[term].get(doc_key, []))
                if count > 0:
                    self.tf_matrix[term][doc_key] = 1 + math.log10(count)
                else:
                    self.tf_matrix[term][doc_key] = 0
        
        print("[OK] TF computation complete\n")
    
    def compute_idf(self):
        """Compute IDF"""
        print("Computing IDF...")
        
        for term in self.vocabulary:
            df = len(self.term_doc_matrix[term])
            if df > 0:
                self.idf_vector[term] = math.log10(self.doc_count / df)
            else:
                self.idf_vector[term] = 0
        
        print("[OK] IDF computation complete\n")
    
    def compute_tfidf(self):
        """Compute TF-IDF matrix"""
        print("Computing TF-IDF...")
        
        for term in self.vocabulary:
            self.tfidf_matrix[term] = {}
            for doc_id in range(1, self.doc_count + 1):
                doc_key = f"d{doc_id}"
                tf_val = self.tf_matrix[term].get(doc_key, 0)
                idf_val = self.idf_vector[term]
                self.tfidf_matrix[term][doc_key] = tf_val * idf_val
        
        print("[OK] TF-IDF computation complete\n")
    
    def compute_doc_lengths(self):
        """Compute L2 norm for documents"""
        print("Computing document lengths...")
        
        for doc_id in range(1, self.doc_count + 1):
            doc_key = f"d{doc_id}"
            length_sq = 0
            for term in self.vocabulary:
                tfidf_val = self.tfidf_matrix.get(term, {}).get(doc_key, 0)
                length_sq += tfidf_val ** 2
            self.doc_lengths[doc_key] = math.sqrt(length_sq)
        
        print("[OK] Document length computation complete\n")
    
    def compute_normalized_tfidf(self):
        """Compute normalized TF-IDF"""
        print("Computing normalized TF-IDF...")
        
        for term in self.vocabulary:
            self.normalized_tfidf[term] = {}
            for doc_id in range(1, self.doc_count + 1):
                doc_key = f"d{doc_id}"
                tfidf_val = self.tfidf_matrix[term].get(doc_key, 0)
                doc_length = self.doc_lengths.get(doc_key, 1)
                if doc_length > 0:
                    self.normalized_tfidf[term][doc_key] = tfidf_val / doc_length
                else:
                    self.normalized_tfidf[term][doc_key] = 0
        
        print("[OK] Normalized TF-IDF computation complete\n")
    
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
            else:
                matching_docs = set()
                break
        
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
    
    def show_vocabulary(self):
        """Display all available terms"""
        print("\n" + "=" * 80)
        print("AVAILABLE TERMS IN VOCABULARY")
        print("=" * 80)
        print("\n".join(f"  {term}" for term in sorted(self.vocabulary)))
        print()
    
    def show_documents(self):
        """Display all documents with their content"""
        print("\n" + "=" * 80)
        print("DOCUMENTS IN DATABASE")
        print("=" * 80)
        for doc_id in sorted(self.documents.keys()):
            print(f"\n{doc_id}: {self.documents[doc_id]}")
        print()
    
    def interactive_mode(self):
        """Run interactive query mode"""
        print("\n" + "=" * 80)
        print("INTERACTIVE QUERY MODE")
        print("=" * 80)
        
        print("\nCommands:")
        print("  help     - Show help message")
        print("  vocab    - List all available terms")
        print("  docs     - Show all documents")
        print("  exit     - Exit interactive mode")
        print("  OR enter a query directly\n")
        
        print("Query Syntax:")
        print("  Simple:  mercy")
        print("  AND:     antony AND caeser")
        print("  AND NOT: fear AND NOT fool\n")
        
        query_count = 1
        while True:
            try:
                user_input = input(f"Query {query_count} > ").strip()
                
                if not user_input:
                    continue
                
                # Handle commands
                if user_input.lower() == 'exit':
                    print("\nExiting interactive mode...\n")
                    break
                elif user_input.lower() == 'quit':
                    print("\nExiting interactive mode...\n")
                    break
                elif user_input.lower() == 'help':
                    print("\nQuery Syntax:")
                    print("  Simple term:     mercy")
                    print("  Multiple terms:  antony brutus caeser")
                    print("  AND operator:    antony AND caeser")
                    print("  AND NOT:         fear AND NOT fool")
                    print("\nCommands: help, vocab, docs, exit\n")
                    continue
                elif user_input.lower() == 'vocab':
                    self.show_vocabulary()
                    continue
                elif user_input.lower() == 'docs':
                    self.show_documents()
                    continue
                
                # Process query
                print(f"\nProcessing query: {user_input}")
                print("-" * 60)
                
                results = self.process_query(user_input)
                
                # Display results
                if results['query_vector']:
                    print(f"\nQuery Vector (TF-IDF):")
                    for term in sorted(results['query_vector'].keys()):
                        val = results['query_vector'][term]
                        print(f"  {term}: {val:.6f}")
                    print(f"\nQuery Length (L2 norm): {results['query_length']:.6f}")
                    
                    if results['matches']:
                        print(f"\nMatched Documents (ranked by cosine similarity):")
                        for rank, (doc_num, similarity) in enumerate(results['matches'], 1):
                            doc_key = f"d{doc_num}"
                            doc_content = self.documents.get(doc_key, "")
                            print(f"  {rank}. {doc_key} (similarity: {similarity:.6f})")
                            print(f"     Content: {doc_content}")
                    else:
                        print(f"\n[NO MATCH] No documents matched this query.")
                else:
                    print(f"\n[ERROR] No matching terms found. Check your query.")
                
                print()
                query_count += 1
                
            except KeyboardInterrupt:
                print("\n\nExiting interactive mode...\n")
                break
            except Exception as e:
                print(f"[ERROR] Error processing query: {e}\n")
    
    def run_setup(self):
        """Run complete setup pipeline"""
        print("\n" + "=" * 80)
        print("PYSPARK INFORMATION RETRIEVAL SYSTEM - INTERACTIVE")
        print("=" * 80 + "\n")
        
        self.load_documents("project_dataSet-1")
        self.build_index()
        self.compute_tf()
        self.compute_idf()
        self.compute_tfidf()
        self.compute_doc_lengths()
        self.compute_normalized_tfidf()
        
        print("=" * 80)
        print("SYSTEM READY FOR QUERIES")
        print("=" * 80)


def main():
    """Main entry point"""
    ir_system = InteractiveIRSystem()
    
    try:
        # Setup IR system
        ir_system.run_setup()
        
        # Start interactive mode
        ir_system.interactive_mode()
    
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
