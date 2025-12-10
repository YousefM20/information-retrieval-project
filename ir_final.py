import os
import math
import re
from collections import defaultdict
from pathlib import Path

# Simple Porter Stemmer rules (enough for this dataset)
def simple_stem(word):
    """Simple stemming to convert plural to singular"""
    word = word.lower().strip()
    
    # Special cases first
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
    
    # Remove common plural endings
    if word.endswith('es'):
        if word.endswith('ies'):
            return word[:-3] + 'y'
        else:
            return word[:-2]
    elif word.endswith('s') and len(word) > 2:
        # Don't stem if it would be too short
        if len(word) - 1 > 1:
            return word[:-1]
    
    return word

class PositionalIndex:
    """Build and manage positional index"""
    
    def __init__(self):
        self.index = defaultdict(lambda: defaultdict(list))  # {term: {doc: [positions]}}
        self.documents = {}
        self.vocabulary = set()
        
    def add_document(self, doc_id, content):
        """Add document to index"""
        self.documents[doc_id] = content
        tokens = content.lower().split()
        
        for position, token in enumerate(tokens):
            # Clean and stem token
            token = re.sub(r'[^\w]', '', token)
            token = simple_stem(token)
            if token:
                self.index[token][doc_id].append(position)
                self.vocabulary.add(token)
    
    def get_postings(self, term):
        """Get postings for a term"""
        term = simple_stem(term.lower())
        return dict(self.index.get(term, {}))
    
    def display_index(self):
        """Display positional index"""
        result = []
        for term in sorted(self.vocabulary):
            postings = self.get_postings(term)
            posting_str = ""
            for doc_id in sorted(postings.keys()):
                positions = postings[doc_id]
                posting_str += f"{doc_id}: {', '.join(map(str, positions))}; "
            result.append(f"{term:20} {posting_str}")
        return "\n".join(result)


class TFIDF:
    """Compute TF-IDF matrix"""
    
    def __init__(self, index, num_docs):
        self.index = index
        self.num_docs = num_docs
        self.vocabulary = sorted(index.vocabulary)
        self.tf = {}  # {term: {doc: value}}
        self.idf = {}  # {term: value}
        self.tfidf = {}  # {term: {doc: value}}
        self.doc_lengths = {}  # {doc: value}
        self.normalized = {}  # {term: {doc: value}}
        
    def compute_tf(self):
        """Compute TF using 1 + log(count)"""
        for term in self.vocabulary:
            self.tf[term] = {}
            postings = self.index.get_postings(term)
            
            for doc_id in range(1, self.num_docs + 1):
                doc_key = f"d{doc_id}"
                count = len(postings.get(doc_key, []))
                if count > 0:
                    self.tf[term][doc_key] = 1 + math.log10(count)
                else:
                    self.tf[term][doc_key] = 0
        
        return self.tf
    
    def compute_idf(self):
        """Compute IDF using log(N/df)"""
        for term in self.vocabulary:
            postings = self.index.get_postings(term)
            df = len(postings)
            if df > 0:
                self.idf[term] = math.log10(self.num_docs / df)
            else:
                self.idf[term] = 0
        
        return self.idf
    
    def compute_tfidf(self):
        """Compute TF-IDF matrix"""
        self.tfidf = {}
        for term in self.vocabulary:
            self.tfidf[term] = {}
            for doc_id in range(1, self.num_docs + 1):
                doc_key = f"d{doc_id}"
                tf_val = self.tf[term].get(doc_key, 0)
                idf_val = self.idf[term]
                self.tfidf[term][doc_key] = tf_val * idf_val
        
        return self.tfidf
    
    def compute_doc_lengths(self):
        """Compute document lengths (L2 norm)"""
        for doc_id in range(1, self.num_docs + 1):
            doc_key = f"d{doc_id}"
            length_sq = 0
            for term in self.vocabulary:
                tfidf_val = self.tfidf[term].get(doc_key, 0)
                length_sq += tfidf_val ** 2
            self.doc_lengths[doc_key] = math.sqrt(length_sq)
        
        return self.doc_lengths
    
    def compute_normalized(self):
        """Compute normalized TF-IDF"""
        self.normalized = {}
        for term in self.vocabulary:
            self.normalized[term] = {}
            for doc_id in range(1, self.num_docs + 1):
                doc_key = f"d{doc_id}"
                tfidf_val = self.tfidf[term].get(doc_key, 0)
                doc_length = self.doc_lengths.get(doc_key, 1)
                if doc_length > 0:
                    self.normalized[term][doc_key] = tfidf_val / doc_length
                else:
                    self.normalized[term][doc_key] = 0
        
        return self.normalized


class QueryProcessor:
    """Process queries"""
    
    def __init__(self, index, tfidf):
        self.index = index
        self.tfidf = tfidf
        self.num_docs = 10
    
    def search(self, query_str):
        """Search documents for query"""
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
        
        # Find matching documents
        matching_docs = set(range(1, self.num_docs + 1))
        
        # Must contain all include terms
        for term in include_terms:
            term = simple_stem(term.strip())
            postings = self.index.get_postings(term)
            doc_ids = set()
            for doc_key in postings:
                doc_num = int(doc_key[1:])
                doc_ids.add(doc_num)
            matching_docs &= doc_ids
        
        # Must not contain exclude terms
        for term in exclude_terms:
            term = simple_stem(term.strip())
            postings = self.index.get_postings(term)
            for doc_key in postings:
                doc_num = int(doc_key[1:])
                if doc_num in matching_docs:
                    matching_docs.discard(doc_num)
        
        # Compute query vector
        query_vector = defaultdict(float)
        raw_counts = defaultdict(int)
        
        for term in include_terms:
            term = simple_stem(term.strip())
            raw_counts[term] += 1
        
        for term, count in raw_counts.items():
            tf_q = 1 + math.log10(count)
            idf_q = self.tfidf.idf.get(term, 0)
            query_vector[term] = tf_q * idf_q
        
        # Compute query length
        query_length_sq = sum(v ** 2 for v in query_vector.values())
        query_length = math.sqrt(query_length_sq)
        
        # Compute similarities
        results = []
        for doc_num in matching_docs:
            doc_key = f"d{doc_num}"
            doc_length = self.tfidf.doc_lengths.get(doc_key, 1)
            
            dot_product = 0
            for term, q_val in query_vector.items():
                d_val = self.tfidf.tfidf[term].get(doc_key, 0)
                dot_product += q_val * d_val
            
            if query_length > 0 and doc_length > 0:
                similarity = dot_product / (query_length * doc_length)
            else:
                similarity = 0
            
            if similarity > 0:
                results.append((doc_num, similarity))
        
        # Sort by similarity descending
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results, query_vector, query_length


def generate_output():
    """Generate complete output"""
    # Load documents
    dataset_path = Path("project_dataSet-1")
    index = PositionalIndex()
    
    for i in range(1, 11):
        file_path = dataset_path / f"{i}.txt"
        if file_path.exists():
            with open(file_path, 'r') as f:
                content = f.read().strip()
                index.add_document(f"d{i}", content)
    
    # Create output directory
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    
    # Compute TF-IDF
    tfidf_obj = TFIDF(index, 10)
    tfidf_obj.compute_tf()
    tfidf_obj.compute_idf()
    tfidf_obj.compute_tfidf()
    tfidf_obj.compute_doc_lengths()
    tfidf_obj.compute_normalized()
    
    # ===== Generate Output File =====
    with open(output_dir / "output.txt", 'w') as f:
        # 1. Term-Document Occurrence Matrix
        f.write("TERM-DOCUMENT OCCURRENCE MATRIX\n")
        f.write("=" * 80 + "\n")
        header = "d1 d2 d3 d4 d5 d6 d7 d8 d9 d10\n"
        f.write(header)
        
        for term in tfidf_obj.vocabulary:
            f.write(f"{term}")
            for doc_id in range(1, 11):
                doc_key = f"d{doc_id}"
                postings = index.get_postings(term)
                occurrence = 1 if doc_key in postings else 0
                f.write(f" {occurrence}")
            f.write("\n")
        
        f.write("\n")
        
        # 2. DF and IDF
        f.write("DF AND IDF\n")
        f.write("=" * 80 + "\n")
        f.write("df\tidf\n")
        for term in tfidf_obj.vocabulary:
            postings = index.get_postings(term)
            df = len(postings)
            idf_val = tfidf_obj.idf[term]
            f.write(f"{term}\t{df}\t{idf_val:.5f}\n")
        
        f.write("\n")
        
        # 3. TF-IDF Matrix
        f.write("TF-IDF MATRIX\n")
        f.write("=" * 80 + "\n")
        f.write("d1 d2 d3 d4 d5 d6 d7 d8 d9 d10\n")
        
        for term in tfidf_obj.vocabulary:
            f.write(f"{term}")
            for doc_id in range(1, 11):
                doc_key = f"d{doc_id}"
                tfidf_val = tfidf_obj.tfidf[term].get(doc_key, 0)
                f.write(f" {tfidf_val:.5f}")
            f.write("\n")
        
        f.write("\n")
        
        # 4. Document Lengths
        f.write("DOCUMENT LENGTHS (L2 NORM)\n")
        f.write("=" * 80 + "\n")
        for doc_id in range(1, 11):
            doc_key = f"d{doc_id}"
            length = tfidf_obj.doc_lengths.get(doc_key, 0)
            f.write(f"{doc_key} length {length:.6f}\n")
        
        f.write("\n")
        
        # 5. Normalized TF-IDF
        f.write("NORMALIZED TF-IDF\n")
        f.write("=" * 80 + "\n")
        f.write("d1 d2 d3 d4 d5 d6 d7 d8 d9 d10\n")
        
        for term in tfidf_obj.vocabulary:
            f.write(f"{term}")
            for doc_id in range(1, 11):
                doc_key = f"d{doc_id}"
                norm_val = tfidf_obj.normalized[term].get(doc_key, 0)
                f.write(f" {norm_val:.6f}")
            f.write("\n")
        
        f.write("\n")
        
        # 6. Query Processing
        f.write("QUERY PROCESSING\n")
        f.write("=" * 80 + "\n")
        
        processor = QueryProcessor(index, tfidf_obj)
        
        # Example queries
        queries = [
            "fools fear in",
            "antony caesar"
        ]
        
        for query_idx, query_str in enumerate(queries, 1):
            f.write(f"\nQuery {query_idx}: {query_str}\n")
            f.write("-" * 60 + "\n")
            
            results, query_vector, query_length = processor.search(query_str)
            
            f.write(f"Query Vector:\n")
            for term, val in query_vector.items():
                f.write(f"  {term}: {val:.6f}\n")
            f.write(f"Query Length: {query_length:.6f}\n\n")
            
            if results:
                f.write("Matched Documents (ranked by similarity):\n")
                for rank, (doc_num, similarity) in enumerate(results, 1):
                    f.write(f"{rank}. d{doc_num}: {similarity:.6f}\n")
            else:
                f.write("No documents matched.\n")
    
    print("Output file generated: output/output.txt")
    
    # Also print to console
    with open(output_dir / "output.txt", 'r') as f:
        print(f.read())


if __name__ == "__main__":
    generate_output()
