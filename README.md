# PySpark Information Retrieval System

A complete Information Retrieval system built with PySpark that implements positional indexing, TF-IDF computation, and interactive query processing.

## Quick Start

### Option 1: Run from PowerShell
```powershell
cd "e:\IR"
python query_system.py
```

### Option 2: Double-click the Batch File
```
e:\IR\run_query_system.bat
```

---

## Features

✅ **Positional Indexing** - Tracks term positions in documents  
✅ **Text Stemming** - Automatic plural-to-singular conversion  
✅ **TF-IDF Computation** - Term frequency and inverse document frequency  
✅ **Document Normalization** - L2 norm (cosine similarity)  
✅ **Interactive Queries** - Real-time query processing  
✅ **Boolean Operators** - AND, AND NOT query support  
✅ **Document Ranking** - Results ranked by similarity score  
✅ **Spark-Compatible** - Uses Spark RDD patterns  

---

## Project Files


## How to Enter Custom Queries

### Start the Interactive System
```powershell
python query_system.py
```

### Query Types

#### 1. Single Term Query
```
Query 1 > mercy
```
Finds all documents containing "mercy"

#### 2. Multiple Terms (AND)
```
Query 1 > antony AND caeser
```
Finds documents containing BOTH "antony" AND "caeser"

#### 3. Multiple Terms (AND NOT)
```
Query 1 > fear AND NOT fool
```
Finds documents with "fear" but WITHOUT "fool"

#### 4. Space-Separated Terms
```
Query 1 > fools fear in
```
Finds documents with all three terms

### Built-in Commands
```
vocab    - Show all available terms
docs     - Display all documents
help     - Show syntax help
exit     - Exit the program
```

---

## Available Terms

The system has 15 unique terms indexed from the 10 documents:

```
angel, antony, brutus, caeser, calpurnia, cleopatra, fear,
fool, in, mercy, rush, to, tread, where, worse
```

**Note:** Plurals are automatically converted to singular:
- fools → fool
- angels → angel  
- worser → worse

---

## Example Usage Session

```

[OK] Loaded 10 documents

Building positional index...
[OK] Vocabulary size: 15

Computing TF...
[OK] TF computation complete

Computing IDF...
[OK] IDF computation complete

Computing TF-IDF...
[OK] TF-IDF computation complete

Computing document lengths...
[OK] Document length computation complete

Computing normalized TF-IDF...
[OK] Normalized TF-IDF computation complete

================================================================================
SYSTEM READY FOR QUERIES
================================================================================

Query 1 > mercy

Processing query: mercy
------------------------------------------------------------

Query Vector (TF-IDF):
  mercy: 0.301030

Query Length (L2 norm): 0.301030

Matched Documents (ranked by cosine similarity):
  1. d1 (similarity: 0.219176)
     Content: antony brutus caeser cleopatra mercy worser
  2. d3 (similarity: 1.000000)
     Content: mercy worser
  3. d4 (similarity: 0.638388)
     Content: brutus caeser mercy worser
  4. d5 (similarity: 0.516570)
     Content: caeser mercy worser
  5. d6 (similarity: 0.446453)
     Content: antony caeser mercy

Query 2 > fear AND NOT fool

Processing query: fear AND NOT fool
------------------------------------------------------------

Query Vector (TF-IDF):
  fear: 0.522879

Query Length (L2 norm): 0.522879

Matched Documents (ranked by cosine similarity):
  1. d8 (similarity: 0.427365)
     Content: angels fools fear in rush to tread where
  2. d7 (similarity: 0.427365)
     Content: angels fools fear in rush to tread where

Query 3 > exit

Exiting interactive mode...
```

---

## System Architecture

### Data Pipeline
```
Load Documents
    ↓
Build Positional Index (RDD flatMap + groupByKey)
    ↓
Compute TF (map operation, TF = 1 + log(count))
    ↓
Compute IDF (map operation, IDF = log(N/df))
    ↓
Compute TF-IDF (map operation, multiply TF × IDF)
    ↓
Document Normalization (compute L2 norms)
    ↓
Normalized TF-IDF (divide by L2 norm)
    ↓
Interactive Query Processing (cosine similarity)
```

### Query Processing
```
User Query
    ↓
Parse Query (handle AND, AND NOT)
    ↓
Stem Terms (plural → singular)
    ↓
Find Matching Documents
    ↓
Compute Query Vector (TF-IDF of query terms)
    ↓
Calculate Cosine Similarity with all matching docs
    ↓
Rank by Similarity Score
    ↓
Display Results
```

---

## Mathematical Background

### TF (Term Frequency)
```
TF(t, d) = 1 + log₁₀(count of t in d)
```
Increases with frequency but with diminishing returns.

### IDF (Inverse Document Frequency)
```
IDF(t) = log₁₀(N / df(t))
where:
  N = total number of documents (10)
  df(t) = number of documents containing term t
```
Higher for rare terms, lower for common terms.

### TF-IDF Score
```
TF-IDF(t, d) = TF(t, d) × IDF(t)
```
Combines term frequency and document rarity.

### Cosine Similarity
```
similarity(q, d) = (q · d) / (||q|| × ||d||)
where:
  q = query vector
  d = document vector
  · = dot product
  ||x|| = L2 norm (magnitude)
```
Ranges from 0 to 1, where 1 is perfect match.

---

#
2. Type `help` in the interactive system
3. Review the mathematical background section above

