title: Vector search: find by meaning
sum: "My shoes hurt" should find the page "Exchange a wrong size", although no word is the same. How texts become points in space, how to search ten million of them in milliseconds, and when plain word search is better.
words: vector database embedding model semantic search cosine similarity nearest neighbour ann hnsw ivf product quantization recall faiss pgvector qdrant milvus bm25 hybrid search reciprocal rank fusion contrastive learning matryoshka reindex
---
Normal search compares words. Somebody types "my shoes hurt", and the right page is called "Exchange a wrong size". No word is the same, so nothing is found. **Vector search** compares **meaning**. It is the engine inside [RAG](rag.html), recommendations and picture search.

> ex: A library sorted by topic|In one library the books stand by the first letter of the title. "Bread" is next to "Break-up". In another one they stand by topic: next to a bread book you find cakes, ovens and flour. Whoever stands at the right shelf finds good neighbours, even without knowing a title. Vector search builds the second library.

## From a text to a point
An **embedding model** reads a text and returns one [vector](vectors.html), for example 1,024 numbers. Texts with similar meaning get vectors that point in similar directions. (Inside an LLM each [token](embeddings.html) has a vector. Here a whole sentence or page gets one.)

::map A tiny part of this space, drawn flat
size: 100, 60
px: 560
dot 22 37 b: Exchange a wrong size
dot 32 47 b: Return shoes
dot 27 26 [hot] a: "my shoes hurt"
dot 72 18 a: Delivery times
dot 84 28 b: Track my parcel
dot 70 47 b: Pay by invoice
circle 26 36 22 [line]: near = similar meaning
::

How does it learn that? From pairs that belong together: a question and its answer. In training the right pairs are pulled together and all wrong ones pushed apart. This is **contrastive learning**.

::matrix The goal of the training: a high value only for the right pair
[similarity] heat max=1
cols: wrong size, delivery, invoice
rows: "my shoes hurt", "where is my parcel?", "can I pay later?"
0.82, 0.11, 0.06
0.09, 0.85, 0.12
0.05, 0.10, 0.81
::

Two vectors are compared with the **cosine**, the [dot product](vectors.html) of vectors with length 1. The value 1 means the same direction, 0 means nothing in common.

## Compare with all of them?
With 10,000 texts that is fine: one multiplication with a matrix, less than a millisecond. With 10 million texts there are 41 GB to read for every single question, almost half a second on a normal computer. And a hundred people ask at the same time.

So large systems look only at a **part**, and accept that they sometimes miss one of the best results. This is called approximate nearest neighbour search (**ANN**). There are two main ideas.

### Idea 1: groups (IVF)
Before the first question all points are divided into groups, each with a middle point. A question is first compared with the middles, and then only with the members of the nearest groups.

::map The question looks only into the two nearest groups
size: 100, 60
px: 560
area 2 35 30 24: group 1
area 35 35 30 24 [ok] c: group 2, searched
area 68 35 30 24: group 3
area 2 3 30 24: group 4
area 35 3 30 24 [ok] c: group 5, searched
area 68 3 30 24: group 6
dot 50 31 [hot] r: question
::

### Idea 2: a network of friends (HNSW)
Every point knows some neighbours. You start anywhere and always jump to the neighbour that is nearest to the question, until none is nearer. To get quickly into the right area there are layers above with only a few points and long jumps, like motorways above small streets.

::map HNSW: long jumps on top, small steps at the bottom
size: 100, 66
px: 600
area 2 2 96 18 b: few points, long jumps
area 2 24 96 18 b: more points
area 2 46 96 18 b: all points, short steps
dot 12 9
dot 48 10
dot 82 8
dot 12 35
dot 30 36
dot 48 34
dot 64 36
dot 82 35
dot 8 57
dot 20 58
dot 34 56
dot 48 58
dot 58 55
dot 64 57
dot 72 58
dot 84 56
dot 74 51 [hot] r: goal
path [warm]: 12 9, 48 10
path [warm]: 48 10, 48 34
path [warm]: 48 34, 64 36
path [warm]: 64 36, 64 57
path [warm]: 64 57, 72 58
path [warm]: 72 58, 74 51
::

HNSW is quick and exact, and most vector databases use it. Its price: the links need extra memory, and building takes time.

## Recall: how much do we miss?
**Recall** is the share of the truly best results that were found. You buy it with time. We can measure that:

```python
import numpy as np

rng = np.random.default_rng(0)
centres = rng.normal(size=(300, 64))                               # 300 topics
data = centres[rng.integers(300, size=50_000)] + rng.normal(size=(50_000, 64))
data /= np.linalg.norm(data, axis=1, keepdims=True)                # length 1
ask = data[rng.integers(50_000, size=200)] + 0.1 * rng.normal(size=(200, 64))
exact = np.argsort(-(ask @ data.T), axis=1)[:, :10]                # compare with all

mid = data[rng.choice(50_000, 200, replace=False)]                 # 200 groups
for _ in range(8):                                                 # find good middles
    group = np.argmax(data @ mid.T, axis=1)
    mid = np.stack([data[group == i].mean(0) for i in range(200)])
    mid /= np.linalg.norm(mid, axis=1, keepdims=True)
group = np.argmax(data @ mid.T, axis=1)

for probe in (1, 2, 4, 8, 16, 32):                                 # look into the nearest groups
    found = seen = 0
    for x, best in zip(ask, exact):
        near = np.argsort(-(mid @ x))[:probe]
        some = np.flatnonzero(np.isin(group, near))
        top = some[np.argsort(-(data[some] @ x))[:10]]
        found += len(set(top) & set(best)); seen += len(some)
    print(probe, f"{found / 2000:.0%}", f"{seen / 200 / 50_000:.1%}")
# 1 85% 0.5%    2 91% 1.1%    4 94% 2.1%
# 8 96% 4.0%    16 98% 8.0%   32 99% 16.0%
```

::curve Looking at 4% of the points finds 96% of the best results (measured with the code above)
x: share of the points that were compared, in %
y: recall in %
xr: 0, 16
yr: 80, 101
xt: 0.5=0.5, 2=2, 4=4, 8=8, 16=16
yt: 80=80, 90=90, 100=100
line recall [good]: 0.5 85, 1.1 91, 2.1 94, 4 96, 8 98, 16 99
mark 4 96 br: a good point
::

## Ten million vectors need room
::bars Memory for 10 million vectors with 1,024 numbers
32 bits per number | 41 GB | 41 | hot
8 bits | 10 GB | 10.2 | warm
1 bit: only plus or minus | 1.3 GB | 1.28 | good
::

The trick is known from [quantization](quantization.html). One bit per number sounds crazy, but it is good enough to find 100 **candidates** very quickly. Then you compare these 100 once more with the full numbers from the disk (**rescoring**). Some models also allow you to simply cut off the end of the vector: 1,024 numbers, or only the first 256.

## Words are not dead
Vector search is weak at exact things: order number 5120, "error E-404", a rare name. Word search (the usual formula is called **BM25**) is perfect for that. So good systems do both, **hybrid search**, and join the two lists. The points of the two cannot be compared, but the **places** can:

::matrix Reciprocal rank fusion: 1 / (60 + place), added up
[ ]
cols: place by words, place by meaning, sum
rows: Exchange a size, Return shoes, Shoe care
3, 1, 0.0323:ok
1, 4, 0.0320
2, 30, 0.0272
note: Who is good in both lists wins. "Shoe care" has the right word but another meaning.
::

::stack Which search for what?
cols: Question | Words | Meaning
{good} "my shoes hurt" | weak | strong
{warm} "order 5120" | strong | weak
{warm} "E-404" | strong | weak
{good} A question in German, pages in English | weak | strong
{plain} Normal questions of users | good | good: together best
::

## In daily life
::stack Things that go wrong later
cols: Topic | What to know
{hot} New embedding model | old and new vectors do not fit together. All texts must be calculated again
{hot} Who may see what? | filter by customer and rights **inside** the search, not afterwards
{warm} Deleted pages | must also disappear from the index, at once
{plain} Very long texts | one vector cannot hold ten topics. [Cut them into pieces](rag.html)
{plain} Which database? | under 100,000 texts: a NumPy array. Already using Postgres: pgvector. Very many: Qdrant, Milvus, OpenSearch and others
::

> tip: Say it like this in an interview|"An embedding model maps text to a vector, and I search the nearest neighbours by cosine similarity. Exact search is linear, so at scale I use an approximate index: HNSW, a layered graph, or IVF, which only scans the nearest clusters. I tune the recall against latency. Memory shrinks with int8 or binary vectors plus rescoring. For names and numbers I add BM25 and fuse the two rankings."

## The official words
| They say | It means |
| **Semantic search** | Search by meaning instead of by words |
| **FAISS** | A well known library for vector search, from Meta |
| **Matryoshka embeddings** | Vectors that you may cut shorter and still use |
| **Reindexing** | A new embedding model means: calculate all vectors again |
| **Product quantization (PQ)** | Vectors cut into pieces, each stored as a short code |
| **Late interaction (ColBERT)** | One vector per token, compared only when the question comes |

!! Vector search finds texts with a similar meaning, even if no word is the same.
!! ANN indexes such as HNSW and IVF look at a small part of the data. Recall says how much they miss.
!! Meaning and words together (hybrid search) are better than each alone.

?? Why not compare the question with all vectors?
With some thousand it is fine. With millions there are tens of gigabytes to read for each question.
?? What does a recall of 95% mean?
Of the truly ten best results, 9.5 are found on average.
?? How does HNSW reach the goal so quickly?
Upper layers have few points and long jumps. They lead into the right area, the lowest layer finds the exact place.
?? When is word search better than vector search?
For numbers, codes, rare names and exact terms.
?? You change the embedding model. What must you do?
Calculate the vectors of all texts again. Vectors of two models cannot be compared.
