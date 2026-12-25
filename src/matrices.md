title: Matrices: many dot products at once
sum: A matrix is a table of numbers. Multiplying with it means: ask many questions about the same list in one go. Nearly all the work of a language model is this one operation.
words: matrix multiplication matmul shape rows columns weights linear layer transpose batch flops cost parameters table linear algebra
---
A **matrix** is a table of numbers with rows and columns. When people say "the weights of the model", they mean a few hundred such tables. This page shows the only thing that is done with them: matrix multiplication.

> ex: Three shops, one shopping basket|You want 2 bottles of milk, 1 bread and 3 apples. Three shops have different prices. For each shop you calculate amount × price and add up. The price list is the matrix, your basket is the vector, and the result says what you pay in each shop.

## Matrix × vector: each row gives one number
Take the first row of the table and make the [dot product](vectors.html) with the basket. That is the first result. Then the second row, then the third.

::matrix Prices × basket = what you pay in each shop
[prices | one row per shop]
cols: milk, bread, apple
rows: shop A, shop B, shop C
2:hot, 3:hot, 1:hot
1, 4, 1
2, 2, 2
op ×
[basket]
rows: milk, bread, apple
2:hot
1:hot
3:hot
op =
[to pay]
rows: A, B, C
10:hot
9:ok
12
note: Shop A: 2 × 2 + 3 × 1 + 1 × 3 = 10. Shop B is the cheapest.
::

So a matrix with 3 rows asks **3 questions** about the same vector. In a language model the rows are not price lists but learned questions, and nobody wrote them by hand.

## Matrix × matrix: many baskets at once
Anna and Ben both go shopping. You put their baskets side by side, one column each. The result has one column for each of them.

::matrix The same prices, two baskets
[prices | 3 × 3]
2, 3, 1
1, 4, 1
2, 2, 2
op ×
[baskets | 3 × 2]
cols: Anna, Ben
2:cool, 0:warm
1:cool, 2:warm
3:cool, 1:warm
op =
[to pay | 3 × 2]
cols: Anna, Ben
10:cool, 7:warm
9:cool, 9:warm
12:cool, 6:warm
::

This is why a graphics card likes many requests at the same time: Anna's and Ben's columns do not need each other, so they can be calculated side by side. This idea comes back as [batching](batching.html).

## The rule for the shapes
The shape is written as rows × columns. Two matrices fit together only if the **inner** numbers are equal. The outer numbers give the shape of the result.

::cells The inner numbers must be equal, the outer ones remain
row Left: 3, 4096:hot
row Right: 4096:hot, 2
row Result: 3:ok, 2:ok
note: (3 × 4096) times (4096 × 2) gives (3 × 2).
::

> warn: The order matters|A × B is not the same as B × A. Often the other order does not even fit. When a program for models fails, a wrong shape is the most common reason. So always write the shapes next to the names.

## What it costs
A matrix with m rows and n columns times one vector: m × n multiplications and nearly as many additions. So the rule is **2 × m × n FLOP**, and the table has **m × n parameters**.

::stack The largest tables of one Llama 3.1 8B block
cols: Table | Shape | Parameters | FLOP per token
{plain} Query | 4096 × 4096 | 16.8 million | 34 million
{plain} Key | 1024 × 4096 | 4.2 million | 8 million
{hot} Feed-forward, one of three | 14336 × 4096 | 58.7 million | 117 million
::

Now the important rule for later: **each token uses each parameter once, with one multiplication and one addition.** So an 8B model needs about 16 billion FLOP per token, a 70B model about 140 billion.

::bars Work for one token: about two FLOP per parameter
8B model | 16 billion | 16 | good
32B model | 64 billion | 64
70B model | 140 billion | 140 | hot
::

## Three small things you will meet
**Transpose** means: swap rows and columns. It is written with a small T, as in Kᵀ. A 3 × 2 table becomes 2 × 3.

::matrix Transpose: rows become columns
[K | 3 × 2]
1:cool, 2:warm
3:cool, 4:warm
5:cool, 6:warm
op →
[K transposed | 2 × 3]
1:cool, 3:cool, 5:cool
2:warm, 4:warm, 6:warm
::

**Place by place** (element-wise) multiplication is something else: each number is only multiplied with its neighbour at the same place. No adding up. The [feed-forward part](feed-forward.html) uses it as a switch.

**A bias** is a list of numbers that is added after the multiplication. Most new language models leave it out.

## The same in Python
```python
import numpy as np

prices = np.array([[2, 3, 1],
                   [1, 4, 1],
                   [2, 2, 2]])
anna, ben = [2, 1, 3], [0, 2, 1]

print(prices @ anna)                       # [10  9 12]
baskets = np.array([anna, ben]).T          # one column per person: shape (3, 2)
print(prices @ baskets)                    # [[10  7] [ 9  9] [12  6]]
print((prices @ baskets).shape)            # (3, 2)
```
The sign `@` is matrix multiplication. The sign `*` is place by place.

## Where the matrices sit in a model
::flow A language model is a chain of matrix products
Vector of a token:c@0,0 | × matrix 1:s@1,0 | × matrix 2:s@2,0
Next token:ok@0,1 | × matrix 225:hl@1,1 | A few hundred more:t@2,1
Vector of a token > × matrix 1
× matrix 1 > × matrix 2
× matrix 2 > A few hundred more
A few hundred more > × matrix 225
× matrix 225 > Next token
::

For Llama 3.1 8B it is 32 blocks with 7 tables each, and one last table: 225 multiplications per token. Between them come small steps such as [softmax](softmax.html).

## The official words
| They say | It means |
| **Matmul (matrix multiplication)** | Every row of the first table meets every column of the second one |
| **Linear layer** | A vector times a learned table of weights |
| **Tensor** | General word: a number, a vector, a matrix, or a stack of matrices |
| **Linear algebra** | The part of maths about vectors and matrices |

!! Matrix times vector is one dot product per row. The rows are learned questions about the vector.
!! The inner sizes must match: (a × b) times (b × c) gives (a × c).
!! A forward pass costs about two FLOP per parameter and token.

?? What does one row of a weight matrix do?
It makes a dot product with the input vector, so it answers one learned question about it.
?? Which shape has the result of (10 × 4096) times (4096 × 1024)?
10 × 1024.
?? How many FLOP does a 1,000 × 2,000 matrix need for one vector?
About 2 × 1,000 × 2,000 = 4 million.
?? Why can many vectors be handled at the same time?
Each column of the second matrix is independent, so the card can calculate them side by side.
?? About how much work is one token for a 70B model?
About 140 billion FLOP: one multiplication and one addition for each parameter.
