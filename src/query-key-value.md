title: Query, key, value: attention with real numbers
sum: The full calculation for three words, with numbers you can check by hand. After this page you can write the famous formula on a whiteboard and explain each part of it.
words: query key value qkv scaled dot product attention formula softmax sqrt dk matrices wq wk wv self-attention step by step numpy code
---
You know the [idea](attention-idea.html): each token asks, compares and mixes. Now we do it with numbers. For this, each token gets **three** new vectors, made from its old one:

- the **query** Q: what am I looking for?
- the **key** K: what can others find in me?
- the **value** V: what do I give if somebody listens to me?

> ex: A market hall|You walk through a hall with a shopping list: that is your query. Every stall has a sign: its key. You compare your list with the signs. Where it fits, you take the goods: the value. The sign is not the goods. That is why key and value are two different things.

## Where the three vectors come from
From three learned [matrices](matrices.html): one for queries, one for keys, one for values. They are the same for all tokens of the text.

::flow One token vector becomes three
Vector of a token:c@0,1 | × W_Q:s@1,0 | × W_K:s@1,1 | × W_V:s@1,2
Query:hl@2,0 | Key:cache@2,1 | Value:ok@2,2
Vector of a token > × W_Q
Vector of a token > × W_K
Vector of a token > × W_V
× W_Q > Query
× W_K > Key
× W_V > Value
::

These three tables are what the model **learns**. In them stands how to ask and what to offer.

## The example: "soup burned it"
Only three tokens, and only two numbers per vector. Say the three matrices gave these results:

::matrix Queries, keys and values of the three tokens
[Q | looks for]
rows: soup, burned, it
1, 0
0, 1
2:hot, 1:hot
op ,
[K | offers]
rows: soup, burned, it
2:cool, 1:cool
0:cool, 1:cool
1:cool, 0:cool
op ,
[V | gives]
rows: soup, burned, it
4:ok, 0:ok
1:ok, 3:ok
0:ok, 1:ok
::

We calculate the new content for "it".

### Step 1: compare
The query of "it" is (2, 1). Take the dot product with every key.

::steps Three scores for "it"
with soup (2, 1) | 2 × 2 + 1 × 1 | 5
with burned (0, 1) | 2 × 0 + 1 × 1 | 1
with itself (1, 0) | 2 × 1 + 1 × 0 | 2
::

### Step 2: make the scores smaller
Divide by the root of the vector length. Here the length is 2, and √2 is 1.41. The scores become 3.54, 0.71 and 1.41. Why this is done comes below.

### Step 3: softmax
[Softmax](softmax.html) makes shares of 100% from them.

### Step 4: mix the values
::matrix From scores to the new vector of "it"
[score]
rows: soup, burned, it
5:hot
1
2
op ÷ 1.41
[smaller]
3.54
0.71
1.41
op softmax
[weight] heat max=1
0.85
0.05
0.10
op × V =
[new content]
3.44:ok, 0.25:ok
note: 0.85 × (4, 0) + 0.05 × (1, 3) + 0.10 × (0, 1) = (3.44, 0.25)
::

The value of soup was (4, 0). The new content of "it" is (3.44, 0.25): nearly the same. The word "it" now means the soup.

## All tokens at once: the formula
Nobody calculates one token after the other. You put all queries into one matrix Q, all keys into K, all values into V. Then the whole step is one line, the most famous formula of this field:

**Attention(Q, K, V) = softmax(Q × Kᵀ / √d) × V**

::note Read the formula from the inside to the outside
Q × Kᵀ || compare every query with every key: all scores at once
/ √d || keep the scores small. d is the length of one key
softmax( ) || turn each row of scores into shares of 100%
× V || mix the values with these shares
::

::matrix Q × Kᵀ gives all nine scores in one multiplication
[Q | 3 × 2]
rows: soup, burned, it
1, 0
0, 1
2:hot, 1:hot
op ×
[Kᵀ | 2 × 3]
cols: soup, burned, it
2:cool, 0, 1
1:cool, 1, 0
op =
[scores | 3 × 3]
cols: soup, burned, it
2, 0, 1
1, 1, 0
5:hot, 1, 2
note: The last row is what we calculated by hand: 5, 1, 2.
::

## Why divide by √d?
A dot product is a sum. With 128 numbers per vector the sum has more parts, so the scores get larger. Large scores make softmax extreme: one token gets 100%, all others 0%. Then the model can hardly learn, because small changes have no effect any more.

::matrix Six scores with 128 numbers per vector, without and with dividing
[score]
17.3
8.7
1.3
-16.4
-18.5
-21.5
op softmax
[chance] heat max=1
1.000
0.000
0.000
0.000
0.000
0.000
op or ÷ 11.3 =
[score]
1.53
0.77
0.11
-1.45
-1.63
-1.90
op softmax
[chance] heat max=1
0.54
0.26
0.13
0.03
0.02
0.02
::

Dividing by √128 = 11.3 brings the scores back to a normal size, whatever the length of the vectors is.

## The same in Python
```python
import numpy as np

def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def attention(Q, K, V):
    scores = Q @ K.T / np.sqrt(K.shape[1])     # compare every query with every key
    weights = softmax(scores)                  # each row adds up to 1
    return weights @ V, weights                # mix the values

Q = np.array([[1, 0], [0, 1], [2, 1]])
K = np.array([[2, 1], [0, 1], [1, 0]])
V = np.array([[4, 0], [1, 3], [0, 1]])
new, weights = attention(Q, K, V)
print(weights[2].round(2))                     # [0.85 0.05 0.1 ]
print(new[2].round(2))                         # [3.44 0.25]
```

## Three things that people ask
::stack Common questions in interviews
cols: Question | Answer
{plain} Why not use the token vector itself instead of Q, K and V? | Looking for something and offering something are different jobs. "it" looks for a noun but is not one
{plain} Is it the same as a search in a dictionary? | Nearly. A dictionary gives **one** value for an exact key. Attention gives a mixture of all values, by how well the keys fit
{plain} Why "self"-attention? | Queries, keys and values all come from the same text. In [cross-attention](encoder-decoder.html) the queries come from another one
::

> tip: One sentence for each letter|Q asks, K is the label, V is the content. Keys and values of old tokens never change while a model writes. So they can be saved. That is the whole idea of the [KV cache](kv-cache.html).

## The official words
| They say | It means |
| **Scaled dot-product attention** | The official name of the whole formula |
| **d_k** | The length of a key. Its root is the divisor |
| **Attention weights** | The shares after softmax |
| **Linear projection** | A vector times a learned table |

!! Attention(Q, K, V) = softmax(Q × Kᵀ / √d) × V: compare, turn into weights, mix the values.
!! Queries, keys and values are the token vector multiplied by three learned matrices.
!! The division by √d keeps the scores small, so that softmax does not become all or nothing.

?? What is the difference between a key and a value?
The key is used only for comparing. The value is the content that is handed over when the comparison fits.
?? Which shape has Q × Kᵀ for 100 tokens?
100 × 100: one score for every pair of tokens.
?? Which parts of attention are learned?
The matrices W_Q, W_K and W_V, and one more that mixes the results of the heads. The formula itself has nothing to learn.
?? What happens without the division by √d?
With long vectors the scores get large, softmax gives nearly 100% to one token, and learning becomes very slow.
?? What does "self" mean in self-attention?
Queries, keys and values come from the same sequence.
