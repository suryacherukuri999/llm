title: Embeddings: numbers that carry meaning
sum: Token number 9059 says nothing about a cat. So the first table of the model gives every token a long list of numbers, and words with similar meaning get similar lists. All examples here come from the real table of GPT-2.
words: embedding vector lookup table one-hot word2vec similarity cosine king queen semantic space dimension tied embeddings static contextual item2vec representation learning cold start
---
After the [tokenizer](tokens.html) a text is a row of numbers such as 976, 9059, 10139. But these are only names, like house numbers. 9059 is not "larger" than 976 in any useful sense. The model needs something it can calculate with. So each token gets a list of numbers that describes it: its **embedding**.

> ex: A row of slide controls|A music studio has a desk with many slides: bass, treble, echo. Two songs that sound alike have similar positions of the slides. An embedding is the position of thousands of such slides for one word. But nobody has written a name on the slides. The model found out by itself what each one is good for.

## It is only a table
The model keeps one row for every token of its vocabulary. "Making the embedding" means: go to the right row and copy it.

::matrix Token 9059 picks row 9059
[embedding table | one row per token]
cols: 1, 2, 3, ..., 4096
rows: 9058, 9059, 9060
0.12:dim, -0.40:dim, 0.05:dim, ...:dim, 0.31:dim
0.70:hot, 0.21:hot, -0.33:hot, ...:hot, 0.08:hot
-0.02:dim, 0.55:dim, 0.19:dim, ...:dim, -0.47:dim
op copy
[vector of " cat"]
0.70:hot
0.21:hot
-0.33:hot
...:hot
0.08:hot
::

::bars Size of this table (16 bits per number)
Llama 3.1 8B: 128,256 × 4,096 | 1.05 GB | 1.05
Llama 3.1 70B: 128,256 × 8,192 | 2.1 GB | 2.1 | hot
::

> note: One-hot, the old way|Before, each word was a list with as many places as there are words: all zeros and a single one. Such a list is huge, and every word is equally far from every other. "Cat" is as strange to "dog" as to "Monday". An embedding is short and has meaning in it.

## Similar words, similar numbers
These are real numbers. For six words we took their rows from the table of GPT-2 and compared them with the [cosine](vectors.html). 1 means the same direction.

::matrix How similar are the rows? Real cosine values from GPT-2
[cosine] heat max=1
cols: cat, dog, car, truck, Monday, Tuesday
rows: cat, dog, car, truck, Monday, Tuesday
1.00, 0.55, 0.38, 0.27, 0.22, 0.19
0.55, 1.00, 0.42, 0.33, 0.26, 0.27
0.38, 0.42, 1.00, 0.54, 0.23, 0.23
0.27, 0.33, 0.54, 1.00, 0.33, 0.33
0.22, 0.26, 0.23, 0.33, 1.00, 0.89
0.19, 0.27, 0.23, 0.33, 0.89, 1.00
note: Three pairs belong together: the animals, the vehicles and the days.
::

Nobody told GPT-2 what a dog is. It only had to guess next words. "The ___ is hungry" works with cat and with dog, so both rows were pushed in the same direction, again and again.

::steps How the numbers are found
Start | Every row is filled with random numbers | no meaning
Guess the next word | A row is used in millions of sentences | the guess is wrong
Correct a little | Rows that would have helped are moved a bit | [gradient descent](gradient-descent.html)
After trillions of tokens | Words used in the same way have similar rows | meaning
::

This idea became famous with **Word2vec** (Google, 2013). It learned only such a table and nothing else, by guessing the neighbours of a word.

## Directions have a meaning too
Take the row of Paris, subtract France, add Germany. Which row is the closest to the result, among 28 words that we tried? Berlin, with a cosine of 0.67. The step from a country to its capital is nearly the same direction each time.

::map The step from country to capital is the same direction (drawn in 2D)
size: 100, 58
px: 560
dot 18 44 b: France
dot 32 16 a: Paris
dot 62 48 b: Germany
dot 76 20 [hot] a: Berlin
path [good]: 18 44, 32 16
path [good]: 62 48, 76 20
text 40 34 r: the same step
::

And king − man + woman lands nearest to queen (0.71). Such games do not always work, but they show that the space has an order.

## One word, two meanings
"Bank" has only one row, but two meanings. In GPT-2 this row is as close to "river" (0.40) as to "money" (0.39). So the table alone is not enough.

::flow The table gives the start, the blocks add the context
bank:c@0,0 | Row of the table:s@1,0 | Between money and river:p@2,0
Money sense:ok@0,1 | Transformer blocks:hl@1,1 | she paid at the bank:t@2,1
bank > Row of the table
Row of the table > Between money and river
Between money and river > Transformer blocks
Transformer blocks > Money sense
she paid at the bank > Transformer blocks: neighbours
::

The first row is called a **static** embedding: always the same. After the first blocks the list of numbers depends on the neighbours. Then it is a **contextual** embedding. How the neighbours do that is the story of [attention](attention-idea.html).

## The way back at the end
At the end of the model there is a vector again. It is compared with one row per token, by dot product. The token whose row fits best gets the highest score. Some small models use the **same** table at the start and at the end (**tied embeddings**). That saves memory: Qwen2.5-0.5B does it, and without this trick it would be about a quarter larger.

::flow The table at the start and the table at the end
Token number:c@0,0 | First table:db@1,0 | Vector:p@2,0
Score for every token:ok@0,1 | Last table:db@1,1 | Transformer blocks:hl@2,1
Token number > First table: pick a row
First table > Vector
Vector > Transformer blocks
Transformer blocks > Last table: compare with all rows
Last table > Score for every token
::

## Not only words
Everything that has a number can get a row: a film, a product, a user. This is how recommendation systems work. Two films are close if the same people watch them.

::stack Embedding tables outside of language models
cols: Rows | They are close if | Size with 100 numbers of 4 bytes each
{plain} 1 million films | the same people watch them | 0.4 GB
{plain} 100 million users | they like similar things | 40 GB
{plain} 1 billion products | people buy them together | 400 GB, spread over many machines
::

The weak point is a **cold start**: a new film has no row yet, because nobody has watched it. Then you calculate a first row from its description. And whole sentences or documents can get one vector too. That is the basis of [search by meaning](vector-search.html).

## In Python
```python
import numpy as np

vocab = {"cat": 0, "dog": 1, "car": 2}
table = np.array([[0.9, 0.8, 0.1],        # one row per word (learned, here invented)
                  [0.8, 0.9, 0.2],
                  [0.1, 0.2, 0.9]])

def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

cat, dog, car = (table[vocab[w]] for w in ("cat", "dog", "car"))   # only a lookup
print(round(cosine(cat, dog), 2), round(cosine(cat, car), 2))      # 0.99 0.3
```

## The official words
| They say | It means |
| **Semantic similarity** | Near in meaning, measured by the angle between two vectors |
| **Representation** | The numbers with which the model describes a thing |
| **Embedding dimension** | How many numbers each token gets, here 4,096 |
| **Embedding matrix (lookup table)** | The table with one row for each token |
| **Contextual embedding** | The vector of a word after it has seen its neighbours |

!! An embedding is a learned list of numbers for each token. Getting it is only a table lookup.
!! Words that are used in the same way end up with similar vectors, although nobody told the model.
!! The table gives a static start. Attention then makes the vector depend on the context.

?? Why can the model not use the token number itself?
The number is only a name. A larger number does not mean more of anything, and near numbers are not near in meaning.
?? How does the model get the embedding of a token?
It copies the row with the number of the token from a table.
?? What are tied embeddings?
The table at the start and the table at the end are the same. That saves memory, above all in small models.
?? Why has the row of "bank" a problem?
The table has only one row for both meanings. The blocks after it must find out from the neighbours which one is meant.
?? How large is an embedding table with 128,256 rows, 4,096 numbers and 2 bytes per number?
128,256 × 4,096 × 2 bytes, about 1.05 GB.
