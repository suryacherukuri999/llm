title: Attention: every word asks the others
sum: Attention is a weighted average. Each token decides how much it wants from every other token, and mixes their contents. Here you get the idea with pictures, before the formulas come.
words: self-attention mechanism weights context weighted average pronoun resolution looks at tokens relevance contextual heatmap soft lookup
---
A word alone means little. "It" can be anything. "Light" can be a lamp or the opposite of heavy. You understand words because you look at the others around them. **Attention** is the part of the model that does this looking. It is the most important idea of the whole course, so we go slowly.

> ex: A question to the whole table|Eight people sit at dinner. You ask: "Does anyone know a good dentist?" Everyone hears it. Two people know something, one a lot. You listen mostly to that one, a bit to the other, hardly to the rest. After that you know more than before. Attention is one such round, and **every** token asks its own question at the same time.

## What it does for one word
Take the sentence "The soup burned because Ben forgot it". When you read "it", you think of the soup at once. The model does the same: it gives every word a **weight**.

::arcs The word "it" looks at the others (example weights)
words: The, soup, burned, because, Ben, forgot, it
from 6: 0 0.02, 1 0.55 hot, 2 0.10, 3 0.03, 4 0.08, 5 0.12, 6 0.10
label: thick line = large weight. All weights together are 1
::

A different word asks a different question. "Forgot" wants to know who forgot, and what.

::arcs The word "forgot" looks for a person
words: The, soup, burned, because, Ben, forgot, it
from 5: 0 0.02, 1 0.20, 2 0.08, 3 0.10, 4 0.48 hot, 5 0.12
label: it cannot see "it", because that word comes later
::

## The weights mix the contents
Each word brings a content: a list of numbers. The new list for "it" is the mixture: 55% of soup, 12% of forgot, 10% of burned, and so on. To see it, look at only two numbers per word.

::matrix The new vector of "it" is a weighted average (small words left out)
[weight]
rows: soup, forgot, burned, itself, Ben
0.55:hot
0.12
0.10
0.10
0.08
op ×
[content]
cols: food, person
9:hot, 0
2, 3
6, 0
0, 0
0, 9
op =
[new "it"]
cols: food, person
5.8:hot, 1.1
note: 0.55 × 9 + 0.12 × 2 + 0.10 × 6 = 5.8. The word "it" now carries "food".
::

Before the step "it" was an empty word. After the step its list of numbers says: something with food. Every later part of the model can use that.

::flow What changed for "it"
it:c@0,0 | Attention:hl@1,0 | it, meaning the soup:ok@2,0
All words before it:db@1,1
it > Attention: asks
All words before it > Attention: answer
Attention > it, meaning the soup: old + new
::

The old vector is not thrown away. The mixture is **added** to it. So the token stays itself and learns something new.

## All words at the same time
Every token makes its own row of weights. Together they form a table: the row is the one who looks, the column is the one who is looked at.

::matrix One attention table: each row adds up to 1
[who looks at whom] heat max=1
cols: The, soup, burned, because, Ben, forgot, it
rows: The, soup, burned, because, Ben, forgot, it
1.00, :gap, :gap, :gap, :gap, :gap, :gap
0.35, 0.65, :gap, :gap, :gap, :gap, :gap
0.05, 0.70, 0.25, :gap, :gap, :gap, :gap
0.05, 0.25, 0.50, 0.20, :gap, :gap, :gap
0.05, 0.15, 0.15, 0.25, 0.40, :gap, :gap
0.02, 0.20, 0.08, 0.10, 0.48, 0.12, :gap
0.02, 0.55, 0.10, 0.03, 0.08, 0.12, 0.10
note: The upper right is empty: nobody may look at words that come later.
::

Why this empty corner is needed is the topic of the lesson on the [causal mask](causal-mask.html).

## How does a token know whom to listen to?
By comparing. Each token writes down what it is **looking for**. Each token also writes down what it **has to offer**. If the two fit, the weight is large. The comparison is the [dot product](vectors.html), and [softmax](softmax.html) turns the scores into weights.

::steps Attention in four steps
Ask | Every token makes a query: what am I looking for? | for example: a thing
Compare | The query is compared with the key of every earlier token | dot product
Share out 100% | Scores become weights | softmax
Mix | The contents of the others are added up by weight | the new vector
::

The next lesson does these steps with real numbers: [query, key, value](query-key-value.html).

## Again and again
One round is not enough. After the first block, "it" knows that it is a soup. In the second block "forgot" can look at "it" again and learn that a soup was forgotten. A model has 32, 61 or more such blocks in a row. In each of them, each token looks several times in parallel, with different questions ([many heads](multi-head.html)).

::cells What a word may collect from block to block (simplified)
row Block 1: neighbours:cool, who stands where:cool
row Block 2 to 5: grammar:cool, what belongs together:cool
row Block 6 to 25: meaning:warm, facts:warm, who did what:warm
row Last blocks: which word comes next:hot
::

> warn: Nobody programmed this|No person wrote that "it" should look at "soup". The model found such patterns because they help to guess the next word. In a real model many heads do things that we cannot name so nicely.

## What it costs
If a text has n tokens, each one compares itself with all others: n × n comparisons. With twice the text, four times the comparisons.

::bars Comparisons in one table (without the empty half)
1,000 tokens | 0.5 million | 0.5 | good
2,000 tokens | 2 million | 2
4,000 tokens | 8 million | 8
8,000 tokens | 32 million | 32 | hot
::

This is the reason why long texts are expensive, and why there are lessons about [FlashAttention](flash-attention.html) and [long context](long-context.html).

## The official words
| They say | It means |
| **Self-attention** | The words of one text look at each other |
| **Attention mechanism** | The official name for this looking back and mixing |
| **Soft lookup** | You get not one entry but a mix of all, by how well they fit |
| **Contextual representation** | The vector of a word after it has collected from the others |
| **Coreference (pronoun resolution)** | Finding out whom "it" or "she" means |
| **Attention heatmap** | A picture of the shares. A strong colour means a large share |

!! Attention gives each token a weighted average of the contents of the other tokens.
!! The weights come from comparing what a token looks for with what the others offer.
!! The result is added to the old vector, so the token keeps its meaning and gains context.

?? What do the attention weights of one token add up to?
To 1, because they come out of a softmax.
?? What happens to the old vector of a token?
It stays. The mixture from attention is added to it.
?? Why is one block not enough?
In each block tokens can use what others have learned in the block before. Harder relations need several rounds.
?? How does the number of comparisons grow with the length?
With the square: twice as many tokens need four times as many comparisons.
?? Who decided that "it" looks at "soup"?
Nobody. The pattern was learned, because it helps to guess the next word.
