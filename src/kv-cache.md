title: KV cache: never calculate the same thing twice
sum: The most important idea of LLM inference. What is saved, why it may be saved, and what it costs. After this page you can explain it in two minutes.
words: kv cache key value cache attention reuse recompute quadratic linear past key values autoregressive memory trade-off interview explain
---
The model writes [one token per pass](prefill-decode.html). To write token 101 it must look back at tokens 1 to 100. The simple program calculates all 100 again, each time. That is a lot of work for nothing. The **KV cache** is a notebook in which the model keeps what it has already calculated.

> ex: The interpreter with note cards|An interpreter listens to a long speech. After each sentence somebody asks a question about it. Without notes they would have to play the whole recording again every time. So they write a small card for each sentence: on top a **headline** (what is it about?), below the **content**. For a question they only look through the headlines and read the cards that fit. Key and value are the headline and the content.

## Remember attention
Every token makes [three vectors](query-key-value.html): a **query** (what am I looking for?), a **key** (what am I about?) and a **value** (what do I tell?). A new token compares its query with the keys of all earlier tokens and takes a mix of their values.

So for a new token we need:

- its **own** query, key and value: new work,
- the **keys and values of all earlier tokens**: were these not calculated before?

::cells Without a cache: every round starts at the beginning (red = calculated)
row Round 1: The:hot, soup:hot, burned:hot
row Round 2: The:hot, soup:hot, burned:hot, because:hot
row Round 3: The:hot, soup:hot, burned:hot, because:hot, Ben:hot
row Round 4: The:hot, soup:hot, burned:hot, because:hot, Ben:hot, forgot:hot
::

::cells With a cache: only the new token is calculated (grey = read from the notebook)
row Round 1: The:hot, soup:hot, burned:hot
row Round 2: The:dim, soup:dim, burned:dim, because:hot
row Round 3: The:dim, soup:dim, burned:dim, because:dim, Ben:hot
row Round 4: The:dim, soup:dim, burned:dim, because:dim, Ben:dim, forgot:hot
::

## Why is that allowed?
Saving is only correct if the old numbers never change. They do not, and the reason is the [causal mask](causal-mask.html): a token looks only to the left. "Soup" was calculated from "The soup". Whatever comes later, "soup" never sees it. So its key and its value are the same in round 1 and in round 1,000.

::matrix Who looks at whom: the old rows stay the same when a token is added
[round 1] tight
cols: The, soup, burned
rows: The, soup, burned
:ok, :dim, :dim
:ok, :ok, :dim
:ok, :ok, :ok
op →
[round 2] tight
cols: The, soup, burned, because
rows: The, soup, burned, because
:ok, :dim, :dim, :dim
:ok, :ok, :dim, :dim
:ok, :ok, :ok, :dim
:hot, :hot, :hot, :hot
note: Green: looked at in round 1 already. Red: the only new work.
::

This is the point that many people forget in interviews: **the cache works because of the causal mask**. In a model like BERT, where words also look to the right, every new word changes all others, and nothing could be saved.

## One step with the cache
::flow What happens in one block for the new token "because"
new token:c@0,0 | q, k, v:s@1,0 | add k and v:p@2,0
q × all keys:hl@1,1 | KV cache:db@2,1
mix of the values:ok@1,2 | next part:x@2,2
new token > q, k, v
q, k, v > add k and v: k, v
q, k, v > q × all keys: q
add k and v > KV cache
KV cache > q × all keys: 4 keys
KV cache > mix of the values: 4 values
q × all keys > mix of the values: shares
mix of the values > next part
::

::matrix The same with small numbers: one query against four keys
[q]
1:hot, 1:hot
op × keys
[saved keys]
rows: The, soup, burned, because
1:dim, 0:dim
0:dim, 2:dim
1:dim, 1:dim
2:hot, 1:hot
op =
[shares]
0.11
0.22
0.22
0.45
op × values
[saved values]
1:dim, 0:dim
0:dim, 1:dim
2:dim, 2:dim
4:hot, 0:hot
op =
[result]
2.35:ok, 0.66:ok
note: Red: calculated in this round. Grey: read from the cache. The scores were divided by √2 before softmax.
::

**Why is the query not saved?** Because nobody asks for it again. The query of "soup" was used once, when "soup" was the new token. Only keys and values are read by later tokens. This is a popular question.

## What you win
Without a cache the work for an answer grows with the **square** of its length. With a cache it grows in a straight line.

::curve Tokens calculated for an answer (after a question with 100 tokens)
x: length of the answer in tokens
y: thousand tokens
xr: 0, 1000
yr: 0, 600
xt: 0=0, 250=250, 500=500, 750=750, 1000=1000
yt: 0=0, 200=200, 400=400, 600=600
line without cache [hot]: 0 0, 100 15, 200 40, 300 75, 400 120, 500 175, 600 240, 700 315, 800 400, 900 495, 1000 599.5
line with cache [good]: 0 0.1, 500 0.6, 1000 1.1
mark 1000 599.5 al: 599,500
mark 1000 1.1 al: 1,099
::

For 1,000 tokens after a question with 100 tokens that is 599,500 against 1,099 calculated tokens: about 545 times less work. The result is the same text. The cache changes the speed, not the answer.

## What it costs
Nothing is free. The notebook lies in the memory of the card, for **every block** and for every token of every user.

::stack The notebook of one chat with Llama 3.1 8B
cols: What | Size
{plain} One token, one block | 8 keys and 8 values with 128 numbers each
{plain} One token, all 32 blocks | 131,072 bytes
{warm} 8,192 tokens | 1.07 GB
{hot} 131,072 tokens, the longest text | 17.2 GB, more than the model itself (16.1 GB)
::

So we swap calculating for memory. That is why the next lessons are about memory: [how to calculate the size](kv-cache-size.html), how to [share it between users](prefix-caching.html), how to [store it without gaps](paged-attention.html), and how to [make it smaller](mqa-gqa-mla.html).

## The life of a cache
::steps From birth to deletion
Prefill | all tokens of the question write their keys and values | born full
Decode | each step reads everything and adds one row | grows
End token | the answer is finished | normally deleted
Next question | the old text comes again: the cache could be reused | [prefix caching](prefix-caching.html)
::

> warn: One changed letter|The key and value of a token depend on everything to its left. If one token at the beginning changes, for example the date in the system prompt, everything after it is worthless and must be calculated again.

**And in training?** There is no KV cache. The whole text is known, so one pass handles all tokens at the same time.

> tip: Say it like this in an interview|"When a decoder generates, each new token attends to all previous ones. Their keys and values cannot change, because the mask is causal. So we store them and compute only the query, key and value of the new token. The work per token becomes linear instead of repeating the whole prefix. The price is memory: two times layers times KV heads times head size times bytes, for every token of every user."

## The official words
| They say | It means |
| **Recomputation** | Calculating again what was calculated before |
| **Quadratic cost** | Twice the text, four times the work |
| **Memory for compute trade-off** | You pay with memory and save calculating |
| **past_key_values** | The name of the cache in Hugging Face Transformers |

!! The KV cache keeps the keys and values of all earlier tokens, so each step calculates only the new token.
!! It is correct because of the causal mask: old tokens never see new ones, so their keys and values never change.
!! It swaps calculating for memory: about 131 KB per token for Llama 3.1 8B.

?? Which vectors are saved, and which one not?
Keys and values. The query is used only once, when its token is new.
?? Why does the cache not change the answer?
The saved numbers are exactly those that would be calculated again.
?? Why would this not work in BERT?
There, words also look to the right. A new word changes all earlier vectors.
?? What limits the use of the cache?
Memory. It grows with the length of the text, the number of blocks and the number of users.
?? You change the first word of a long prompt. What is left of the cache?
Nothing. All later keys and values depend on this word.
