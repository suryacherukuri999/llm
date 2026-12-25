title: Long context: windows, sparse attention and other savings
sum: Models read a million tokens today. Normal attention would need minutes for that. Which tokens can be skipped, how models remember what is far away, and why "it fits" does not mean "it is understood".
words: long context sliding window attention sparse attention attention sink streamingllm longformer dsa native sparse attention csa hca ring attention context parallel lost in the middle million tokens quadratic needle haystack
---
A book has about 130,000 tokens, the code of a program easily a million. Many models of 2026 accept that much. But normal attention compares every token with every earlier one: twice the text means four times the work. This page shows the tricks behind the large numbers.

> ex: A party|With five guests everybody talks to everybody. With 500 guests that is impossible. So people talk mainly with their neighbours, a few know everybody, and important news travels from group to group. Long-context models do the same.

## Four problems of a long text
::stack What grows with the length n?
cols: Problem | How it grows | Answer
{hot} Calculating attention while reading | n × n | look at fewer tokens (this page)
{warm} [KV cache](kv-cache-size.html) | n | windows, [MLA](mqa-gqa-mla.html), [compression](kv-compression.html)
{tcp} [Positions](rope.html) that were never trained | n | stretch RoPE, train with long texts
{app} Finding the right place | gets harder | training, and good [context work](context-window.html)
::

How bad is n × n? For Llama 3.1 8B on one H100 at half of its top speed:

::bars Seconds to read one text
1,000 tokens | 0.03 s | 0.03 | good
10,000 tokens | 0.4 s | 0.36 | good
100,000 tokens | 8.3 s | 8.33 | warm
131,072 tokens | 13 s | 13.1 | hot
::

From 10,000 to 100,000 tokens (10 times more) the time grows 23 times. Below about 57,000 tokens the [feed-forward part](feed-forward.html) needs most of the time. Above it attention does. With 1 million tokens it would be 95% of the work, and more than 9 minutes.

## Look at fewer tokens
::matrix Who may look at whom? (one row = one token, green = looks at it)
[full] tight
:ok, , , , , , 
:ok, :ok, , , , , 
:ok, :ok, :ok, , , , 
:ok, :ok, :ok, :ok, , , 
:ok, :ok, :ok, :ok, :ok, , 
:ok, :ok, :ok, :ok, :ok, :ok, 
:ok, :ok, :ok, :ok, :ok, :ok, :ok
op or
[window of 3] tight
:ok, , , , , , 
:ok, :ok, , , , , 
:ok, :ok, :ok, , , , 
, :ok, :ok, :ok, , , 
, , :ok, :ok, :ok, , 
, , , :ok, :ok, :ok, 
, , , , :ok, :ok, :ok
op or
[window + best ones] tight
:ok, , , , , , 
:ok, :ok, , , , , 
:ok, :ok, :ok, , , , 
:warm, :ok, :ok, :ok, , , 
, :warm, :ok, :ok, :ok, , 
:warm, , , :ok, :ok, :ok, 
:warm, , :warm, , :ok, :ok, :ok
note: Yellow: tokens far away that were chosen because they fit the question of this token.
::

**Sliding window.** Each token looks only at the last few thousand tokens. The work grows in a straight line, and the cache stops growing: what falls out of the window is deleted.

Is everything outside lost? Not completely. Each block passes information on. What token 1 told token 3 in block 1, token 3 can tell token 5 in block 2:

::cells With a window of 3 the news of "a" travels two places per block
row Block 1: a:hot, b:warm, c:warm, d, e, f, g
row Block 2: a:hot, b:warm, c:warm, d:warm, e:warm, f, g
row Block 3: a:hot, b:warm, c:warm, d:warm, e:warm, f:warm, g:warm
::

But a message that goes through many mouths becomes unclear. So most models **mix**: many blocks with a small window, and a few blocks that see everything.

::bars KV cache for 100,000 tokens in Gemma 4 31B (60 blocks, BF16)
If all blocks saw everything | 98 GB | 98.3 | hot
Real: 50 blocks with a window of 1,024 tokens, 10 see everything | 17 GB | 17.2 | good
::

gpt-oss does the same: every second block has a window of only 128 tokens.

## Sparse attention: choose the important ones
A window is blind for a far, but important place. **Sparse attention** adds a quick search. DeepSeek-V3.2 (2025) does it like this:

::flow One token reads a text with 100,000 tokens
New token:c@0,0 | Tiny search over all old tokens:s@1,0 | Best 2,048 places:p@2,0
result:ok@1,1 | Real attention only on them:hl@2,1
New token > Tiny search over all old tokens
Tiny search over all old tokens > Best 2,048 places: scores
Best 2,048 places > Real attention only on them
Real attention only on them > result
::

The search is a very small attention with short vectors, cheap enough for all places. DeepSeek-V4 (2026) goes further. It also squeezes the cache: in some blocks 4 neighbours become one entry, in others 128. For 1 million tokens it needs about 10% of the cache of V3.2.

## The strange first token
What happens if you simply delete old tokens from the cache of a normal model? The text breaks down as soon as the **first** tokens are gone, even if they were unimportant. The reason: softmax must give away 100% in total. If nothing fits, the heads give their share to the first token, like people who look at the floor in a boring talk. It is an **attention sink**.

::cells StreamingLLM (2023): keep the first four tokens and the last ones
row Broken: t1:gap, t2:gap, t3:gap, t4:gap, ...:gap, t997:ok, t998:ok, t999:ok
row Works: t1:hot, t2:hot, t3:hot, t4:hot, ...:gap, t997:ok, t998:ok, t999:ok
note: Four extra tokens are enough, and the model can talk on for millions of tokens. But it forgets everything between.
::

## One text on many cards
If a text is too long for one card, you can cut it into pieces and give one piece to each card. In **ring attention** the cards stand in a circle: each calculates with its own queries, and the keys and values travel around until everybody has seen everything.

::flow Four cards share a text with 1 million tokens
Card 1, tokens 1 to 250k:s@0,0 | Card 2, up to 500k:s@1,0
Card 4, up to 1M:s@0,1 | Card 3, up to 750k:s@1,1
Card 1, tokens 1 to 250k > Card 2, up to 500k: keys, values
Card 2, up to 500k > Card 3, up to 750k
Card 3, up to 750k > Card 4, up to 1M
Card 4, up to 1M > Card 1, tokens 1 to 250k
::

## Long is not the same as understood
A model can accept a million tokens and still miss a sentence in the middle. A study in 2023 hid the right document at different places among 20 others. The models found it best at the beginning or the end:

::curve "Lost in the middle" (typical shape, not exact values)
x: place of the important text
y: right answers in %
xr: 1, 20
yr: 40, 80
xt: 1=first, 10=middle, 20=last
yt: 40=40, 60=60, 80=80
line right answers [hot]: 1 75, 3 65, 5 60, 10 54, 15 56, 18 60, 20 64
mark 10 54 b: worst in the middle
::

Newer models are much better, but questions that need **several** places at once are still hard. Two rules for practice:

1. Do not fill the window because you can. Send the ten best pages, not the whole book ([RAG](rag.html)). It is cheaper, quicker and often more correct.
2. Put the important things at the beginning or at the end.

> tip: Say it like this in an interview|"Three things grow: attention compute with n squared, the KV cache with n, and the difficulty of finding the right place. Sliding windows cap compute and cache, usually mixed with a few global layers. Sparse attention like DeepSeek's selects the top-k tokens with a cheap indexer. For the quality I would not trust the advertised window but test retrieval at different depths."

## The official words
| They say | It means |
| **Needle in a haystack** | A test: find one hidden sentence in a very long text |
| **Quadratic cost** | Twice the text, four times the work |
| **DeepSeek sparse attention (DSA)** | First a quick search, then real attention on the best 2,048 places |
| **Context parallelism** | Several cards share one long text, as in ring attention |
| **Effective context length** | How much the model uses well, often less than it accepts |

!! Reading grows with the square of the length, the cache in a straight line.
!! Windows look only at neighbours, sparse attention also at chosen far places. Good models mix them with blocks that see everything.
!! "Accepts 1 million tokens" does not mean "finds everything in it".

?? A text becomes 3 times longer. How much more attention work is there?
About 9 times.
?? Why does the cache of a sliding window not grow?
Keys and values that fall out of the window are never needed again and can be deleted.
?? What is an attention sink?
The first tokens, to which many heads give their share when nothing else fits. They must stay in the cache.
?? How can a model with windows still use far information?
Through several blocks step by step, and through a few blocks that see the whole text.
?? Where in a long prompt do you put the most important facts?
At the beginning or at the end.
