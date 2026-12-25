title: The KV cache in code
sum: We take the tiny GPT and remove its waste. Three small changes, the same text, and 82 times faster for a long answer. The best exercise for a coding interview.
words: kv cache implementation python numpy code from scratch past key values concatenate preallocate static cache rope offset mask coding interview bug
---
On the page [Tiny GPT](tiny-gpt.html) we built a model whose writing loop calculated all old letters again for every new one: 1,140 vectors to write 40 letters. Now we give it a [KV cache](kv-cache.html). Put the code of this page **below** the code of that page and run it.

> ex: The shopping list|You do not write the whole list again each time you remember one more thing. You add a line at the bottom. The cache is this list, and our three changes are: keep the paper, number the lines correctly, and write only the new line.

## The three changes
::stack What must change in the tiny GPT
cols: Function | Before | Now
{hot} attention | uses k and v of this call | puts the saved k and v in front and saves all of them
{warm} rope | counts places from 0 | starts at the place where the cache ends
{good} the writing loop | sends the whole text | sends the whole text once, then one letter at a time
::

## Change 1 and 2: attention with a memory
```python
def rope(x, start=0):                           # start = how many places are done
    n, d = x.shape[1:]
    a = (start + np.arange(n))[:, None] * 100.0 ** (-np.arange(0, d, 2) / d)
    out = np.empty_like(x)
    out[..., 0::2] = x[..., 0::2] * np.cos(a) - x[..., 1::2] * np.sin(a)
    out[..., 1::2] = x[..., 0::2] * np.sin(a) + x[..., 1::2] * np.cos(a)
    return out

def attention(x, W, cache):
    n, old = len(x), cache["k"].shape[1] if cache else 0
    cut = lambda m: (x @ m).reshape(n, H, D // H).transpose(1, 0, 2)
    q, k, v = rope(cut(W["q"]), old), rope(cut(W["k"]), old), cut(W["v"])
    if cache:                                   # put the saved rows in front
        k = np.concatenate([cache["k"], k], axis=1)
        v = np.concatenate([cache["v"], v], axis=1)
    cache["k"], cache["v"] = k, v               # and keep everything
    s = q @ k.transpose(0, 2, 1) / np.sqrt(D // H)
    s += np.triu(np.full((n, old + n), -np.inf), k=old + 1)
    return (softmax(s) @ v).transpose(1, 0, 2).reshape(n, D) @ W["o"]

def body(tokens, caches):
    x = embed[tokens]
    for W, cache in zip(layers, caches):        # every block has its own cache
        x = x + attention(norm(x), W, cache)
        x = x + np.maximum(0, norm(x) @ W["up"]) @ W["down"]
    return norm(x)
```

`old` is the number of tokens that are in the cache already. It is needed twice: for the angle in [RoPE](rope.html), and for the mask.

::note Shapes when the 10th letter arrives (9 letters are in the cache)
x: (1, 128) || only the new letter comes in
q: (4, 1, 32) || 4 heads, 1 query each
k from the cache: (4, 9, 32) || the 9 old keys
k after adding: (4, 10, 32) || old and new
s = q × k: (4, 1, 10) || one row of scores, not a square
result: (1, 128) || only the new letter goes on
::

::matrix The mask in three situations (green = may look, grey = may not)
[prefill, 4 letters] tight
rows: 1, 2, 3, 4
:ok, :dim, :dim, :dim
:ok, :ok, :dim, :dim
:ok, :ok, :ok, :dim
:ok, :ok, :ok, :ok
op or
[decode, 1 letter] tight
rows: 5
:ok, :ok, :ok, :ok, :ok
op or
[2 letters at once, 4 are saved] tight
rows: 5, 6
:ok, :ok, :ok, :ok, :ok, :dim
:ok, :ok, :ok, :ok, :ok, :ok
note: A single new letter needs no mask: everything to its left is allowed. The third case comes back in chunked prefill and in speculative decoding.
::

## Change 3: the loop
```python
def write_fast(start, n):
    out, done = [chars.index(c) for c in start], 0
    caches = [{} for _ in layers]               # one empty cache for each block
    for _ in range(n):
        new, done = out[done:], len(out)        # first round: all, then only one
        scores = body(np.array(new), caches)[-1] @ head
        out.append(int(scores.argmax()))
    return "".join(chars[i] for i in out)

print(write_fast("the cat s", 40))   # the cat sat on the mat. the dog sat on the rug. t
print(write_fast("the dog ", 40))    # the dog sat on the rug. the cat sat t the rug. t
```

It is **exactly** the same text as before, even with the same small mistake in the second line. That is the test for a correct cache: it may change the speed, never the result. The first round is [prefill, all others are decode](prefill-decode.html).

::cells What goes into the model in each round
row Round 1: t:hot, h:hot, e:hot, ␣:hot, c:hot, a:hot, t:hot, ␣:hot, s:hot
row Round 2: t:dim, h:dim, e:dim, ␣:dim, c:dim, a:dim, t:dim, ␣:dim, s:dim, a:hot
row Round 3: t:dim, h:dim, e:dim, ␣:dim, c:dim, a:dim, t:dim, ␣:dim, s:dim, a:dim, t:hot
note: Red goes through the model. Grey is only read from the cache.
::

## How much faster?
We measured both loops on a laptop:

::curve Time to write an answer with the tiny GPT
x: letters written
y: milliseconds
xlog
ylog
xr: 50, 800
yr: 3, 20000
xt: 50=50, 100=100, 200=200, 400=400, 800=800
yt: 10=10, 100=100, 1000=1000, 10000=10 000
line without cache [hot]: 50 17.3, 100 51.4, 200 251, 400 1560, 800 11999
line with cache [good]: 50 6.3, 100 13, 200 27.7, 400 61.9, 800 146
mark 800 11999 al: 12 seconds
mark 800 146 a: 0.15 s
::

For 50 letters the difference is small. For 800 letters it is 82 times. The longer the text, the more the cache helps.

## The mistake everybody makes once
What happens if you forget `old` in the two calls of `rope`? No error appears. Every new letter simply believes that it stands at place 0. The output becomes:

::note Without the start place
the cat sat t t t t t t t t t t t the the t the t || wrong angles: the model does not know where it is
the cat sat on the mat. the dog sat on the rug. t || correct
::

This is a typical question in interviews: "Your text is fine for the first token and then becomes nonsense. Why?" The first token comes from prefill, where the places were right. Everything from decode is wrong, so look at the **positions** and at the **mask**.

## How real engines do it
Our code glues a new row to the end with `concatenate`. That creates a new, bigger array and **copies all old rows** in every step. Real engines reserve the memory before and write into the next free row.

::cells Append or reserve
row Append, step 1: k1:dim, k2:dim, k3:dim, new:hot
row Append, step 2: copy:hot, copy:hot, copy:hot, copy:hot, new:hot
row Reserve, step 1: k1:dim, k2:dim, k3:dim, new:ok, free:gap, free:gap
row Reserve, step 2: k1:dim, k2:dim, k3:dim, k4:dim, new:ok, free:gap
note: With reserved memory nothing is ever copied. But you must know how much to reserve.
::

```python
room = np.empty((H, 64, D // H))       # reserved memory for 64 letters
used = 9                               # 9 rows are filled
k_new = np.ones((H, 1, D // H))        # the key of the new letter
room[:, used:used + 1] = k_new         # write into the next free row, copy nothing
used += 1
k_all = room[:, :used]                 # what attention looks at
print(k_all.shape)                     # (4, 10, 32)
```

How much should be reserved when nobody knows the length of the answer? For a long time programs reserved the maximum and wasted most of it. The clever solution is called [paged attention](paged-attention.html).

## Exercises
1. Print `caches[0]["k"].shape` after each round. The middle number grows by one.
2. Write a function that continues a chat: call `body` with a second question while the cache is still full. You need no new code.
3. Count the bytes: 2 blocks × 2 (k and v) × 4 heads × 32 numbers × 8 bytes = 4,096 bytes per letter. Compare with your cache.

## The official words
| They say | It means |
| **Preallocated cache (static cache)** | Reserve the whole room at the start, then only fill it |
| **Dynamic cache** | The room grows with every token |
| **Position offset** | New tokens must start at their true place number, not at 0 |
| **past_key_values** | The name of the cache in Hugging Face Transformers |

!! A cache needs three changes: append keys and values, continue the position count, send only new tokens.
!! With and without cache the text must be identical. That is the test.
!! If the first token is right and the rest is nonsense, look at the positions in decode.

?? What is the shape of the scores in a decode step with 9 saved tokens?
One row per head: 1 query × 10 keys.
?? Why does a single new token need no causal mask?
All saved tokens are to its left, so it may look at all of them.
?? What goes wrong without the start value in RoPE?
Every new token gets the angle of place 0, and the text becomes nonsense.
?? Why do real engines not use concatenate?
It copies the whole cache in each step. They write into reserved memory instead.
?? How many caches does a model with 32 blocks need for one user?
32: one for each block, each with keys and values.
