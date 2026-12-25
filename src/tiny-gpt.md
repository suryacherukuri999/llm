title: Tiny GPT: a complete model in 70 lines
sum: Every part of this chapter, written in Python with nothing but NumPy. It learns three sentences in under a second and writes them again. Copy it, run it, change it.
words: nanogpt from scratch code numpy implementation gpt minimal python build your own model training loop generate greedy karpathy exercise
---
Reading about a machine is good. Building one is better. This page puts all parts together: [embedding](embeddings.html), [RoPE](rope.html), [many heads](multi-head.html), the [mask](causal-mask.html), [feed-forward](feed-forward.html), [norms and residuals](residuals-and-norms.html), scores, and the loop that writes. It runs on any laptop.

> ex: A model railway|A small train set has rails, switches, signals and a station, just like the real one. It carries nobody to work. But if you have built it once, you understand the real railway.

## What we build
::arch The tiny GPT
Letters | c | our tokens: 16 different characters
Embedding | db | 16 rows with 128 numbers
Norm, attention | hl | 4 heads with 32 numbers, RoPE, causal mask
+ | add |
Norm, feed-forward | hl | 128, then 512, then 128 numbers
+ | add |
Last norm | s |
Last table | db | 16 scores, one for each letter
Next letter | ok | the highest score wins
skip 3-4: add
skip 5-6: add
frame 3-6: × 2 blocks
::

::stack Small and large, the same plan
cols: | Tiny GPT | Llama 3.1 8B
{plain} Tokens | 16 letters | 128,256 pieces
{plain} Width | 128 | 4,096
{plain} Heads | 4 | 32
{plain} Blocks | 2 | 32
{plain} Parameters | 397,312 | 8,030,261,248
{plain} Training text | 69 letters | about 15 trillion tokens
::

## The model
```python
import numpy as np

text = "the cat sat on the mat. the dog sat on the rug. the cat saw the dog. "
chars = sorted(set(text))                       # our tokens are single letters
ids = np.array([chars.index(c) for c in text])
V, D, H, BLOCKS = len(chars), 128, 4, 2         # vocabulary, width, heads, blocks
rng = np.random.default_rng(0)
new = lambda a, b: rng.normal(size=(a, b)) / np.sqrt(a)

embed = rng.normal(size=(V, D))                 # one row for each letter
layers = [{n: new(D, D) for n in "qkvo"} | {"up": new(D, 4 * D), "down": new(4 * D, D)}
          for _ in range(BLOCKS)]
head = np.zeros((D, V))                         # the last table, still empty

def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

def norm(x):
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True))

def rope(x):                                    # turn each pair by its place
    n, d = x.shape[1:]
    a = np.arange(n)[:, None] * 100.0 ** (-np.arange(0, d, 2) / d)
    out = np.empty_like(x)
    out[..., 0::2] = x[..., 0::2] * np.cos(a) - x[..., 1::2] * np.sin(a)
    out[..., 1::2] = x[..., 0::2] * np.sin(a) + x[..., 1::2] * np.cos(a)
    return out

def attention(x, W):
    n = len(x)
    cut = lambda m: (x @ m).reshape(n, H, D // H).transpose(1, 0, 2)
    q, k, v = rope(cut(W["q"])), rope(cut(W["k"])), cut(W["v"])
    s = q @ k.transpose(0, 2, 1) / np.sqrt(D // H)
    s += np.triu(np.full((n, n), -np.inf), k=1)  # never look into the future
    return (softmax(s) @ v).transpose(1, 0, 2).reshape(n, D) @ W["o"]

def body(tokens):                               # from token numbers to final vectors
    x = embed[tokens]
    for W in layers:
        x = x + attention(norm(x), W)
        x = x + np.maximum(0, norm(x) @ W["up"]) @ W["down"]
    return norm(x)
```

::note The names in the code
embed || the first table: a row for each letter
"q" "k" "v" "o" || the four matrices of attention
"up" "down" || the feed-forward part (with a simple ReLU, without a switch)
body || all blocks: tokens in, vectors out
head || the last table: vectors in, scores out
::

::note Shapes for a text with 10 letters
tokens: (10,) || numbers from 0 to 15
x: (10, 128) || after the embedding, and after every block
q, k, v: (4, 10, 32) || 4 heads, 10 tokens, 32 numbers
s: (4, 10, 10) || the scores: each token against each token, per head
body(tokens) @ head: (10, 16) || a score for every letter at every place
::

## The training
Training a whole transformer needs the [backward pass](gradient-descent.html), and that would be another 60 lines. We use an honest shortcut: the blocks keep their random numbers, and **only the last table learns**. For three sentences that is enough, because even random blocks give every place in the text its own vector.

```python
X, goal = body(ids[:-1]), ids[1:]                # each place should guess the next letter
for step in range(1001):
    p = softmax(X @ head)
    loss = -np.log(p[np.arange(len(goal)), goal]).mean()
    p[np.arange(len(goal)), goal] -= 1           # how wrong was each chance?
    head -= 0.5 * X.T @ p / len(goal)            # correct the last table a little
    if step % 250 == 0:
        print(step, round(float(loss), 3))       # 2.773  0.101  0.052  0.035  0.026
```

::curve The loss falls: from pure guessing to nearly sure
x: training steps
y: loss
xr: 0, 1000
yr: 0, 3
xt: 0=0, 250=250, 500=500, 750=750, 1000=1000
yt: 0=0, 1=1, 2=2, 3=3
line loss [hot]: 0 2.773, 20 1.022, 50 0.691, 100 0.338, 150 0.178, 250 0.101, 500 0.052, 750 0.035, 1000 0.026
mark 0 2.773 r: 2.77 = pure guessing among 16 letters
mark 1000 0.026 al: right letter with 97%
::

## The writing loop
```python
def write(start, n):
    out = [chars.index(c) for c in start]
    for _ in range(n):
        scores = body(np.array(out))[-1] @ head  # only the last row matters
        out.append(int(scores.argmax()))         # the best letter, then once again
    return "".join(chars[i] for i in out)

print(write("the cat s", 40))   # the cat sat on the mat. the dog sat on the rug. t
print(write("the dog ", 40))    # the dog sat on the rug. the cat sat t the rug. t
```

::flow The loop: every new letter goes back to the input
the cat s:c@0,0 | body, all blocks:hl@1,0 | last row × head:s@2,0
the cat sa:ok@0,1 | add it to the text:s@1,1 | best letter is a:p@2,1
the cat s > body, all blocks
body, all blocks > last row × head
last row × head > best letter is a
best letter is a > add it to the text
add it to the text > the cat sa
the cat sa > the cat s: again
::

The first line is perfect. The second one has a small mistake ("sat t the rug"), because this start never stood at the beginning of the training text. Real models have the same weakness, only much smaller: they are best where they have seen many examples.

## What you should try
1. Change `H` from 4 to 1 or 8. The parameter count stays the same.
2. Remove the line with `np.triu`. The loss still falls, because now it can cheat, but it writes "the the the".
3. Remove `rope`. The loss ends about nine times higher, because the order of the letters is hard to see now.
4. Look at the loop: for each new letter **everything** is calculated again. After 40 letters most of the work was done 40 times. This is the problem that the [KV cache](kv-cache-code.html) solves.

::bars Vectors calculated to write 40 letters after a start of 9 letters
This loop: all letters again each time | 1,140 | 1140 | hot
With a KV cache: each letter once | 48 | 48 | good
::

## With PyTorch
In real projects a library calculates the backward pass for you, and all tables learn. The heart of the training is five lines (with PyTorch):

```python
logits = model(tokens[:, :-1])                                  # forward
loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
loss.backward()                                                 # backward: all gradients
optimizer.step()                                                # change all weights a little
optimizer.zero_grad()
```

## The official words
| They say | It means |
| **Greedy decoding** | Always take the token with the highest score |
| **Training loop** | Guess, measure the loss, correct the weights, again and again |
| **Block size (context length)** | How many tokens the model sees at once |
| **Hyperparameter** | A number that you choose and that is not learned: blocks, heads, learning rate |
| **Overfitting** | The model learns the small text by heart |

!! A GPT is an embedding, a few equal blocks, a last table and a loop that feeds each new token back in.
!! The training goal at every place is simply the next token of the text.
!! A naive writing loop calculates the whole text again for each new token. The KV cache removes this waste.

?? Which part of the tiny model learns, and which part stays random?
Only the last table learns. The embedding and the blocks keep their random numbers. In a real model everything learns.
?? Why is the loss at the start 2.77?
With 16 letters and no knowledge every letter has the chance 1/16, and −ln(1/16) is 2.77.
?? Why does the loop use only the last row?
Only the last place predicts the letter that is still missing.
?? What is the shape of the scores s for 10 tokens and 4 heads?
(4, 10, 10): each token against each token, in every head.
?? Why is this loop slow for long texts?
It calculates all old tokens again for each new one.
