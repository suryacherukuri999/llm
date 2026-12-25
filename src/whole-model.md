title: Transformer: the whole machine in one picture
sum: Now all parts come together. You follow five tokens through a real model, Llama 3.1 8B, and see the shape of the numbers at every step. This is the picture to draw in an interview.
words: transformer architecture diagram decoder-only block layers shapes forward pass logits lm head final norm llama end to end overview draw on whiteboard
---
You have seen every part alone. Here they stand in the right order. If you can draw this one picture and say one sentence for each box, you can answer "Explain the transformer" in any interview.

> ex: A factory with 32 equal halls|Five parts go through the halls together. In every hall the same two things happen: first they stand at one table and compare notes, then each one is worked on alone. After the last hall somebody looks at the last part and says what must come next.

## The whole machine
::arch Llama 3.1 8B from top to bottom
Text | c | "The capital of France is"
Tokenizer | s | 5 token numbers
Embedding table | db | 5 rows with 4,096 numbers
Norm | s |
Attention with RoPE and mask | hl | tokens exchange information
+ | add |
Norm | s |
Feed-forward | hl | each token alone
+ | add |
Last norm | s |
Last table (LM head) | db | compare with 128,256 rows
Softmax | s | scores become chances
Next token | ok | " Paris"
skip 4-6: add
skip 7-9: add
frame 4-9: × 32 blocks
::

::steps One sentence for each part
[Tokenizer](tokens.html) | Cuts the text into pieces with numbers | 5 numbers
[Embedding](embeddings.html) | Looks up a list of numbers for each piece | meaning, without context
[Attention](attention-idea.html) | Each token collects what it needs from the tokens before it | context
[Feed-forward](feed-forward.html) | Works on each token alone and adds knowledge | facts
[Norms and residuals](residuals-and-norms.html) | Keep numbers healthy and information safe | deep networks work
Last table | Compares the last vector with every token of the vocabulary | 128,256 scores
[Softmax](softmax.html) | Makes chances from the scores | " Paris"
::

## The shapes on the way
Follow the numbers. The surprise: between the first and the last table **the shape never changes**.

::note Our five tokens on their way
5 || token numbers
5 × 4096 || after the embedding table
5 × 4096 || after block 1
5 × 4096 || after block 32
5 × 4096 || after the last norm
1 × 128256 || the scores, only for the **last** token
::

Why only for the last one? When the model writes, only the word after "is" is new. The scores after "The" or "capital" would say something about words that are already there. In training you need them all, while writing you skip them and save work.

::matrix Which row is used for the next word?
[after block 32]
rows: The, capital, of, France, is
cols: 1, 2, ..., 4096
0.3:dim, 1.1:dim, ...:dim, 0.2:dim
0.8:dim, 0.4:dim, ...:dim, 0.9:dim
0.1:dim, 0.7:dim, ...:dim, 0.5:dim
1.9:dim, 0.2:dim, ...:dim, 1.3:dim
2.4:hot, 0.6:hot, ...:hot, 1.7:hot
op × last table =
[scores]
cols: a, Paris, ..., blue
9.1, 14.8:ok, ..., 2.3
note: The last row has collected everything about the question through attention.
::

You can even look inside on the way. If you use the last table already after an early block, you see what the model "thinks" so far. The guess gets better from block to block.

::steps The best guess for the next word, read out on the way (simplified)
After block 5 | the, a (only grammar: after "is" often comes an article) | no idea yet
After block 15 | city, France | the topic is clear
After block 25 | Paris, Lyon | the fact was added
After block 32 | Paris, with 14.8 points far ahead of all others | sure
::

## Where is the work?
For each token the model does about 15 billion FLOP (one multiplication and one addition for every parameter except the first table).

::bars Work per token in Llama 3.1 8B (billion FLOP)
Feed-forward, 32 blocks | 11.3 | 11.3 | hot
Attention matrices, 32 blocks | 2.7 | 2.7
Last table | 1.05 | 1.05
First table | 0, only a lookup | 0.02 | good
::

With long texts something is added: comparing the token with all earlier tokens. That part grows with the length and is small at first.

## From 2017 to 2026: what changed, and what did not
The plan of the building is the same as in the first paper. Many parts were replaced by better ones.

::stack The original and a model of today
cols: Part | Transformer of 2017 | Model of today
{tcp} Form | encoder and decoder, for translation | decoder only
{tcp} Positions | waves, added at the start | [RoPE](rope.html), inside attention
{ip} Norm | LayerNorm, after each part | RMSNorm, before each part
{ip} Feed-forward | ReLU, 4 × width | SwiGLU, or [many experts](mixture-of-experts.html)
{hot} Attention | each head with its own keys and values | heads [share keys and values](mqa-gqa-mla.html)
{plain} Vocabulary | about 37,000 | 100,000 to 260,000
{plain} Blocks | 6 + 6 | 32 to 100
::

## One block in 20 lines
```python
import numpy as np

def rms(x):
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6)

def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

def attention(x, W):
    q, k, v = x @ W["q"], x @ W["k"], x @ W["v"]
    scores = q @ k.T / np.sqrt(k.shape[1])
    scores += np.triu(np.full(scores.shape, -np.inf), k=1)     # no look into the future
    return softmax(scores) @ v @ W["o"]

def feed_forward(x, W):
    gate = x @ W["gate"]
    return (gate / (1 + np.exp(-gate)) * (x @ W["up"])) @ W["down"]

def block(x, W):
    x = x + attention(rms(x), W)          # tokens talk to each other
    return x + feed_forward(rms(x), W)    # each token thinks alone

rng = np.random.default_rng(0)
new = lambda a, b: rng.normal(size=(a, b)) / np.sqrt(a)
W = {"q": new(16, 16), "k": new(16, 16), "v": new(16, 16), "o": new(16, 16),
     "gate": new(16, 48), "up": new(16, 48), "down": new(48, 16)}
x = rng.normal(size=(5, 16))              # 5 tokens, 16 numbers each
print(block(x, W).shape)                  # (5, 16): the shape stays, so blocks can be stacked
```
One head, no RoPE, but otherwise this is the real thing. A complete small model stands in [tiny GPT](tiny-gpt.html).

> tip: The picture in 30 seconds|Tokens become vectors. Then the same block comes many times: attention (talk to each other), feed-forward (think alone), each with a norm before it and a plus after it. At the end the last vector is compared with the whole vocabulary, and softmax gives the chances for the next token.

## The official words
| They say | It means |
| **Architecture** | The plan of the model: which parts, how many, how large |
| **Transformer layer** | Another name for a block |
| **Forward pass** | Once through all blocks, from the tokens to the chances |
| **LM head (unembedding)** | The last table. It gives every token a score |
| **Decoder-only model** | Only the writing half of the first transformer, as in GPT and Llama |

!! A language model is an embedding table, a stack of equal blocks, and a last table that gives a score for every token.
!! Each block is attention plus feed-forward, each with a norm before and a residual path around it.
!! The shape tokens × width stays the same through all blocks. Only the last row is needed to choose the next token.

?? What does the LM head do?
It compares the final vector with one row for each token of the vocabulary. The results are the scores (logits).
?? Why are the scores of only the last position needed while writing?
Only the next token is unknown. The scores at earlier places predict words that are already there.
?? What is the shape after block 7 for 100 tokens in Llama 3.1 8B?
100 × 4,096, as after every block.
?? In which part do tokens exchange information?
Only in attention. All other parts handle each token alone.
?? Name three things that changed since 2017.
For example: RoPE instead of added waves, RMSNorm before each part instead of LayerNorm after it, SwiGLU instead of ReLU, shared keys and values, decoder only.
