title: Diffusion LLMs: fill all the blanks at once
sum: Some new language models do not write from left to right. They start with a row of blanks and fill in many words in each pass. Why that is quick for one user, why it is expensive for many, and where it is used.
words: diffusion language model dllm llada mercury diffusiongemma gemini diffusion masked diffusion block diffusion canvas denoising parallel decoding token editing infilling dflash autoregressive vs diffusion text diffusion
---
All language models so far write [one token per pass](next-token.html). For 500 words that means some 650 passes, one after the other. [Picture models](diffusion.html) work differently: they improve the whole picture in a few passes. Can text be made like this too? Since 2025 there are models that do it.

> ex: A crossword puzzle|You do not solve it from the first letter to the last. You begin with the words you are sure of. Each solved word gives letters to its neighbours, and suddenly the hard ones become easy too.

::cells "Where is the Eiffel Tower?" answered in three passes
row Start: ?:dim, ?:dim, ?:dim, ?:dim, ?:dim, ?:dim, ?:dim, ?:dim
row Pass 1: ?:dim, ?:dim, in:warm, Paris:warm, ?:dim, ?:dim, ?:dim, .:warm
row Pass 2: It:warm, ?:dim, in:ok, Paris:ok, ?:dim, the:warm, Seine:warm, .:ok
row Pass 3: It:ok, stands:warm, in:ok, Paris:ok, near:warm, the:ok, Seine:ok, .:ok
note: Yellow: new in this pass. The model guesses all blanks, but keeps only those it is sure of.
::

## Learning: hide words and guess them
For pictures the damage was noise. For text the damage is a blank. In the training a part of the words is hidden, sometimes 10%, sometimes nearly all. The model must guess them, and it may look in **both directions**. So the [mask of the past](causal-mask.html) is gone.

::flow One exercise
Text:st@0,0 | Hide 60% of the words:w@1,0 | Model guesses the blanks:hl@2,0
Compare with the hidden words:s@2,1 | Learn:ok@1,1
Text > Hide 60% of the words
Hide 60% of the words > Model guesses the blanks
Model guesses the blanks > Compare with the hidden words
Compare with the hidden words > Learn
::

It is not even necessary to start from zero. DiffusionGemma (Google, June 2026) was made from a finished left-to-right model, with less than 10% of its training effort.

## Why not fill everything in one pass?
Because words that are filled in at the same moment do not know each other. Take the names of cities with two words. Each blank alone has four good candidates:

```python
import numpy as np

rng = np.random.default_rng(0)
cities = [("New", "York"), ("Hong", "Kong"), ("Cape", "Town"), ("Los", "Angeles")]

def pick(place, known):
    """One word for this place. It must fit to the words that are already there."""
    fit = [c for c in cities if known is None or known in c]
    return fit[rng.integers(len(fit))][place]

def write(passes):
    if passes == 1:                                   # both blanks at the same moment
        return pick(0, None), pick(1, None)
    first = pick(0, None)                             # pass 1: only one word
    return first, pick(1, first)                      # pass 2: the other one sees it

for passes in (1, 2):
    good = sum(write(passes) in cities for _ in range(10_000))
    print(passes, f"{good / 10_000:.0%}")             # 1 24%      2 100%
```

::bars Is the result a real city?
Both words in one pass | 24% ("New Kong", "Cape York" ...) | 24 | hot
One word per pass | 100% | 100 | good
::

So the art is to fill in **as many as possible, but only the sure ones**. The limit for "sure" is a control: low means quick and more mistakes, high means careful and more passes. Newer models such as LLaDA 2.1 may also **change** a word that they wrote before.

## Long texts: block by block
Nobody knows before how long an answer will be. So real systems mix both ideas. The text is made in blocks of 32 to 256 tokens. The blocks come from left to right, and **inside** a block all words are made together:

::matrix Who may look at whom? (2 prompt tokens, then two blocks of 3)
[token looks at] nonum
cols: 1, 2, 3, 4, 5, 6, 7, 8
rows: prompt 1, prompt 2, block A, A, A, block B, B, B
x:cool, :dim, :dim, :dim, :dim, :dim, :dim, :dim
x:cool, x:cool, :dim, :dim, :dim, :dim, :dim, :dim
x:cool, x:cool, x:ok, x:ok, x:ok, :dim, :dim, :dim
x:cool, x:cool, x:ok, x:ok, x:ok, :dim, :dim, :dim
x:cool, x:cool, x:ok, x:ok, x:ok, :dim, :dim, :dim
x:cool, x:cool, x:cool, x:cool, x:cool, x:ok, x:ok, x:ok
x:cool, x:cool, x:cool, x:cool, x:cool, x:ok, x:ok, x:ok
x:cool, x:cool, x:cool, x:cool, x:cool, x:ok, x:ok, x:ok
note: Green: all inside a block. Blue: the finished past.
::

What is finished never changes again. So prompt and finished blocks go into the [KV cache](kv-cache.html), as usual. Only the current block is calculated again and again:

::cells The third block is just being made
row Text: prompt:cool, block 1:cool, block 2:cool, block 3:warm, later:gap
row What happens: in the cache, in the cache, in the cache, 12 to 16 passes:warm, :gap
::

DiffusionGemma uses blocks of 256 tokens and 12 to 16 passes. On average that is about 20 finished tokens per pass, where a normal model has one.

## Quick for one, expensive for many
Now the important part for an inference engineer. In a normal model one user leaves the card [almost idle](memory-bound.html): it fetches 16 GB and calculates one token. Diffusion uses this free time and calculates 256 tokens with the same fetch. But it calculates **each token about 13 times**.

::curve Speed for each user (8B model on an H100, blocks of 256, 13 passes, calculated)
x: users at the same time
y: tokens per second for each user
xlog
ylog
xr: 1, 64
yr: 20, 4000
xt: 1=1, 4=4, 16=16, 64=64
yt: 30=30, 100=100, 300=300, 1000=1000, 3000=3000
line diffusion [hot]: 1 2370, 2 1185, 4 593, 8 296, 16 148, 32 74, 64 37
line one by one [good]: 1 205, 2 202, 4 196, 8 185, 16 165, 32 137, 64 102
mark 14 170 ar: equal at 14 users
::

With one user diffusion is eleven times quicker. With many users the free time is gone, because [batching](batching.html) has already filled the card. Then calculating everything 13 times is only a waste:

::bars All users of one card together (64 users, same calculation)
One by one | 6,530 tokens/s | 6530 | good
Diffusion | 2,370 tokens/s | 2370 | hot
::

How quick can it be in practice? These values were published by the makers, with H100 cards:

::bars Published speeds of diffusion models for text
Mercury Coder Small (2025) | 737 tokens/s | 737 | cool
Mercury Coder Mini (2025) | 1,109 tokens/s | 1109 | cool
DiffusionGemma 26B, 3.8B active (2026) | about 1,500 tokens/s | 1500 | good
::

## Where does it fit?
::stack Strengths and weaknesses at the end of 2026
cols: | 
{good} Few users, answer at once | code completion, your own computer, voice
{good} Fill a gap in the middle | both sides are visible, which is natural here
{good} [Speculative decoding](medusa-eagle.html) | a tiny diffusion model makes all guesses in one pass (DFlash), the big model checks them
{warm} [Streaming](streaming.html) | text appears in blocks, not word by word
{hot} Quality | still a little behind the best left-to-right models
{hot} Many users | more expensive per token
::

> tip: Say it like this in an interview|"Diffusion LLMs start from masked tokens and refine a whole block in parallel, keeping confident tokens in each pass. Finished blocks go into the KV cache. They trade extra compute for fewer sequential passes. That is great at batch size one, where autoregressive decoding is memory-bound and leaves compute idle. At high batch sizes the compute is already used, so autoregressive serving has the better cost per token. A nice middle way is a diffusion drafter for speculative decoding."

## The official words
| They say | It means |
| **Diffusion language model (dLLM)** | The official name of this kind of model |
| **Masked diffusion** | The damage is a blank instead of noise |
| **Denoising step** | One pass that fills some of the blanks |
| **Infilling** | Filling a gap in the middle of a text |
| **Autoregressive model (AR)** | The normal kind, from left to right |

!! Diffusion for text fills many blanks per pass and keeps the sure ones.
!! It uses the idle calculating power of a card with one user. With many users there is none left.
!! Blocks from left to right, inside a block all at once: so the KV cache still works.

?? Why can not all words be filled in one pass?
Words chosen at the same moment do not see each other and do not fit together, like "New Kong".
?? Why does the model need no causal mask inside a block?
All words of the block are made together, so each one may look in both directions.
?? What lies in the KV cache of a block diffusion model?
The prompt and all finished blocks. The current block changes in every pass.
?? Why does the advantage vanish with many users?
Each token is calculated many times. With a full batch the card has no idle calculating power any more.
?? What is a good use today, even with a normal large model?
As a helper that makes the guesses for speculative decoding.
