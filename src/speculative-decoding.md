title: Speculative decoding: guess first, check later
sum: A small model guesses the next few tokens, the big model checks all of them in one single step. Often three tokens for the price of one, and the text stays the same. The rule behind it, with numbers and code.
words: speculative decoding draft model target model acceptance rate verify tokens speculative sampling rejection sampling assisted generation speedup bonus token latency num_speculative_tokens
---
Writing one token means carrying [all weights](memory-bound.html) from the memory to the calculating units: 16 GB for one word. The units themselves are almost idle: with one user they work 1% of the time. Could they do something useful in the other 99%? Yes: they could check several tokens in the same trip, if only somebody would tell them which ones.

> ex: The assistant and the boss|A boss writes slowly, but reads quickly. So a young assistant writes the next words of the letter. The boss reads them in one look, crosses out everything from the first wrong word on, and corrects that word. The letter is exactly the boss's letter, but it was ready much earlier.

::flow One round
Text so far:c@0,0 | Small model:s@1,0 | 4 guesses:p@2,0
Finished tokens:ok@0,1 | keep up to the first mistake:p@1,1 | Big model, ONE step:hl@2,1
Text so far > Small model
Small model > 4 guesses: 4 quick steps
4 guesses > Big model, ONE step
Big model, ONE step > keep up to the first mistake: 5 answers
keep up to the first mistake > Finished tokens
Finished tokens > Text so far: next round
::

The small model is called the **draft** model, the big one the **target** model.

## How can one step check four tokens?
In [prefill](prefill-decode.html) you saw it: give the model many tokens at once, and at **every** place it says what should come next. That is what happens here. The four guesses go in together:

::cells "The capital of France is ..." The big model answers at every place
row goes in: is:cool, Paris:warm, and:warm, the:warm, city:warm
row big model says: Paris:ok, and:ok, the:ok, river:hot, ?:gap
row guess was: Paris:ok, and:ok, the:ok, city:hot, :gap
::

Three guesses are right. At the fourth place the big model wants "river". So this round gives four tokens: "Paris and the river".

Two nice details. First: the wrong guess costs nothing extra, because the big model has already said what is right there. Second: if all four guesses are right, the answer at the last place is a fifth token for free. So every round gives between 1 and 5 tokens, never zero.

::lanes Four tokens with Llama 3.1 8B on an H100, helper with 1B parameters
x: 0, 5 ms, 10 ms, 15 ms, 20 ms
lane Normal :: 0-0.96 token 1:hot; 0.96-1.92 token 2:hot; 1.92-2.88 token 3:hot; 2.88-3.84 token 4:hot
lane Guess and check :: 0-0.15 :warm; 0.15-0.3 :warm; 0.3-0.45 :warm; 0.45-0.6 :warm; 0.6-1.56 check all:ok
::

Each guess of the small model takes 0.7 ms, a step of the big one 4.8 ms (calculated from the size of the weights and the speed of the memory).

## Wrong guesses must leave the cache
While checking, the big model has written keys and values for all tokens that went in, also for the wrong one. That entry is deleted, the next round starts behind "the":

::cells The KV cache of the big model
row After the check: The:cool, capital:cool, of:cool, France:cool, is:cool, Paris:ok, and:ok, the:ok, city:hot
row Cut back: The:cool, capital:cool, of:cool, France:cool, is:cool, Paris:ok, and:ok, the:ok, :gap
row Next round begins: The:cool, capital:cool, of:cool, France:cool, is:cool, Paris:ok, and:ok, the:ok, river:warm
::

## Is it still the text of the big model?
With temperature 0 this is easy: a guess counts only if it is the big model's favourite. But with [random choice](temperature.html) there is no single right answer. Here helps a beautiful rule:

1. The big model finds the guess at least as likely as the small one did: **accept**.
2. It finds it less likely: accept only with the chance **big ÷ small**.
3. Refused? Then draw a new token from the part that the small model had underestimated.

::matrix One place in the text, three possible tokens
[chances in %]
cols: Paris, a, in
rows: small model, big model, accept the guess, after a refusal
40:warm, 50:warm, 10:warm
60:cool, 30:cool, 10:cool
always:ok, 30/50 = 60%:hot, always:ok
100:new, 0, 0
note: "a" was guessed too often, so 40% of these guesses are refused. All of them become "Paris", which was guessed too rarely.
::

Count together: "Paris" 40 + 50 × 40% = **60**. "a" 50 × 60% = **30**. "in" **10**. Exactly the numbers of the big model! The guesses change the speed, never the distribution. You can test it:

```python
import numpy as np

rng = np.random.default_rng(0)
small = np.array([0.4, 0.5, 0.1])
big   = np.array([0.6, 0.3, 0.1])

def one_token():
    guess = rng.choice(3, p=small)
    if rng.random() < min(1, big[guess] / small[guess]):
        return guess, True
    rest = np.maximum(big - small, 0)               # what was underestimated
    return rng.choice(3, p=rest / rest.sum()), False

result = [one_token() for _ in range(200_000)]
tokens = [t for t, _ in result]
print(np.bincount(tokens) / len(tokens))            # about [0.6 0.3 0.1]
print(np.mean([ok for _, ok in result]))            # about 0.8 were accepted
```

## How much quicker?
The important number is the **acceptance rate**: how many guesses are right. If each guess is right with 80%, four guesses give 3.4 tokens per round:

::bars Tokens per round with 4 guesses
50% right | 1.9 | 1.94 | hot
70% right | 2.8 | 2.77 | warm
80% right | 3.4 | 3.36 | good
90% right | 4.1 | 4.1 | good
::

More guesses are not always better. The tenth guess counts only if the nine before it are right, but its time must be paid in any case:

::curve Speed against normal writing (one small step costs 10% of a big step)
x: number of guesses per round
y: times faster
xr: 0, 12
yr: 0.8, 3.6
xt: 0=0, 2=2, 4=4, 6=6, 8=8, 10=10, 12=12
yt: 1=1, 2=2, 3=3
line 90% right [good]: 0 1, 1 1.73, 2 2.26, 3 2.65, 4 2.93, 5 3.12, 6 3.26, 7 3.35, 8 3.4, 9 3.43, 10 3.43, 11 3.42, 12 3.39
line 70% right [warm]: 0 1, 1 1.55, 2 1.82, 3 1.95, 4 1.98, 5 1.96, 6 1.91, 7 1.85, 8 1.78, 9 1.7, 10 1.63, 11 1.57, 12 1.5
line 50% right [hot]: 0 1, 1 1.36, 2 1.46, 3 1.44, 4 1.38, 5 1.31, 6 1.24, 7 1.17, 8 1.11, 9 1.05, 10 1, 11 0.95, 12 0.91
::

That is why servers use 2 to 5 guesses, seldom more.

## When it does not help
The trick lives from idle calculating units. On a full server they are busy with many users. Then checking wrong guesses takes work away from others:

::bars Measured: Llama 3.1 8B in vLLM with EAGLE, math questions (study of 2026)
1 user | 1.73 × faster | 1.73 | good
128 users | 1.21 × faster | 1.21 | warm
::

::stack Good and bad cases
cols: Helps much | Helps little
{good} Few users, each wants speed | A full card, only the total counts
{good} Big model with a tiny helper (70B with 1B) | Big model is itself small (8B with 0.6B)
{good} Code, tables, formal texts | Poems, high temperature
{good} Long answers | One-word answers
::

> warn: Conditions|Both models must use the same [tokenizer](tokenizer-families.html), otherwise the guesses mean nothing. The helper also needs memory for its weights and its own KV cache. And measure with your own texts: the acceptance rate of a demo is not yours.

> tip: Say it like this in an interview|"Decoding is limited by memory bandwidth, so verifying k tokens in one forward pass costs about the same as generating one. A draft model proposes k tokens, the target accepts a prefix with probability min(1, p/q) and resamples from the residual, so the output distribution is unchanged. The gain depends on the acceptance rate and the draft cost, and it shrinks when the batch is large, because then compute is the limit."

## The official words
| They say | It means |
| **Speculative sampling** | Another name for the same method |
| **Assisted generation** | The name in Hugging Face Transformers |
| **Rejection sampling** | The rule behind it: keep a guess with a certain chance, else draw anew |
| **Bonus token** | The free token when all guesses were right |
| **num_speculative_tokens** | vLLM's setting: how many guesses per round |

!! The small model guesses, the big model checks all guesses in one step and corrects the first mistake.
!! The rule "accept with big ÷ small, otherwise draw from the rest" keeps exactly the distribution of the big model.
!! It uses idle calculating power. So it helps most with few users, and least on a full card.

?? Why does checking four tokens cost about the same as writing one?
The weights must be fetched once in both cases, and the calculation itself is small.
?? All 4 guesses are right. How many tokens does the round give?
Five: the four guesses and the next token, which the big model calculated anyway.
?? The small model gave a token 20%, the big one gives it 5%. With which chance is it accepted?
5 ÷ 20 = 25%.
?? What happens with the KV cache after a wrong guess?
The entries from the wrong token on are cut off.
?? Your server is full and you want more tokens per second in total. Is speculative decoding your first idea?
No. The calculating units are already busy, wrong guesses would waste their time.
