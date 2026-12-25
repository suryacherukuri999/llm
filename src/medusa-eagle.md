title: Better guessers: n-grams, Medusa, EAGLE and MTP
sum: Speculative decoding is as good as its guesses. They can come from the text itself, from extra heads, from a tiny block that reads the big model's thoughts, or from a part that was trained with the model. A comparison with measured numbers.
words: medusa eagle eagle-3 mtp multi-token prediction ngram prompt lookup decoding suffix decoding dflash lookahead draft tree speculative tree attention acceptance rate vllm speculative config
---
[Speculative decoding](speculative-decoding.html) needs somebody who guesses: fast, and often right. A separate small model works, but it must fit the big one, needs memory, and it knows nothing about what the big model is thinking. In the last years better guessers were found. Today you rarely use a separate model.

> ex: Finishing a friend's sentence|A stranger can guess the next word from the words alone. A friend who sees the face guesses better. And if the last hour was about one contract, everybody can guess: the long name of the company comes again. These are the three ideas of this page: look at the inside, train together, copy from the text.

::stack Five guessers
cols: Guesser | Where the guess comes from | Needs training?
{good} N-gram lookup | the text itself: what came last time? | no
{plain} Small model | a separate model | no, if one exists
{warm} Medusa | extra heads on the big model's last vector | yes, small
{hot} EAGLE | a tiny block that reads the inner vectors | yes, small
{tcp} MTP | an extra block, trained together with the model | done by the builder
::

## Copy from the text
A lot of text repeats itself: code that is changed a little, summaries with names, answers that quote a document. So look at the last tokens, find the same ones earlier, and guess that the same follows:

::cells Prompt lookup: the last two tokens "soup is" appeared before
row Text: Our:cool, soup:warm, is:warm, made:ok, with:ok, fresh:ok, fish, ..., The, soup:warm, is:warm
row Guess: :gap, :gap, :gap, :gap, :gap, :gap, :gap, :gap, made:ok, with:ok, fresh:ok
note: No model, no memory on the card, nearly no time. If nothing is found, you lose nothing.
::

```python
def guess(tokens, look=2, n=3):                      # look for the last two tokens
    end = tokens[-look:]
    for i in range(len(tokens) - look - 1, -1, -1):  # search from the back
        if tokens[i:i + look] == end:
            return tokens[i + look:i + look + n]
    return []

text = "Our soup is made with fresh fish . The soup is".split()
print(guess(text))                                   # ['made', 'with', 'fresh']
print(guess("Ben likes bread".split()))              # []
```

In vLLM: `--speculative-config '{"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4}'`. For editing code this simple trick beat trained guessers in the study of 2026.

## Medusa: more heads
The last vector of the big model contains more than the next word. **Medusa** (2024) puts a few extra [output heads](whole-model.html) on it. One is trained to say the token after the next, one the token after that:

::flow One vector, several heads
Last vector:hl@0,1 | Normal head: Paris:ok@1,0
Head +1: and:s@1,1
Head +2: the:s@1,2
Last vector > Normal head: Paris
Last vector > Head +1: and
Last vector > Head +2: the
::

All guesses come at the same time, for almost no cost. The weak point: the heads do not know what the others say. After "She lives in" the first head thinks of "New" or "Los", the second of "York" or "Angeles". Then "New Angeles" can come out.

## EAGLE: read the thoughts
**EAGLE** (2024) uses one tiny transformer block that writes token by token, so each guess knows the one before. And it does not start from the words alone: it also gets the **inner vectors** of the big model. These contain much of what the big model plans to say.

::flow EAGLE guesses from the inside
Big model:c@0,0 | Inner vectors:db@1,0 | Tiny block:hl@2,0
Check in one step:s@0,1 | 3 to 5 guesses:p@1,1
Big model > Inner vectors
Inner vectors > Tiny block: + last token
Tiny block > 3 to 5 guesses: again and again
3 to 5 guesses > Check in one step
Check in one step > Big model
::

EAGLE-3 (2025) takes vectors from a low, a middle and a high block of the big model. It costs little: for Llama 3.1 8B about 5% more memory for weights and 3% more cache.

::bars Memory for the guesser: bytes per token of cache on an 8B model (study of 2026)
EAGLE-3 | + 3% | 3 | good
Separate model with 0.6B | + 77% | 77 | hot
::

The second number surprises. Qwen3 0.6B has few weights, but each of its 28 blocks stores keys and values of the same size as the 36 blocks of Qwen3 8B.

## MTP: trained together
**Multi-token prediction** goes one step further: the builder of the model trains the extra block from the beginning. During the training the model learns not only the next token but also the one after it. DeepSeek-V3 did this in 2024. Its second token was accepted in 85 to 90% of the cases, which gave about 1.8 times the speed. Many big open models of 2025 and 2026 bring an MTP block along. You only switch it on: `{"method": "mtp", "num_speculative_tokens": 1}`.

If you use the same block for several guesses, it becomes worse with each one:

::bars GLM-4.5-Air with one MTP block: how often is the guess right?
1st guess | 92% | 92 | good
2nd guess | 68% | 68 | warm
3rd guess | 38% | 38 | hot
::

The newest idea (**DFlash**, 2026) uses a tiny [diffusion model](diffusion-llms.html) that writes all guesses of a round at the same time, not one after the other.

## Guess a tree, not a line
If you are not sure, offer several guesses. The big model can check them in the same step:

::tree After "She lives in"
in
  New*
    York*
    Jersey
  Los
    Angeles
::

The trick is the [mask](causal-mask.html). All tokens lie next to each other in one row, but each may see only its own ancestors:

::matrix The mask of the tree (green = may see)
[tokens] tight
cols: New, York, Jersey, Los, Angeles
rows: New, York, Jersey, Los, Angeles
:ok, , , , 
:ok, :ok, , , 
:ok, , :ok, , 
, , , :ok, 
, , , :ok, :ok
note: "Jersey" sees "New", but not "York". "Angeles" sees "Los", but nothing from the branch of "New".
::

The more branches, the more often something fits, and the more calculating is wasted. So trees are for few users. Busy servers use a simple line of 1 to 5 guesses.

## What do you really get?
The papers name large numbers. They were mostly measured with **one** user. Keep both numbers apart:

::bars Times faster than normal writing
EAGLE-3, best case in its paper, one user | 6.5 | 6.5 | good
DeepSeek-V3 with MTP | 1.8 | 1.8 | cool
EAGLE-3 in vLLM, 8B that thinks, medium load | 1.6 to 1.8 | 1.7 | warm
EAGLE-3 with 64 users in SGLang | 1.4 | 1.38 | warm
::

::stack Which one?
cols: Your case | Take
{tcp} The model brings an MTP block | MTP: nothing to train, nothing to choose
{hot} Popular model, a ready EAGLE-3 guesser exists | EAGLE-3
{good} Editing code, quoting documents, no time | n-gram lookup
{plain} Very big model, small brother with the same tokenizer | the small model
{app} Card always full | measure first, perhaps none
::

> tip: Say it like this in an interview|"The draft can come from an n-gram match, a separate model, Medusa heads, an EAGLE head that uses the target's hidden states, or a native MTP module. I would start with MTP or EAGLE-3 with about three tokens, look at the acceptance rate per position in the metrics, and check the total throughput at peak load, because the gain falls when compute is the bottleneck."

## The official words
| They say | It means |
| **Suffix decoding** | It finds the last words in earlier texts and guesses that the same follows |
| **Lookahead decoding** | The big model itself collects groups of words and checks them later |
| **Draft head** | A small extra output that guesses a later token |
| **Self-speculative decoding** | The model guesses for itself, without a second model |

!! A good guesser is fast and often right. The best ones look at the inner vectors of the big model.
!! N-gram lookup costs nothing and is great when text repeats, for example in code.
!! MTP is EAGLE's idea built in by the maker of the model: just switch it on.

?? Why can Medusa produce "New Angeles"?
Its heads guess at the same time and do not know each other's choice.
?? What does EAGLE get that a separate small model does not get?
The inner vectors of the big model.
?? For which task is n-gram lookup surprisingly good?
Editing code, or answers that copy much from the question.
?? In a tree of guesses, why does "Angeles" not see "New"?
They are different possible texts. The mask lets each token see only its own branch.
?? A paper promises 6 times the speed. What do you ask first?
With how many users was it measured?
