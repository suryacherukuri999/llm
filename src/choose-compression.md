title: Which way to a smaller model?
sum: Quantize, distill, prune, or simply take a smaller model? A decision in four questions, the right order, the numbers for typical models, and how to test before you switch.
words: model compression decision guide choose quantization or distillation pruning order combine evaluate test regression which format fp8 int4 awq gptq nvfp4 gguf cost quality tradeoff
---
You know all the tools of this chapter now. In an interview nobody asks "what is AWQ?" alone. They ask: "Your 70B model is too expensive. What do you do?" This page gives you the way of thinking.

> ex: The move to a smaller flat|First you fold the clothes better (quantize): quick, nothing is lost. Then you give away what you never use (prune). And if the flat is really tiny, you do not squeeze the old furniture in. You buy smaller furniture that does the same (distill).

## Four questions
::flow The decision
Too big, slow or expensive:c@0,0 | Many users, server card?:p@1,0 | FP8:ok@2,0
Few users or small card?:p@1,1 | 4 bits, AWQ, GPTQ or NVFP4:ok@2,1
Laptop or phone?:p@1,2 | GGUF, Q4_K_M:ok@2,2
Still too expensive?:hl@1,3 | smaller model, distilled:w@2,3
Too big, slow or expensive > Many users, server card?
Many users, server card? > FP8: yes
Many users, server card? > Few users or small card?: no
Few users or small card? > 4 bits, AWQ, GPTQ or NVFP4: yes
Few users or small card? > Laptop or phone?: no
Laptop or phone? > GGUF, Q4_K_M: yes
Laptop or phone? > Still too expensive?
Still too expensive? > smaller model, distilled: yes
::

**Why FP8 for many users?** With big batches [calculating](memory-bound.html) becomes important too, and FP8 doubles the calculating speed on an H100. It needs no examples and is practically without loss. **Why 4 bits for few users?** Then only fetching the weights counts, and a quarter of the bytes is best. On the newest cards, which [calculate in 4 bits](low-bit-formats.html), NVFP4 is good for both.

::stack The tools side by side
cols: Tool | Work for you | Memory saved | Quality lost
{good} [FP8](low-bit-formats.html) | minutes | 50% | almost nothing
{good} [4 bits](gptq.html) | hours | 70 to 75% | small
{warm} [Pruning](pruning-low-rank.html) with training | weeks | 50% | small to medium
{hot} [Distillation](distillation.html) | weeks | 80 to 99% | small for one narrow task
{tcp} A smaller ready model | an hour | what you like | test it!
::

The last line is often forgotten. New small models are better than old big ones. Before you spend weeks on a 70B model from two years ago, try a new one with 8B or 14B.

## Sizes to remember
::bars Weights in GB
8B in BF16 | 16.1 | 16.1 | hot
8B in FP8 | 8.0 | 8.0
8B in 4 bits | 4.5 | 4.5 | good
70B in BF16 | 141 | 141.1 | hot
70B in FP8 | 71 | 70.6
70B in 4 bits | 40 | 39.7 | good
::

::stack The smallest usual hardware for 10 chats with 4,000 tokens at the same time
cols: Format | Llama 3.1 8B | Llama 3.1 70B
{hot} BF16 | one card with 32 GB | two cards with 141 GB, or four with 80 GB
{warm} FP8 | one card with 24 GB | one card with 141 GB, or two with 80 GB
{good} 4 bits | one card with 16 GB | one card with 80 GB
::

Quick rule: billions of parameters × 2 (BF16), × 1 (FP8) or × 0.56 (4 bits with scales) = gigabytes.

## The right order
You can combine the tools. Then the order matters:

::steps From the big change to the small one
Distill or choose a smaller model | a new, smaller architecture | days to weeks
Prune, if you must | cut parts and train again | days
Quantize | fewer bits for the final weights | hours
Let the engine do the rest | [fused layers and compiled programs](fusion.html) | minutes
::

Why not the other way round? Training needs exact numbers, so you do it **before** the rounding. And if you quantize first and prune then, all scales are wrong and you must start again.

## A calculated example
Cara runs a shop assistant with a 70B model in BF16 on 4 cards with 80 GB (3 dollars per card and hour). Her chats have at most 4,000 tokens, and at most 50 people chat at the same time.

::stack Three steps to a lower bill
cols: Step | Cards | Dollars per month | Chats that fit (4,000 tokens)
{hot} 70B in BF16 | 4 | 8,640 | 112
{warm} 70B in FP8 | 2 | 4,320 | 56
{good} 8B student, trained on the shop | 1 | 2,160 | 122 with FP8
::

```python
def chats(cards, weights_gb, per_token, tokens=4000):
    pool = cards * (80 * 0.92 - 1.5) - weights_gb      # what is left for the KV cache
    return int(pool * 1e9 / per_token / tokens)

print(chats(4, 141.1, 327_680), chats(2, 70.6, 327_680), chats(1, 8.0, 131_072))   # 112 56 122
print([cards * 3 * 24 * 30 for cards in (4, 2, 1)])                                # [8640, 4320, 2160]
```

FP8 is done in a day and halves the bill. With BF16 two cards would not have worked: only 2 chats fit there. The student needs weeks of work, but then the bill is a quarter. (Three cards are no option for this model: its 64 heads must be divided evenly, so you take 2, 4 or 8. And a real service needs a second machine for safety.)

## Never switch without a test
::flow Before the new model meets the users
Old model:c@0,0 | 500 real questions:s@1,0 | Compare:hl@2,0
New, smaller model:c@0,1 | everybody:ok@1,1 | 5% of the users:w@2,1
Old model > 500 real questions
New, smaller model > 500 real questions
500 real questions > Compare
Compare > 5% of the users: as good
5% of the users > everybody: no complaints
::

What do you compare?

1. **Your own tasks** with your own measure: right JSON, correct sum, solved ticket.
2. **The hard cases** first: long texts, numbers, code, rare languages. Rounding errors show there.
3. **The length of the answers.** A damaged model sometimes talks endlessly or stops too early.
4. **Speed and memory** with your real traffic, not with one question.

> warn: Perplexity is not enough|Perplexity (how surprised is the model by a normal text?) is quick to measure, and papers like it. But a 4 bit model can have nearly the same perplexity and still fail in long calculations. See [evaluation](evaluation.html).

> tip: Say it like this in an interview|"First I ask what limits us: memory, speed per user, or total cost. FP8 is my first step on server cards, it is nearly free. For few users or small cards I take 4 bit weights with AWQ or GPTQ. If that is not enough and the task is narrow, I distill into a smaller model. After each step I test on our own hard cases before the rollout."

## The official words
| They say | It means |
| **Model compression** | All ways to make a model smaller |
| **Trade-off** | You win one thing and pay with another |
| **Baseline** | The model before the change. You compare with it |
| **Quality regression** | After the change something works worse than before |

!! First FP8, then 4 bits, then a smaller or distilled model.
!! Order when you combine: distill, prune, quantize, compile.
!! Test with your own tasks and your hard cases, then switch step by step.

?? Your server has 200 users per card and long prompts. FP8 or 4 bit weights?
FP8 on an H100: it also doubles the calculating speed, which big batches and long prompts need.
?? How big are the weights of a 32B model in 4 bits, roughly?
32 × 0.56 = about 18 GB.
?? Why is quantization the last step after training?
Training needs exact numbers, and every later change would make the scales wrong.
?? When is a distilled model better than a quantized one?
For a narrow task with very many requests, when a factor of 10 in cost is needed.
?? Which questions should a test contain above all?
Your own real tasks, and the hard ones among them: long texts, numbers, code.
