title: Reasoning models: think first, then answer
sum: Some models write thousands of tokens for themselves before the answer begins. Why that helps, how they learn it, and what it means for memory, waiting time and price.
words: chain of thought cot thinking tokens o1 deepseek r1 r1-zero grpo reinforcement learning verifiable rewards test-time compute reasoning effort budget self-consistency overthinking aha moment think tags distillation hidden reasoning thinking models
---
A normal model must start its answer at once. For "What is the capital of France?" that is fine. For a problem with six steps it is like asking a person to shout the result the moment you stop speaking. A **reasoning model** first writes down its thoughts, as long as it needs, and then gives the answer.

> ex: In your head or on paper|What is 17 × 24? Said at once, most people guess. With a sheet of paper you write 17 × 20 = 340, 17 × 4 = 68, together 408. You are not smarter than before. You had more time, and you could **write things down**.

::stack "Anna has 3 boxes with 12 eggs. 5 are broken. A cake needs 8 eggs. How many cakes?"
cols: | What the model writes
{hot} At once | "4 cakes." (wrong)
{good} With steps | "3 × 12 = 36 eggs. 36 − 5 = 31. 31 ÷ 8 = 3.9, so **3 cakes**."
::

## Why does writing help a machine?
For each token the text runs [once through all blocks](whole-model.html). This is always the same amount of calculation, whether the question is easy or hard. Who must answer with one token has exactly one pass for the whole problem. Who writes 50 tokens first has 50 passes, and each new pass can read the results of the ones before.

::bars Calculation that goes into the answer
Answer at once | 1 pass | 1 | hot
With 50 tokens of steps | 51 passes | 51 | good
::

In 2022 researchers noticed that it is enough to show the model a few examples with steps. This is called **chain of thought** [prompting](prompting.html). Since late 2024 (OpenAI's o1, then DeepSeek-R1 in January 2025) models are **trained** for it. Their text has two parts:

::tokens What the model really writes
row Thoughts: <think>{hot}| 3{warm}| ×{warm}| 12{warm}| ={warm}| 36{warm}| ...{warm}| wait{warm}| ...{warm}| </think>{hot}
row Answer: 3{ok}| cakes{ok}| .{ok}| <end>{ok}
note: Between the two signs the model talks to itself. Apps usually hide this part or show a short summary.
::

## How does a model learn to think?
Nobody can write perfect thoughts for a million problems. The trick: use problems whose **result** can be checked by a program, such as mathematics or code with tests. Then let the model try. How it thinks is its own business, only the result counts.

::flow Learning with a rule instead of a judge
One problem:c@0,0 | The model writes 16 solutions:hl@1,0 | A program checks each result:s@2,0
Right ones become more likely:ok@1,1 | Compare with the average of the 16:p@2,1
One problem > The model writes 16 solutions
The model writes 16 solutions > A program checks each result
A program checks each result > Compare with the average of the 16
Compare with the average of the 16 => Right ones become more likely
Right ones become more likely ~> The model writes 16 solutions: next round
::

The method with the group is called **GRPO** (group relative policy optimization). In [RLHF](rlhf-dpo.html) a helper model has to predict how many points are normal. GRPO needs no helper: the average of the group is the measure.

::matrix Eight solutions for one problem: two are right
[ ]
cols: 1, 2, 3, 4, 5, 6, 7, 8
rows: right?, points, compared with the group
yes, no, no, yes, no, no, no, no
1, 0, 0, 1, 0, 0, 0, 0
+1.7:ok, −0.6:hot, −0.6:hot, +1.7:ok, −0.6:hot, −0.6:hot, −0.6:hot, −0.6:hot
note: Solutions 1 and 4 are made more likely, the others a little less likely.
::

```python
import numpy as np

points = np.array([1, 0, 0, 1, 0, 0, 0, 0.0])          # checked by a program
advantage = (points - points.mean()) / points.std()    # better or worse than the group?
print(advantage.round(1))   # [ 1.7 -0.6 -0.6  1.7 -0.6 -0.6 -0.6 -0.6]
```

If all eight are right, or all wrong, nothing can be learned: everybody is average. So the problems must be neither too easy nor too hard.

DeepSeek did this with a plain base model and saw something remarkable. The answers grew longer by themselves. The model began to write "wait", to check its steps and to try a second way. Nobody had shown it that.

::bars DeepSeek-R1-Zero in a hard mathematics contest (AIME 2024)
Before this training | 15.6% | 15.6 | hot
After it | 77.9% | 77.9 | good
::

::steps From the experiment to a product (DeepSeek-R1)
R1-Zero | only rewards, no examples | strong, but hard to read
A few thousand clean examples | thoughts that people can read | the start
Rewards again | also for staying in one language | the main training
Mix in normal tasks | writing, chat, politeness | SFT, then a last round
Teach small models | 800,000 solutions as examples | [distillation](distillation.html)
::

## What it means for the server
Thinking is writing. All the costs of [decode](prefill-decode.html) come many times over.

::bars Tokens per hard mathematics problem (measured by DeepSeek)
A normal model of 2024 (GPT-4o) | 711 tokens, 25% solved | 711 | good
DeepSeek-R1 | 8,793 tokens, 62% solved | 8793 | hot
::

::stack 12 times more tokens: what follows?
cols: What | For 8,793 thinking tokens
{hot} Time | about 88 seconds at 10 ms per token
{hot} [KV cache](kv-cache-size.html) | 1.15 GB for one user with Llama 3.1 8B
{warm} Price | thoughts are billed as output, even if you never see them
{warm} First token | must be measured until the first **visible** token
{good} Prefill | hardly matters here: short question, long text
::

So reasoning models made fast decoding important: [speculation](speculative-decoding.html), smaller caches ([MLA](mqa-gqa-mla.html)) and cards with fast memory. And users wait, so good apps show a short summary of the thoughts:

::lanes What the user sees
x: 0, 20 s, 40 s, 60 s, 80 s, 100 s
lane Model :: 0-4.4 thinks:warm; 4.4-5 answer:ok
lane Screen, plain :: 0-4.4 nothing:hot; 4.4-5 answer:ok
lane Screen, better :: 0-1.5 "I check the units":cool; 1.5-3 "second way":cool; 3-4.4 "compare":cool; 4.4-5 answer:ok
::

### In a long chat
Many models throw their old thoughts away before the next question. That saves room in the [context window](context-window.html). But the text now differs from what the server has in its [prefix cache](prefix-caching.html), so everything behind the first removed thought must be read again:

::cells The second question of a chat
row Round 1: question:ok, thoughts:warm, answer:ok
row Round 2: question:ok, answer:hot, new question:hot
note: Only the first box is found in the cache. The old answer now stands in another place.
::

## How long should it think?
More thinking helps, but each doubling helps less, and at some point the model turns in circles (**overthinking**). For easy questions it is wasted money.

::curve More thinking, less and less gain (typical shape)
x: thinking tokens
y: solved
xlog
xr: 250, 32000
yr: 0, 100
xt: 250=250, 1000=1000, 4000=4000, 16000=16 000, 32000=32 000
yt: 0=0, 25=25%, 50=50%, 75=75%, 100=100%
line hard problems [hot]: 250 12, 500 20, 1000 31, 2000 43, 4000 53, 8000 60, 16000 64, 32000 65
line easy questions [good]: 250 93, 500 95, 1000 96, 32000 96
::

::stack The knobs
cols: Knob | What it does
{good} Effort: none, low, medium, high ... | the usual setting in APIs
{plain} Budget | stop thinking after so many tokens and answer
{plain} Largest answer | counts thoughts too. Too small, and you pay for thoughts without getting an answer
{tcp} Route | a small model for easy questions, thinking only for hard ones: [gateway](gateway.html)
::

There is also a way without any training, **self-consistency**: let the model solve the problem several times and take the answer that comes most often. If a single try is right in 70% of the cases, and the tries are independent, the majority is right more often:

::bars The most frequent of n answers
1 try | 70% | 70 | hot
3 tries | 78% | 78 | warm
5 tries | 84% | 84 | good
15 tries | 95% | 95 | good
::

> warn: Thoughts are not a protocol|The written thoughts help the model, but they are not always the true reason for the answer. Do not use them as proof, and do not show them unchecked to customers.

> tip: Say it like this in an interview|"Reasoning models trade tokens for accuracy: every extra token is another forward pass, and the text is the working memory. They are trained with reinforcement learning on problems with checkable answers, for example GRPO, which normalises the rewards inside a group of samples. For serving this means outputs of thousands of tokens, so decode speed, KV cache size and cost per request dominate, and I control them with effort levels and routing."

## The official words
| They say | It means |
| **Chain of thought (CoT)** | The written steps before the answer |
| **Test-time compute** | Let the model think longer, instead of training a larger one |
| **Verifiable reward** | A program can check the result: right or wrong |
| **Hidden reasoning tokens** | Thoughts that you pay for but do not see |

!! A model does a fixed amount of work per token. Thinking tokens give it more work and a place for notes.
!! GRPO: write many solutions, check them by a rule, strengthen those that are better than the group.
!! Thinking multiplies the output: about 12 times more tokens per hard problem means more time, more KV cache and a higher price.

?? Why can a model not simply "think harder" within one token?
Each token gets one pass through the same blocks. More work is only possible with more tokens.
?? What kind of problems are needed for this training?
Problems whose result a program can check, such as mathematics with a known result or code with tests.
?? What does GRPO use instead of a helper model?
The average points of a group of answers to the same question.
?? Why can the output limit be dangerous with these models?
Thoughts count too. The limit may be reached before the answer starts, and you pay without getting anything.
?? When is a reasoning model the wrong choice?
For easy or urgent tasks: looking something up, short chats, simple sorting. A normal model is quicker and cheaper.
