title: Chunked prefill: long questions in small bites
sum: One user sends a whole report, and the text of all others stops for a second. The cure: cut the reading into pieces and mix them with the writing. How the token budget works and how to choose it.
words: chunked prefill sarathi splitfuse stall free scheduling token budget max_num_batched_tokens inter-token latency itl interference long prompt mixed batch
---
With [continuous batching](batching.html) new people may come in at any time. But a newcomer must first be **read** ([prefill](prefill-decode.html)), and that can take much longer than one writing step. In the simple version everybody waits. This page shows the problem, the cure, and the one number that you must choose.

> ex: The supermarket till|A person with a full trolley stands at the only till. Behind them wait ten people with one apple each. A friendly cashier takes some things from the trolley, then one apple, some things, one apple. The trolley is finished only a little later, and nobody with an apple must wait long.

## The problem
Anna, Ben and Cara are reading their answers, word by word. Dev sends a report with 20,000 tokens. The card needs 0.8 seconds for it (Llama 3.1 8B on an H100, at half of its top speed). In this time nobody else gets a word:

::lanes Without a cure: one long reading step stops all others
x: 0, 0.3 s, 0.6 s, 0.9 s, 1.2 s, 1.5 s
lane Anna, Ben, Cara :: 0-1 words flow:ok; 1-3.75 nothing:hot; 3.75-5 words flow:ok
lane Dev :: 1-3.75 all 20,000 tokens are read:warm; 3.75-5 words flow:ok
::

The average speed still looks fine. But the text jerks, and the bad value shows up in the [p99 of the time between tokens](latency-measures.html).

## The cure: a budget for every step
Give every step a fixed number of tokens, for example 2,048. First come the writers: one token each. What is left is filled with a piece of the long prompt:

::cells One step with a budget of 2,048 tokens and 32 writers
row In this step: 32 writers:ok, 2016 tokens of Dev's report:warm
row Next step: 32 writers:ok, 2016 more tokens of Dev:warm
row ... last one: 32 writers:ok, the rest of Dev:warm, room for a new prompt:cool
::

::batch Reading and writing in the same steps
x: steps
row Anna: A, A, A, A, A, A, A, A
row Ben: B, B, B, B*, Cp, C, C, C
row Dev: Dp, Dp, Dp, Dp, Dp, D, D, D
say: p=reads a piece, d=writes a word
order: A, B, C, D
key: A = Anna, B = Ben, C = Cara, D = Dev
::

::lanes With chunks: short breaks instead of a long one
x: 0, 0.3 s, 0.6 s, 0.9 s, 1.2 s, 1.5 s
lane Anna, Ben, Cara :: 0-1 words flow:ok; 1-1.3 w:ok; 1.3-1.6 w:ok; 1.6-1.9 w:ok; 1.9-2.2 w:ok; 2.2-2.5 w:ok; 2.5-2.8 w:ok; 2.8-3.1 w:ok; 3.1-3.4 w:ok; 3.4-3.7 w:ok; 3.7-4 w:ok; 4-5 words flow:ok
lane Dev :: 1-1.3 :warm; 1.3-1.6 :warm; 1.6-1.9 :warm; 1.9-2.2 :warm; 2.2-2.5 :warm; 2.5-2.8 :warm; 2.8-3.1 :warm; 3.1-3.4 :warm; 3.4-3.7 :warm; 3.7-4 :warm; 4-5 words flow:ok
::

And there is a second win. A writing step uses the calculating units of the card only a little, because it [waits for the memory](memory-bound.html). A piece of reading is much calculation with few trips. Both in one step use both parts of the card.

## Is that allowed?
Yes. The result is exactly the same. The [KV cache](kv-cache.html) keeps what was read in the earlier pieces. The next piece looks at the cache and at itself:

::matrix The second piece of a prompt: tokens 5 to 8
[may look at] tight
cols: 1, 2, 3, 4, 5, 6, 7, 8
rows: 5, 6, 7, 8
:cool, :cool, :cool, :cool, :ok, , , 
:cool, :cool, :cool, :cool, :ok, :ok, , 
:cool, :cool, :cool, :cool, :ok, :ok, :ok, 
:cool, :cool, :cool, :cool, :ok, :ok, :ok, :ok
note: Blue: comes from the cache of the first piece. Green: new in this step. Nobody looks into the future, as always.
::

## How large should the budget be?
This is a question of who waits. We calculated Dev's 20,000 tokens with 32 others writing:

::matrix Small budget: smooth for the others. Large budget: quick for Dev
[result]
cols: steps, longest pause of the others, Dev's first word after
rows: 512 tokens, 2048 tokens, 8192 tokens, everything at once
42, 0.03 s:ok, 1.17 s:warm
10, 0.11 s:ok, 0.90 s:ok
3, 0.36 s:warm, 0.84 s:ok
1, 0.83 s:hot, 0.83 s:ok
::

- **Too small**: many steps, and each one must carry all the weights again. Dev waits longer.
- **Too large**: the pauses come back.
- A good start: take the longest pause that you accept, and calculate how many tokens fit into this time.

::curve The longest pause between two words of the others
x: budget in tokens per step
y: pause in ms
xr: 256, 20000
yr: 0, 860
xlog
xt: 256=256, 512=512, 1024=1024, 2048=2048, 4096=4096, 8192=8192, 20000=all
yt: 0=0, 200=200, 400=400, 600=600, 800=800
line pause [hot]: 256 20, 512 33, 1024 59, 2048 106, 4096 194, 8192 362, 20000 827
band 256 2048 [good]: the text looks smooth
::

In vLLM this number is `max_num_batched_tokens`. Its documentation says: small values like 2,048 give a smooth text, values above 8,192 give the most tokens in total. Chunked prefill is switched on by default.

## The planner in a few lines
```python
def plan(budget, writers, readers):                # readers: name -> tokens left to read
    step = [(name, 1) for name in writers]         # 1. everybody who writes: one token
    left = budget - len(step)
    for name in list(readers):                     # 2. fill the rest with pieces
        piece = min(left, readers[name])
        if piece == 0:
            break
        step.append((name, piece))
        left -= piece
        readers[name] -= piece
        if readers[name] == 0:                     # completely read: writes from now on
            del readers[name]
            writers.append(name)
    return step

writers, readers = ["Anna", "Ben"], {"Dev": 2500, "Eve": 300}
for _ in range(4):
    print(plan(1000, writers, readers))
# [('Anna', 1), ('Ben', 1), ('Dev', 998)]
# [('Anna', 1), ('Ben', 1), ('Dev', 998)]
# [('Anna', 1), ('Ben', 1), ('Dev', 504), ('Eve', 300)]
# [('Anna', 1), ('Ben', 1), ('Dev', 1), ('Eve', 1)]
```

The idea was published as **Sarathi-Serve** in 2024. There a server could take up to 2.6 times as many requests with the same limits for the waiting time (Mistral 7B on one card).

> note: One long prompt after the other|If three people send a book at the same time, their pieces fill the whole budget, and short questions wait behind them. So engines can also limit how many tokens one long prompt may take per step. In vLLM: `long_prefill_token_threshold`.

## Chunks or separate machines?
::stack Two answers to the same problem
cols: | Chunked prefill | [Separate machines](disaggregation.html)
{good} Idea | mix reading and writing in small pieces | some cards only read, others only write
{warm} Pauses | short | none
{tcp} Needs | one setting | a fast network and more cards
{plain} Good for | nearly everybody | large services with strict limits
::

> tip: Say it like this in an interview|"A long prefill blocks the decode of all running requests, which shows as ITL spikes. Chunked prefill splits it and packs each iteration with all decodes first, then prefill chunks up to a token budget. The budget trades TTFT against ITL. It also improves utilisation, because compute-bound prefill fills the idle compute of memory-bound decode."

## The official words
| They say | It means |
| **Inter-token latency (ITL)** | The pause between two tokens |
| **Interference** | The reading of one user slows down the writing of the others |
| **Stall-free scheduling** | The writers never stop for a long prompt |
| **Dynamic SplitFuse** | The same idea in DeepSpeed, 2023 |

!! Without chunks a long question stops the text of everybody else.
!! Every step gets a token budget: first one token for each writer, then pieces of prompts.
!! A small budget is smooth for the writers, a large one is quicker for the newcomer.

?? Why do the writers come first when the step is filled?
They need only one token each, and a pause is visible for them at once.
?? Does chunking change the answer of the model?
No. The later pieces read the cache of the earlier ones, so the calculation is the same.
?? The p99 of the time between tokens is 700 ms, the average 20 ms. What do you suspect?
Long prompts are read in one step, or the budget is too large.
?? What is the price of a very small budget?
More steps, and in every step all weights are fetched. The newcomer waits longer.
?? Why does a mixed step use the card better?
Writing uses the memory, reading uses the calculating units.
