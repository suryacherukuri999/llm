title: Names and sizes of models
sum: Qwen3-30B-A3B-Instruct-2507-FP8 looks like a password. After this page you can read it like a car label, and you know which size runs where.
words: model names 8b 70b instruct chat base thinking reasoning distill awq gguf fp8 moe a3b open weights closed models gpt claude gemini llama qwen deepseek mistral gemma kimi license choose a model api or self host leaderboard
---
Every week there is a new model with a strange name. But the names follow a pattern. Once you can read them, you know how large a model is, what it is made for and how much memory it needs.

> ex: The label on a car|"Golf 2.0 TDI" tells you the family, the size of the engine and the fuel. A model name works the same way: family, size, what it was trained for, how it is packed.

## Read a name from left to right
::note Qwen3-30B-A3B-Instruct-2507-FP8, piece by piece
Qwen3 || Family and version: the third generation of Qwen, made by Alibaba
30B || 30 billion parameters in total ("B" is billion)
A3B || Only 3 billion of them are **active** for each token. So it is a [mixture of experts](mixture-of-experts.html)
Instruct || Trained to follow instructions, not only to continue text
2507 || A date: the version of July 2025
FP8 || The numbers are stored in [8 bits](low-bit-formats.html): about 30 GB instead of 60
::

::stack The words at the end, and what they tell you
cols: Word in the name | What it means | Use it when
{plain} Base | Only continues text, not yet an assistant | You want to train it further yourself
{tcp} Instruct, Chat, it | Follows instructions and chats | Nearly always
{app} Thinking, Reasoning, R1 | Writes long thoughts before the answer | Maths, planning, hard code
{ip} Coder, VL, Embedding | Made for code, for pictures, for search | That special job
{eth} Distill | A small model that [learned from a large one](distillation.html) | You want much of the skill in a small size
{bits0} AWQ, GPTQ, GGUF, FP8, INT4 | Packed smaller: [quantized](quantization.html) | Memory is tight
::

## Closed or open?
::flow Two ways to get an answer
You:c@0,1 | Address of the maker:x@1,0 | Their graphics cards:x@2,0
Model file:db@1,2 | Your graphics card:ok@2,2
You > Address of the maker: closed model
Address of the maker > Their graphics cards
You > Model file: open weights
Model file > Your graphics card: download
::

- **Closed models** (GPT, Claude, Gemini and others): you send text over the internet and pay per token. The maker keeps the file, and often does not even say how large it is.
- **Open weights** (Llama, Qwen, DeepSeek, Kimi, Mistral, Gemma, gpt-oss and others): you may download the numbers and run them where you like.

Read the **licence** before you build a product. Apache 2.0 and MIT allow nearly everything. Some makers have their own rules, for example a limit for companies with very many users.

::tables Families you will hear about (end of 2026)
[families] name, maker, weights
GPT, OpenAI, closed
Claude, Anthropic, closed
Gemini, Google, closed
gpt-oss, OpenAI, open !ok
Llama, Meta, open !ok
Gemma, Google, open !ok
Qwen, Alibaba, open (most) !ok
DeepSeek, DeepSeek, open !ok
Kimi, Moonshot AI, open !ok
Mistral, Mistral AI, open (many) !ok
::

New versions come every few months. So learn how to judge a model, not the list.

## Which size runs where?
::mem What the weights alone need in 4 bit, against the memory of common machines
unit: GB
max: 80
bar 8B, fits a laptop or a good phone :: 4 weights:ok
bar 32B, fits one gaming card with 24 GB :: 16 weights:ok
bar 70B, fits one data centre card with 80 GB :: 35 weights:warm
bar 120B, just fits the same card :: 60 weights:warm
line 24: gaming card
line 80: data centre card
::

::bars The giants need many cards at once (weights in 4 bit)
70B | 35 GB | 35 | good
DeepSeek-V3, 671B | 336 GB | 336
DeepSeek-V4-Pro, 1.6T | 800 GB | 800
Kimi K3, 2.8T | 1,400 GB | 1400 | hot
::

Beside the weights there must be room for the working memory of each chat, the [KV cache](kv-cache.html). What really fits: [the memory of a GPU](gpu-memory.html).

### Total and active
Giant models are mostly mixtures of experts. Two numbers count, and they mean different things:

::stack Two numbers, two costs
cols: Number | Example: DeepSeek-V3 | It decides
{hot} Total parameters | 671 billion | How much **memory** you need
{good} Active parameters | 37 billion | How much **calculating** each token costs
::

## Where can you run it?
::steps Five ways, from "no work" to "all the work"
The maker's API | You send text and pay per token. No machine of your own | easiest
A cloud platform | The same models inside the cloud your company already uses | contracts, data rules
An inference provider | Runs open models for you on its own cards | cheap for open models
Your own servers | You rent or buy graphics cards and run the file | full control, full work
Your own laptop | Small models, also without internet | private, free, slower
::

Your own servers pay off only if they are busy most of the day. An idle card costs the same as a working one. How to calculate it: [cost per million tokens](cost-per-token.html).

## How to choose
::flow Start small, and let your own examples decide
What must it do? 50 real examples:c@0,0 | Cheapest model that might do it:s@1,0
Good enough?:p@1,1
Take it:ok@0,1 | One size larger, or a thinking model:w@2,1
What must it do? 50 real examples > Cheapest model that might do it
Cheapest model that might do it > Good enough?
Good enough? +> Take it: yes
Good enough? => One size larger, or a thinking model: no
::

> warn: Do not trust a ranking blindly|Public tests get old: when all good models score 90%, they say nothing any more. Some test questions have slipped into the training text. And your task is not their task. Fifty of your own examples tell you more than any table.

## The official words
| They say | It means |
| **Mixture of experts (MoE)** | Only a part of the weights works for each token |
| **License** | The rules for what you may do with the weights, for example sell a product |
| **Leaderboard** | A public ranking of models by their test results |
| **Frontier model** | One of the strongest models of its time |
| **Knowledge cutoff** | The date after which the model has read nothing |

!! I read a model name as family, size, active size, training and number format. "30B-A3B" means 30 billion in memory, 3 billion calculated per token.
!! I start with the smallest model that passes my own test set, and go up only if it fails.
!! Hosted models win at low or uneven traffic. Self-hosting wins with steady high traffic, strict data rules, or a model that you have fine-tuned yourself.

?? What does A3B in a name mean?
Three billion parameters are active for each token. The model is a mixture of experts: it picks a few experts per token and leaves the others out.
?? What is the difference between a Base and an Instruct model?
Base only continues text. Instruct was trained further to answer questions and follow instructions.
?? How much memory do the weights of a 32B model need in 4 bit?
About 16 GB: 32 billion × half a byte.
?? What does "open weights" not include?
Usually the training text and the training code. You can run and change the model, but not rebuild it from zero.
?? Why does a mixture of experts need so much memory although it is fast?
All experts must lie in memory, because each token may need another one. But only a few of them are calculated per token.
