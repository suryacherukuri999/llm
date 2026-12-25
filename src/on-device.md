title: On-device inference: models on your laptop and phone
sum: No internet, no bill, and nobody reads along. But little memory, slow memory and a small battery. What really fits, how fast it can get, why phones slow down after two answers, and how apps share the work with a server.
words: on-device edge inference local llm phone laptop npu apple intelligence gemini nano gemma 4 e2b mlx ollama llama.cpp unified memory battery thermal throttling privacy offline hybrid cloud small language model slm per-layer embeddings
---
Until now the model lived in a data centre, on cards that cost about 30,000 dollars each. But small models run on the device in your pocket. The physics is the same as before: the model must **fit**, and the [memory speed decides](memory-bound.html) how fast it writes. Only all the numbers are smaller, and there is a new enemy: **heat**.

> ex: A camping stove|At home you have a big kitchen with a gas line. On a camping trip you have a small stove and one gas bottle. You can cook a good soup on it, for yourself. You will not cook a wedding dinner, and after an hour the bottle is empty.

## Why at all?
::stack Four good reasons, and four limits
cols: Reason | Limit
{good} **Private**: the text never leaves the device | **Memory**: 8 to 16 GB for everything
{good} **Always there**: in the plane, in the cellar | **Speed**: the memory is 40 times slower than on an H100
{good} **Quick start**: no way through the net | **Battery and heat**
{good} **No bill** for each question | **Quality**: small models know less
::

## Does it fit, and how fast can it be?
The two lines of arithmetic from [memory-bound](memory-bound.html) are enough. Size = weights × bits. Highest speed = memory speed ÷ size:

```python
def plan(name, billions, bits, free_gb, gb_per_s):
    size = billions * bits / 8                          # GB of weights
    if size > free_gb:
        return f"{name}: {size:.1f} GB do not fit into {free_gb} GB"
    return f"{name}: {size:.1f} GB, at most {gb_per_s / size:.0f} tokens per second"

phone, laptop = (4, 80), (100, 614)                     # free GB, GB per second
print(plan("3B on a phone ", 3, 4.5, *phone))           # 1.7 GB, at most 47 tokens per second
print(plan("8B on a phone ", 8, 4.5, *phone))           # 4.5 GB do not fit into 4 GB
print(plan("8B on a laptop", 8, 4.5, *laptop))          # 4.5 GB, at most 136 tokens per second
print(plan("70B on a laptop", 70, 4.5, *laptop))        # 39.4 GB, at most 16 tokens per second
```

::bars How fast is the memory? (GB per second)
Good phone, 2026 | about 80 | 80 | hot
Normal PC, only the processor | about 90 | 90 | hot
Laptop with M5 Max | 614 | 614 | warm
Gaming card RTX 4090 | 1,008 | 1008 | warm
H100 | 3,350 | 3350 | good
::

A phone also needs memory for everything else. An app that takes too much is simply closed by the system:

::mem A phone with 12 GB
unit: GB
max: 12
bar Memory :: 5 system:cool; 3 open apps:cool; 1.7 model 3B, 4 bits:ok; 0.3 KV cache:warm; 2 free:gap
::

So phones use models with 1 to 4 billion parameters and [4 bits](quantization.html) or less. On a laptop with 32 GB you can run 8B to 30B, with 128 GB even [mixtures of experts](mixture-of-experts.html) of 120B, because only a few experts are read for each token.

## Three chips in one device
::stack Who does what in a phone or a new laptop?
cols: Chip | Good at | In an LLM
{plain} CPU | everything, a little | tokenizer, sampling, small models
{good} GPU | many calculations at once | reading and writing
{tcp} NPU | few-bit multiplications with little power | reading, and always-on tasks
::

All three share the **same** memory. That is good, because nothing has to be copied. But the NPU cannot write faster than the memory delivers. A big number such as "80 TOPS" (trillions of small calculations per second) helps with reading the prompt, hardly with writing.

And reading is where small devices are weakest. A long document takes many seconds before the first word:

::bars A question with 16,000 tokens of text, model gpt-oss-120b (measured by testers, 2026)
Laptop M5 Max: read | 5.9 s | 5.9 | hot
Workstation card RTX Pro 6000: read | 2.8 s | 2.8 | warm
Laptop: write 200 tokens | 2.6 s | 2.6 | cool
Workstation card: write 200 tokens | 1.0 s | 1 | good
::

So short prompts are important, and the [cache of the fixed beginning](prefix-caching.html) can be stored in the flash memory.

## The new enemy: heat
A data centre has fans and water. A phone has your hand. In 2026 testers let a phone write 20 answers in a row with a 1.5B model:

::curve iPhone 16 Pro, 20 answers one after the other (measured, 2026)
x: number of the answer
y: tokens per second
xr: 1, 20
yr: 0, 45
xt: 1=1, 5=5, 10=10, 15=15, 20=20
yt: 0=0, 20=20, 40=40
line speed [hot]: 1 37.6, 2 37.6, 3 25.3, 7 25.3, 8 22.6, 20 22.6
mark 3 25.3 ar: warm: slower
mark 8 22.6 ar: hot
::

After two answers a third of the speed was gone. The 20 answers needed 10% of the battery. On another phone the system pushed the graphics chip down to its lowest speed at the sixth answer, and the test ended there. So the honest question is not "how fast?", but "how fast after five minutes?".

What helps: write less, use a smaller model, let the chip run a little **slower** (which needs much less power), and do long jobs when the phone is charging.

## Tricks for tiny memory
::stack Three ideas from real phones
cols: Idea | How
{good} **Fewer bits, learned** | the model is [trained with 2 to 4 bits](quantization-kinds.html), so it knows the rounding. Gemma 4 E2B needs 1.1 GB on a phone instead of 11 GB
{good} **One model for all apps** | the system keeps one base model, and each task brings a small [LoRA](lora.html)
{good} **Leave most of it in the flash** | see the picture below
::

::flow A 20B model on a small device (Apple, 2026)
Question:c@0,0 | Choose the experts once:hl@1,0 | Flash memory, all 20B:st@2,0
Common part, always there:s@0,1 | Working memory, 1 to 4B:cache@1,1 | Answer:ok@2,1
Question > Choose the experts once
Choose the experts once > Flash memory, all 20B
Flash memory, all 20B > Working memory, 1 to 4B: load
Common part, always there > Working memory, 1 to 4B
Working memory, 1 to 4B > Answer
::

In a normal [mixture of experts](mixture-of-experts.html) each **token** chooses its experts. Flash memory is far too slow for that. So here the choice is made once for the whole question, and only now and then again.

## Share the work with a server
Most products are mixed. The device does what it can, and only the rest travels:

::flow Who answers?
Question:c@0,0 | Private or no internet?:p@1,0 | Small model here:ok@2,0
Easy?:p@1,1 | Large model on the server:s@1,2
Question > Private or no internet?
Private or no internet? +> Small model here: yes
Private or no internet? > Easy?: no
Easy? +> Small model here: yes
Easy? > Large model on the server: no
::

Good on the device: summaries, better wording, sorting mails, dictation, translation, questions about your own notes. Better on the server: hard problems, long texts, many tools.

> tip: Say it like this in an interview|"On device I am limited by memory size, memory bandwidth and heat. Decode speed is bandwidth divided by model size, so a 3B model at 4 bits gives at most about 45 tokens per second on a phone. I would use a small quantization-aware trained model, a shared base with LoRA adapters, short prompts with a cached prefix, and route hard requests to the cloud. And I measure sustained speed, not the first run, because phones throttle."

## The official words
| They say | It means |
| **Edge inference** | The model runs on the device itself, not in a data centre |
| **Small language model (SLM)** | A model with up to some billion parameters |
| **Thermal throttling** | The chip slows down because it is too hot |
| **Unified memory** | All chips of the device share one memory |
| **Ollama, MLX, llama.cpp** | Programs that run a model on your own computer |

!! On a device the model must fit and memory speed decides the writing speed, like everywhere.
!! Heat is the third limit: measure the speed after some minutes, not in the first second.
!! Small local model for easy and private things, large server model for the rest.

?? Why does an NPU with many TOPS not write faster?
Writing is limited by the memory speed, and the NPU uses the same memory as the other chips.
?? How many tokens per second can a 4 GB model reach at most with 80 GB per second?
80 ÷ 4 = 20 tokens per second.
?? Why does a phone become slower after some answers?
It gets hot and lowers its clock to protect itself. In the test the speed fell from 38 to 23 tokens per second.
?? How can a model with 20 billion parameters run on a small device?
Most experts stay in the flash memory. For each question only 1 to 4 billion parameters are loaded into the working memory.
?? When do you send a question to the server instead?
When it is hard, needs a long text or many tools, and is allowed to leave the device.
