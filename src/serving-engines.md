title: vLLM, SGLang and the others
sum: Nobody writes a server for LLMs alone. What is inside such an engine, which ones exist, how to start one, which settings matter first, and how to choose.
words: vllm sglang tensorrt-llm llama.cpp ollama tgi mlx serving engine inference server openai compatible api dynamo llm-d kserve ray serve gguf vllm serve configuration
---
All the tricks of the last pages are already built: [continuous batching](batching.html), [PagedAttention](paged-attention.html), [prefix caching](prefix-caching.html), [quantization](quantization.html), [speculative decoding](speculative-decoding.html). A program that does all this is called a **serving engine**. In an interview you should know the big names, what they are made of, and which one you would take.

> ex: Cars|A delivery van, a racing car and a bicycle all bring you from A to B. The van carries much every day. The racing car wins by seconds, but needs a team of mechanics. And for 500 metres the bicycle is perfect.

## Inside an engine
::flow The way of a request through the engine
Web part:c@0,0 | Tokenizer:s@1,0 | Scheduler:hl@2,0
Detokenizer:s@0,1 | Sampler:s@1,1 | Model runner on the cards:w@2,1
KV cache manager:db@2,2
Web part > Tokenizer
Tokenizer > Scheduler
Scheduler > Model runner on the cards: next step
Model runner on the cards > Sampler: logits
Sampler > Detokenizer: tokens
Detokenizer > Web part: text
Model runner on the cards <> KV cache manager
::

::stack Who does what?
cols: Part | Job | Lesson
{plain} Web part | speaks HTTP, looks like the API of OpenAI | [streaming](streaming.html)
{hot} Scheduler | plans every step | [scheduling](scheduling.html)
{tcp} KV cache manager | gives out blocks, finds old ones | [paged attention](paged-attention.html)
{warm} Model runner | calculates, on one or many cards | [many cards](parallel-serving.html)
{good} Sampler | chooses the token, checks the grammar | [temperature](temperature.html), [JSON](structured-output.html)
::

## The big names
::stack Engines (as of December 2026)
cols: Engine | Known for | Take it when
{hot} **vLLM** | PagedAttention. Huge number of models and cards, large community | you do not know better: a good first choice
{tcp} **SGLang** | RadixAttention, very fast with shared beginnings and JSON. Runs on hundreds of thousands of cards | large services, agents, big MoE models
{good} **TensorRT-LLM** | made by NVIDIA, squeezes the last percent from NVIDIA cards | one fixed model, much traffic, only NVIDIA
{warm} **llama.cpp**, **Ollama** | runs everywhere: laptop, Mac, telephone. [GGUF files](gguf.html) | your own computer, small offices
{app} **MLX** | made by Apple for its own chips | a Mac
{plain} **TGI** | the engine of Hugging Face, now only maintained | old projects. Hugging Face itself recommends vLLM or SGLang
::

The first three are close to each other. Who is fastest changes every few months and depends on the model. Do not believe a table: [measure with your own texts](benchmarking.html).

## Start one
::note The first server with vLLM
pip install vllm || Linux with a graphics card
vllm serve Qwen/Qwen3-8B || loads the model from Hugging Face and opens port 8000
--max-model-len 16384 || longest text. The model can do more, but nobody needs it here
--gpu-memory-utilization 0.92 || share of the card that vLLM may take
--max-num-batched-tokens 4096 || budget per step: smooth text or more throughput
--quantization fp8 || smaller weights, if the card can do FP8
::

And a client in Python (it is the same for all engines, because they copy the API of OpenAI):

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
stream = client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=[{"role": "user", "content": "Why did the soup burn?"}],
    temperature=0.7,
    max_tokens=200,
    stream=True,
)
for part in stream:
    print(part.choices[0].delta.content or "", end="", flush=True)
```

The others start in a similar way: `sglang serve MODEL`, `trtllm-serve MODEL`, `llama serve -hf REPO`, `ollama run NAME`.

## Read what it tells you
::note Lines in the log of vLLM and what they mean
GPU KV cache size: 427,500 tokens || so many tokens of all users together fit into the card
Maximum concurrency for 16,384 tokens per request: 26.09x || 26 users, if everybody uses the full length
Running: 90 reqs, Waiting: 0 reqs || 90 people in the batch, nobody waits
Waiting: 35 reqs || too many people, or too little memory
Preempted ... RECOMPUTE || the cache was full, somebody must be read again
::

::steps Which settings first?
Does it fit? | `max-model-len` as small as your texts allow, then quantization, then more cards.
Do people wait? | Look at the KV cache. Full: more memory or fewer users. Not full: raise `max-num-seqs`.
Does the text jerk? | Make `max-num-batched-tokens` smaller.
Is the first word slow? | Is prefix caching on, and does the prompt [start with the fixed part](prefix-caching.html)?
Single users too slow? | [MTP or EAGLE](medusa-eagle.html), a smaller model, more cards per copy.
::

## What stands above the engine?
An engine runs one model on some cards. For a whole service more is needed:

::flow Layers of a service
Gateway: who are you, how much may you?:c@0,0
Router: which copy? KV-aware:lb@0,1
Engine copies: vLLM, SGLang, TensorRT-LLM:hl@0,2
Cards:db@0,3
Gateway: who are you, how much may you? > Router: which copy? KV-aware
Router: which copy? KV-aware > Engine copies: vLLM, SGLang, TensorRT-LLM
Engine copies: vLLM, SGLang, TensorRT-LLM > Cards
::

**NVIDIA Dynamo** and **llm-d** are such upper layers: router, separate prefill and decode groups, a cache over several machines, a planner. Ray Serve and KServe start and watch the copies. The gateway has [its own lesson](gateway.html).

::flow Which engine for you?
Own computer?:p@0,0 | llama.cpp, Ollama, MLX:ok@1,0
Fewer than 100 million tokens a day?:p@0,1 | Buy an API, no server:x@1,1
Start with vLLM:hl@0,2 | Big service: test SGLang and TensorRT-LLM too:s@1,2
Own computer? > llama.cpp, Ollama, MLX: yes
Own computer? > Fewer than 100 million tokens a day?: no
Fewer than 100 million tokens a day? > Buy an API, no server: yes
Fewer than 100 million tokens a day? > Start with vLLM: no
Start with vLLM > Big service: test SGLang and TensorRT-LLM too: later
::

> tip: Say it like this in an interview|"I would start with vLLM: broad model support, continuous batching, paged KV cache, prefix caching and an OpenAI-compatible API out of the box. If prefixes are heavily shared or the model is a large MoE I benchmark SGLang; for a fixed model on NVIDIA hardware also TensorRT-LLM. For edge devices llama.cpp. The choice is reversible, because the API is the same."

## The official words
| They say | It means |
| **Inference engine** | The program that runs a model quickly on the cards |
| **Inference server** | The engine together with its address in the network |
| **Production-ready** | Tested, watched and safe enough for real users |

!! An engine = web part, tokenizer, scheduler, KV cache manager, model runner and sampler.
!! vLLM is a good first choice. SGLang and TensorRT-LLM are worth a test for big services, llama.cpp and Ollama for your own computer.
!! All speak the same API, so you can change later. Measure with your own texts.

?? Which part of the engine decides who is in the next step?
The scheduler.
?? The log says "KV cache size: 100,000 tokens". Your texts have 8,000 tokens. How many users fit?
About 12.
?? Why can you change the engine without changing your app?
They all offer the same HTTP API, the one of OpenAI.
?? What do you use on a laptop without a big card?
llama.cpp or Ollama with a small GGUF model, on a Mac also MLX.
?? What does a layer like Dynamo or llm-d add to an engine?
Routing between copies, separate groups for prefill and decode, a shared cache and scaling.
