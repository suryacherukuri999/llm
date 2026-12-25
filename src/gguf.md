title: GGUF and llama.cpp: a model on your own laptop
sum: One file, no Python, any computer. What the names like Q4_K_M mean, how big the files are, how fast they really run, and what happens when the model is too big for the card.
words: gguf llama.cpp ollama lm studio q4_k_m q8_0 q5_k_m k-quants imatrix importance matrix laptop local cpu gpu offload ngl mmap apple silicon quantized file
---
You can run a language model at home, without internet and without paying anybody. Most people do it with **llama.cpp**, a program in C++ that runs on nearly everything, or with tools that are built around it, such as Ollama and LM Studio. Their models come as **one file** with the ending `.gguf`.

> ex: A lunch box|A normal model folder is a kitchen with shelves: weights here, recipe there, spices in another cupboard. GGUF is a lunch box: everything for one meal is in it, closed with one lid. You take it anywhere and eat.

## What is in the file?
::arch One GGUF file from the first byte to the last
Head | c | the letters GGUF, a version, how many entries follow
Facts about the model | s | number of blocks, heads, longest text, name
Tokenizer and chat template | s | the word pieces and how a chat is written
List of tables | p | name, shape, format and place of each table
Weights | db | 99.9% of the file, already in few bits
::

A [normal model folder](inside-a-model-file.html) has these things in five or ten files. Here the program opens one file and knows everything. It does not even copy the weights: the operating system shows the file as if it were memory (this is called **mmap**), so a model of 5 GB starts in a few seconds.

## Reading the name
::note Llama-3.1-8B-Instruct-Q4_K_M.gguf
Llama-3.1-8B-Instruct || which model
Q4 || about 4 bits per weight
K || the "k-quant" family: big blocks with small blocks inside
M || medium: sensitive layers get more bits. S = small, L = large
::

In Q4_K_M most tables have 4 bits, but a few sensitive ones have 6 bits. So the average is 4.9 bits per weight.

::cells One big block of Q4_K: 256 weights in 8 small blocks
row Big block: scale for the scales 16 bits:warm, scale for the minima 16 bits:warm
row Small block 1: scale 6 bits:cool, minimum 6 bits:cool, 32 weights × 4 bits:ok
row Small block 2: scale 6 bits:cool, minimum 6 bits:cool, 32 weights × 4 bits:ok
row ... block 8: scale 6 bits:cool, minimum 6 bits:cool, 32 weights × 4 bits:ok
note: 32 + 8 × (12 + 128) = 1,152 bits for 256 weights: 4.5 bits per weight.
::

The clever part: the scales of the small blocks are themselves stored in few bits. A **minimum** is the lower end of the ruler, so it does not have to be [symmetric](quantization-kinds.html).

## Which one should you take?
::stack Llama 3.1 8B, sizes and speeds measured by the llama.cpp project
cols: Type | Bits per weight | Size | Writes tokens/s
{plain} F16 | 16.0 | 15.0 GiB | 29
{good} Q8_0 | 8.5 | 8.0 GiB | 51
{good} Q6_K | 6.6 | 6.1 GiB | 59
{good} Q5_K_M | 5.7 | 5.3 GiB | 67
{hot} **Q4_K_M** | 4.9 | 4.6 GiB | 72
{warm} Q3_K_M | 4.0 | 3.7 GiB | 72
{warm} Q2_K | 3.2 | 3.0 GiB | 80
::

::curve Smaller files write faster, but below 4.6 GiB you win little
x: size of the file in GiB
y: written tokens per second
xr: 2, 16
yr: 0, 90
xt: 3=3, 4.6=4.6, 8=8, 15=15
yt: 0=0, 30=30, 60=60, 90=90
line measured [hot]: 2.95 79.9, 3.74 71.7, 4.58 71.9, 5.33 67.2, 6.14 58.7, 7.95 50.9, 14.96 29.2
mark 4.58 71.9 ar: Q4_K_M
mark 7.95 50.9 ar: Q8_0
mark 14.96 29.2 a: F16
::

**Q4_K_M** is the usual choice and the standard in Ollama for most models. If you have more memory, take Q5_K_M or Q6_K: hardly any difference to the original. Below 4 bits the quality falls quickly, and you see that the speed does not grow much any more.

> note: imatrix|Some files are made with an **importance matrix**: example texts show which weights matter most, and these are rounded more carefully. It is the same idea as in [AWQ](awq-smoothquant.html). With 4 bits or less it helps a lot.

## From the internet to your screen
::flow Two ways to a running model
Original, 16 GB:c@0,0 | convert and quantize:hl@1,0 | file, 4.9 GB:ok@2,0
Ready file from the net:c@0,1 | llama.cpp or Ollama:s@2,1 | chat in the browser:ok@2,2
Original, 16 GB > convert and quantize
convert and quantize > file, 4.9 GB
Ready file from the net > llama.cpp or Ollama
file, 4.9 GB > llama.cpp or Ollama: start
llama.cpp or Ollama > chat in the browser
::

`llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF` loads a small model and starts a server with the same interface as [the big ones](serving-engines.html). (The older name `llama-server` still works.)

## When the model does not fit into the card
A 70B model in Q4_K_M needs 43 GB. Your gaming card has 24 GB. llama.cpp can put a part of the blocks on the card and leave the rest in the normal memory, where the processor calculates them. The switch is `-ngl` (number of GPU layers).

::mem 80 blocks of a 70B model, cut in two parts
unit: GB
max: 44
bar Graphics card, 24 GB :: 22 blocks 1 to 41:ok
bar Normal memory :: 21 blocks 42 to 80:warm
::

But be careful with your hopes. A token must go through **all** blocks, and the slow part decides:

::bars Highest possible speed (card 1,000 GB/s, normal memory 90 GB/s)
Everything on the processor | 2.1 tokens/s | 2.1 | hot
Half on the card, half not | 3.9 tokens/s | 3.9 | warm
Everything on two cards | 23 tokens/s | 23.3 | good
::

```python
def speed(parts):                         # [(GB of weights, GB per second), ...]
    seconds = sum(gb / fast for gb, fast in parts)
    return round(1 / seconds, 1)

print(speed([(43, 90)]))                  # 2.1   all in normal memory
print(speed([(22, 1000), (21, 90)]))      # 3.9   half and half
print(speed([(43, 1000)]))                # 23.3  all on cards
```

With half of the model on the card you do not get half of the speed, but one sixth. So take a model that fits **completely**, with some room for the [KV cache](kv-cache-size.html). For [mixtures of experts](mixture-of-experts.html) it looks better: the many experts can stay in the normal memory, because only a few of them are needed for each token.

Apple computers are special: processor and graphics unit share one big memory, so nothing has to be cut.

::stack llama.cpp or vLLM?
cols: | llama.cpp, Ollama | [vLLM, SGLang](serving-engines.html)
{plain} Made for | one or a few users | hundreds of users
{plain} Runs on | laptops, Macs, processors, all cards | mainly data centre cards
{plain} Format | GGUF, 2 to 8 bits | FP8, INT4, NVFP4 and others
{plain} Strength | simple, runs everywhere | throughput
::

## The official words
| They say | It means |
| **Partial offload** | Some blocks run on the card, the others on the normal processor |
| **Local inference** | The model runs on your own machine |
| **Unified memory (Apple silicon)** | Processor and graphics unit share one memory |
| **Memory-mapped file** | The system shows the file as if it were memory |
| **Mixed quantization** | Sensitive tables get more bits than the others |

!! GGUF is one file with weights, tokenizer and all facts about the model. llama.cpp and Ollama use it.
!! Q4_K_M: about 4.9 bits per weight, medium mix, the usual choice for home use.
!! If a part of the model lies in slow memory, this part decides the speed. Take a model that fits completely.

?? What do the parts of the name Q5_K_S mean?
About 5 bits, k-quant family, small mix (fewer sensitive layers with more bits).
?? Why does a Q4_K_M file have more than 4 bits per weight?
Scales and minima must be stored, and some tables have 6 bits.
?? Why does the program start so quickly?
The file is mapped into the memory by the operating system and read only when needed.
?? You put half of the blocks on a card that is 11 times faster. Do you get half of the top speed?
No, about one sixth. The slow half takes nearly all of the time.
?? You have 100 users at the same time. llama.cpp or vLLM?
vLLM. It is made for big batches.
