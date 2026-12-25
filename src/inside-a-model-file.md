title: What is inside a model file?
sum: A model that you download is a small folder. Most of it is one huge list of numbers. Here is what each file does, and why the size is so easy to calculate.
words: model file weights parameters safetensors config.json tokenizer.json checkpoint shards download hugging face size on disk gigabytes bytes per parameter loading pickle tensor names
---
"Download the model" sounds mysterious. But an open model is only a folder with a few files. One part is **enormous and boring**: billions of numbers. The other part is small and tells the computer what to do with them.

> ex: A piano and its tuning|All pianos of one type are built the same way: 88 keys, the same strings. What makes one sound good is how tight each string is. The building plan is the small file (`config.json`). The tension of every string is the huge file (the weights). Without the plan the list of tensions is worthless, and the other way round.

## The folder
::tables Llama 3.1 8B Instruct as it lies on Hugging Face, a public store for models
[the folder] file, size, what it is
config.json, 1 KB, the building plan
tokenizer.json, 17 MB, the list of all tokens
generation_config.json, 0.2 KB, habits for writing
model-00001-of-00004.safetensors, 4.98 GB, numbers !hot
model-00002-of-00004.safetensors, 5.00 GB, numbers !hot
model-00003-of-00004.safetensors, 4.92 GB, numbers !hot
model-00004-of-00004.safetensors, 1.17 GB, numbers !hot
::

The numbers are cut into four files only because smaller files are easier to download. Together they are 16.06 GB. Each such piece is called a **shard**. (What "3.1", "8B" and "Instruct" tell you is explained in [names and sizes](model-names.html).)

::flow What each part is used for
Your text:c@0,0 | Tokenizer file:cache@1,0 | Token numbers:s@2,0
Building plan (config):cache@0,1 | The model in memory:hl@1,1 | Weights:db@2,1
Next token:ok@1,2
Your text > Tokenizer file
Tokenizer file > Token numbers
Token numbers > The model in memory
Building plan (config) > The model in memory
Weights > The model in memory
The model in memory > Next token
::

## The building plan: config.json
The words will be explained in the lessons to come. For now look how short it is:

::note The important lines of config.json (Llama 3.1 8B)
"vocab_size": 128256 || It knows 128,256 different [tokens](tokens.html)
"hidden_size": 4096 || Each token becomes a list of 4,096 numbers
"num_hidden_layers": 32 || The text goes through 32 [blocks](residuals-and-norms.html), one after the other
"num_attention_heads": 32 || In each block 32 "readers" look at the text at the same time
"num_key_value_heads": 8 || ... and share 8 sets of notes, which [saves memory](mqa-gqa-mla.html)
"intermediate_size": 14336 || The width of the [thinking part](feed-forward.html) in each block
"max_position_embeddings": 131072 || The longest text it can handle, in tokens
"torch_dtype": "bfloat16" || Each number takes [16 bits](number-formats.html), that is 2 bytes
::

With these lines a program knows exactly which tables of numbers it must expect. It can even calculate the size of the whole model. We will do that [by hand](count-parameters.html).

## The weights: named tables of numbers
The big files hold **tensors**. A tensor is just a table of numbers with a name and a shape.

::tables A few of the 291 tensors in the files
[weights] name, shape, numbers in it, size
embed_tokens, 128256 × 4096, 525 million, 1.05 GB
layers.0 q_proj, 4096 × 4096, 16.8 million, 33.6 MB
layers.0 k_proj, 1024 × 4096, 4.2 million, 8.4 MB
layers.0 gate_proj, 14336 × 4096, 58.7 million, 117 MB
layers.0 input_layernorm, 4096, 4096, 8 KB
the same again for layers 1 to 31, ..., ..., ...
lm_head, 128256 × 4096, 525 million, 1.05 GB
::

### How one file looks inside
The format is called **safetensors**. First comes a small table of contents, then only raw numbers.

::wrap A .safetensors file from the first to the last byte
First 8 bytes | Length of the table of contents:hot
Next 9.5 KB | Name and type and shape and place of every tensor (as JSON):tcp
The rest, 4.98 GB | numbers:bits, numbers:bits, numbers:bits, numbers:bits, numbers:bits
::

- A program can read the table first and then jump straight to one tensor.
- The file can be laid into memory as it is, without unpacking. So loading is fast.
- There is no program code in it. The older format (Python's pickle) could run hidden code while loading. That is where the "safe" in the name comes from.

## Size = numbers × bytes per number
This is the most useful formula of the whole course, and it is only one multiplication:

::steps How large is Llama 3.1 8B?
Count the numbers | 8,030,261,248 parameters | 8.03 billion
Bytes per number | bfloat16 has 16 bits | 2 bytes
Multiply | 8.03 billion × 2 | 16.06 GB
::

If you store each number with fewer bits, the file shrinks. That is called [quantization](quantization.html).

::bars The same 8 billion numbers, stored in different ways
FP32, 4 bytes each | 32.1 GB | 32.1 | hot
BF16, 2 bytes each | 16.1 GB | 16.1
INT8, 1 byte each | 8.0 GB | 8 | good
INT4, half a byte each | 4.0 GB | 4 | good
::

> tip: In your head|One billion parameters are 2 GB in 16 bit, 1 GB in 8 bit, half a GB in 4 bit. So a 70B model needs about 140, 70 or 35 GB.

## From the disk to the graphics card
The numbers must lie in the memory of the graphics card before the first token can be written.

::flow Loading 16 GB (example speeds)
Model store on the internet:x@0,0 | Local disk (SSD):st@1,0
GPU memory:hl@0,1 | Main memory:s@1,1
Model store on the internet > Local disk (SSD): 1 GB/s, 16 s
Local disk (SSD) > Main memory: 5 GB/s, 3 s
Main memory > GPU memory: 50 GB/s, 0.3 s
::

For a 140 GB model the same way takes minutes. That is why starting a new server is slow, and why [autoscaling](autoscaling-routing.html) for LLMs is hard.

## Who makes the file and who uses it?
::stack Two different worlds
cols: | Training makes the file | Inference uses the file
{plain} What happens to the numbers | They change all the time | They never change
{plain} Who does it | A few companies, for months | Everybody, every second
{plain} Copies saved | A **checkpoint** every few hours | One file, read by many servers
::

So when you ask a question, not one number in the model changes. It does not learn from your chat. More about this split: [training or inference](training-or-inference.html).

> note: Open weights are not open source|You may download the numbers and often use them freely. But usually you do not get the training text or the training program. So you can run and change the model, but you cannot build it again from zero. And closed models give you no file at all, only an address to send questions to.

## The official words
| They say | It means |
| **Model card** | The page that describes a model: training, tests, what it is meant for |
| **Architecture** | The plan of the model: which parts, how many, how large |
| **State dict** | PyTorch's list of all tables, each one with its name |

!! A model is a config, a tokenizer and a set of named tensors. The weights are nearly all of the size.
!! Size in memory is parameters times bytes per parameter: 8B in BF16 is 16 GB, 70B is 140 GB.
!! Safetensors is a header plus raw bytes. It loads fast by memory mapping and cannot run code.

?? How large is a model with 32 billion parameters in 16 bit, and in 4 bit?
32 × 2 = 64 GB in 16 bit. In 4 bit each number takes half a byte, so about 16 GB.
?? What stands in config.json?
The building plan: how many blocks, how wide, how many attention heads, how many tokens, and the number format.
?? Does the model file change when you chat with it?
No. Inference only reads the weights. They change only in training or fine-tuning.
?? Why is a model cut into several files?
Only for easier handling: smaller pieces can be loaded side by side, and one broken download does not cost everything.
?? Why do people prefer safetensors to pickle files?
Pickle files can run code when they are opened. Safetensors holds only a table of contents and raw numbers, and it loads faster.
