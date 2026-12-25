title: Multimodal models: a picture is a row of tokens
sum: A transformer reads vectors, and it does not care where they come from. How a photo becomes a thousand "words", how a model learns to match pictures and text, what pictures cost, and how sound works.
words: multimodal vision language model vlm vit vision transformer patches clip llava qwen vl image tokens encoder projector early fusion audio whisper spectrogram video ocr epd encode prefill decode image cache 2d rope multimodal audio speech whisper
---
You send a photo of a bill and ask "what did the soup cost?". The model reads it. But it is a machine for text. How can it see?

The answer is short. Inside the model there are no words at all, only [vectors](embeddings.html). If you can turn a picture into vectors of the same length, the transformer reads them like words.

> ex: Describing a picture by telephone|You want to describe a photo to a friend. You lay a net of squares over it and go row by row: "blue sky, blue sky, a roof, a bit of tree". With enough squares your friend sees the whole picture.

::pixels Step 1: cut the picture into squares
px: 11
img house 0: the photo
op → cut
patches house 4: 9 squares, read row by row
::

::flow From the photo to the answer
Photo:c@0,0 | Squares of 16 × 16 dots:p@1,0 | Vision encoder:hl@2,0
Question as tokens:c@0,1 | One common row:s@1,1 | Bridge:w@2,1
Answer:ok@0,2 | Language model:s@1,2
Photo > Squares of 16 × 16 dots
Squares of 16 × 16 dots > Vision encoder
Vision encoder > Bridge
Bridge > One common row: vectors
Question as tokens > One common row
One common row > Language model
Language model > Answer
::

## Three parts
**The vision encoder** is a transformer of its own (a **ViT**, vision transformer, from a paper of 2020). Its "words" are the squares. Each square is just a list of numbers: 16 × 16 dots with 3 colours are 768 numbers. One multiplication turns them into a vector:

```python
import numpy as np

rng = np.random.default_rng(0)
picture = rng.random((224, 224, 3))                       # height, width, 3 colours
p = 16                                                    # one square: 16 by 16 dots
n = 224 // p                                              # 14 squares in each direction

squares = picture.reshape(n, p, n, p, 3).transpose(0, 2, 1, 3, 4).reshape(n * n, p * p * 3)
print(squares.shape)                                      # (196, 768)

table = rng.normal(size=(768, 1152)) / 768 ** 0.5         # learned in a real model
places = rng.normal(size=(196, 1152))                     # also learned: where was it?
vectors = squares @ table + places
print(vectors.shape)                                      # (196, 1152): like 196 words
```

Then come about 27 blocks with [attention](query-key-value.html), but **without** the [mask](causal-mask.html): each square may look at all others, also at later ones. A picture has no "later".

::stack Two transformers in one model (Qwen3-VL 8B)
cols: | Vision encoder | Language model
{plain} Reads | squares | tokens and the finished picture vectors
{plain} Blocks | 27 | 36
{plain} Vector length | 1,152 | 4,096
{plain} Looks at | everything, in both directions | only at what came before
{plain} Runs | once per picture | once per written token
::

**The bridge** is a tiny network. It joins 2 × 2 neighbours into one and stretches the result from 1,152 to 4,096 numbers, the length that the language model expects.

**The language model** gets one long row:

::tokens What the language model reads
row Picture: <picture>{hot}| 1{cool}| 2{cool}| 3{cool}| ...{cool}| 1024{cool}| </picture>{hot}
row Question: What{warm}| did{warm}| the{warm}| soup{warm}| cost{warm}| ?{warm}
note: The blue ones are no words. They are vectors from the encoder, put in at the right places.
::

And where is up, and where is left? Text needs one number for the [place](rope.html), a picture needs two. So a picture token gets a row **and** a column:

::matrix Place numbers for a small picture
[row and column]
cols: left, , , right
rows: top, , bottom
1 | 1:cool, 1 | 2:cool, 1 | 3:cool, 1 | 4:cool
2 | 1:cool, 2 | 2:cool, 2 | 3:cool, 2 | 4:cool
3 | 1:cool, 3 | 2:cool, 3 | 3:cool, 3 | 4:cool
::

## How does the encoder learn to see?
From 400 million pictures from the internet with their captions (**CLIP**, 2021). One encoder reads the picture, a second one the text. Right pairs are pulled together, wrong ones pushed apart, exactly as in [search with vectors](vector-search.html):

::matrix The goal: high values only on the diagonal
[similarity] heat max=1
cols: "a cat on a sofa", "a ship at sea", "a red car"
rows: photo of a cat, photo of a ship, photo of a car
0.86, 0.10, 0.12
0.08, 0.88, 0.15
0.11, 0.14, 0.84
::

After that a photo of a cat and the word "cat" point in the same direction. Then encoder, bridge and language model are trained together with questions about pictures (the recipe of **LLaVA**, 2023). Some newer models have no separate encoder at all. They learn pictures and text from the first day in one network (**early fusion**).

## What does a picture cost?
In the Qwen3-VL family one token stands for 32 × 32 dots. So the size of the picture decides:

::bars Tokens per picture (32 × 32 dots each, calculated)
512 × 512 | 256 | 256 | good
1,024 × 1,024 | 1,024 | 1024 | good
A page, 1,240 × 1,754 | 2,145 | 2145 | warm
Phone photo, 4,000 × 3,000 | 11,750 | 11750 | hot
::

```python
def tokens(width, height, side=32):                       # Qwen3-VL: 32 by 32 dots per token
    return round(width / side) * round(height / side)

print(tokens(512, 512), tokens(1024, 1024), tokens(4000, 3000))        # 256 1024 11750
```

A phone photo costs as much as 20 pages of text, although "is this a cat?" needs only a stamp. So servers set a limit and make large pictures smaller. But with small print too small is fatal: the model cannot read what is no longer there. Gemma 4 uses 280 tokens per picture if you do not say otherwise.

**Video** is many pictures. Two frames per second with 640 × 352 dots, two frames joined into one step, are 13,200 tokens per minute.

> note: A page as a picture|DeepSeek showed in 2025 that a model can read a page from a picture with ten times fewer tokens than its text would need, and still gets 97% of the letters right. Perhaps long texts will one day be sent as photos.

## And sound?
Speech is cut into slices of 10 milliseconds. For each slice you note how strong the low, middle and high tones are. That gives a picture of the sound, and then everything goes on as before. **Whisper** (2022) makes 1,500 vectors out of 30 seconds:

::flow Sound becomes vectors too
30 seconds of speech:c@0,0 | 3,000 slices of 10 ms:p@1,0 | strength of 80 tones each:p@2,0
Text or answer:ok@0,1 | Language model:s@1,1 | Encoder:hl@2,1
30 seconds of speech > 3,000 slices of 10 ms
3,000 slices of 10 ms > strength of 80 tones each
strength of 80 tones each > Encoder
Encoder > Language model: 1,500 vectors
Language model > Text or answer
::

## What changes on the server?
Before [prefill and decode](prefill-decode.html) there is now a third step, **encode**. It is pure calculation, needs no KV cache, and is over quickly:

::bars One picture with 1,024 × 1,024 dots (H100 at half speed, calculated)
Encode: 4,096 squares, 27 blocks | 11 ms | 11 | cool
Prefill: 1,024 tokens, 8B model | 31 ms | 31 | warm
Decode: 100 tokens at 10 ms | 1,000 ms | 1000 | hot
::

::stack Three things to think about
cols: Topic | What to do
{tcp} Many large pictures block the writing of others | encode on separate cards, like in [separate groups](disaggregation.html)
{good} The same picture again in a chat | keep its vectors. The key is a fingerprint of the file, and it is part of the [prefix cache](prefix-caching.html) key
{warm} A user sends 50 photos | limit the number and the size, and count their tokens
::

Pictures can also carry [hidden orders](guardrails.html), for example grey letters on white. The model reads them, you do not.

> tip: Say it like this in an interview|"The image is cut into patches, a vision transformer without a causal mask encodes them, and a small projector maps them into the embedding space of the LLM. From then on they are ordinary tokens in the context, about one per 32 by 32 pixels in Qwen3-VL. So resolution drives cost. For serving I treat encoding as its own stage: compute-bound, batchable, cacheable by image hash, and separable from prefill and decode."

## The official words
| They say | It means |
| **Vision language model (VLM)** | A language model that can also read pictures |
| **Spectrogram** | The picture of a sound: how strong each tone is over time |
| **Optical character recognition (OCR)** | Reading the letters in a picture |
| **Contrastive learning** | Right pairs come closer together, wrong pairs move apart |

!! A picture is cut into squares, and each square becomes a vector. For the language model these are tokens like all others.
!! The number of tokens grows with the area: double width and height, four times the tokens.
!! Encode is a third step before prefill and decode. It needs calculation, no KV cache.

?? Why has the vision encoder no causal mask?
A picture has no order of time. Each square may look at all others.
?? What does the bridge do?
It joins neighbouring squares and brings the vectors to the length that the language model uses.
?? What did CLIP learn?
Which text belongs to which picture. So pictures and words with the same meaning point in the same direction.
?? A picture is made twice as wide and twice as high. How many tokens more?
Four times as many.
?? The same photo is asked about five times in a chat. What can the server save?
The encoding and the reading of the picture tokens, with a cache that uses the fingerprint of the file.
