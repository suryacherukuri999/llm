title: Diffusion: pictures out of pure noise
sum: Picture and video models do not write from left to right. They start with noise and clean the whole picture a few times. How that is learned, why it is a completely different job for the graphics card, and how 50 steps became 8.
words: stable diffusion flux image generation video generation denoising ddpm latent diffusion vae dit diffusion transformer flow matching classifier-free guidance cfg scheduler steps consistency model lcm dmd distillation teacache deepcache caching vllm-omni
---
You type "a small house with a red roof", and a second later there is a picture that never existed. Behind this is not a language model that writes dot after dot. A **diffusion model** starts with random coloured dots, pure noise, and cleans the **whole** picture several times until it is sharp.

> ex: Shapes in the clouds|Look at a cloud, and somebody says "there is a dog". At once you see an ear, then a tail. A diffusion model does the same: it looks at noise, hears "a house", and moves every dot a little towards a house. Then it looks again.

## Learning: destroy pictures, then repair them
To destroy a picture is easy. You mix in noise, a little or a lot:

::pixels More and more noise
px: 9
img house 0: picture
op →
img house 0.3: 30% noise
op →
img house 0.6: 60% noise
op →
img house 1: only noise
::

And because **we** made the noise, we know what was below it. So we have an unlimited number of exercises with the right answer:

::flow One exercise in the training
Picture:st@0,0 | Mix, for example 60% noise:w@1,0 | Model:hl@2,0
Text "a house":c@1,1 | Compare with the truth:s@2,1
Learn:ok@2,2
Picture > Mix, for example 60% noise
Mix, for example 60% noise > Model: spoiled picture
Text "a house" > Model
Model > Compare with the truth: its guess
Compare with the truth > Learn: gradient
::

The model guesses the noise, or directly the way from the noise to the picture. With millions of pictures and captions it learns what a clean picture for a text looks like.

## Making a picture: small steps
Now we start with noise that hides nothing, and still ask: "what is below it?" The first guess is blurred, because thousands of houses would fit. So we go only a **part** of the way, look again, and correct the direction.

::pixels From noise to a picture
px: 9
img house 1: start
op →
img house 0.7: step 2
op →
img house 0.35: step 5
op →
img house 0: step 8
::

Why not do it in one single step? A tiny world with 8 "pictures" of only two numbers shows it. Here the perfect guess can be calculated:

```python
import numpy as np

rng = np.random.default_rng(0)
angle = np.arange(8) * np.pi / 4
pictures = np.stack([np.cos(angle), np.sin(angle)], 1) * 3      # 8 "pictures" with 2 numbers each

def guess_clean(x, t):
    """What does the clean picture look like? x = (1 - t) * noise + t * picture"""
    far = ((x[:, None] - t * pictures) ** 2).sum(-1)            # which pictures fit to x?
    w = np.exp(-far / (2 * (1 - t) ** 2))
    return (w / w.sum(1, keepdims=True)) @ pictures             # mean of those that fit

for steps in (1, 2, 4, 8):
    x = rng.normal(size=(2000, 2))                              # start: only noise
    for i in range(steps):
        t = i / steps
        x += (guess_clean(x, t) - x) / (1 - t) / steps          # one small step to the guess
    miss = np.sqrt(((x[:, None] - pictures) ** 2).sum(-1)).min(1).mean()
    print(steps, round(miss, 2))      # 1 3.0    2 0.87    4 0.07    8 0.0
```

::bars How far the result is from a real picture (code above)
1 step | 3.0 | 3 | hot
2 steps | 0.87 | 0.87 | warm
4 steps | 0.07 | 0.07 | good
8 steps | 0.00 | 0.02 | good
::

With one step all pictures fit equally well, and the best guess is the **average of all**: grey mud. Each step makes the choice clearer.

## The parts of a modern picture model
::flow From the sentence to the picture (sizes of Z-Image, 2025)
"a small house":c@0,0 | Text encoder:s@1,0 | Vectors of the text:p@2,0
Noise, 128 × 128 × 16:c@0,1 | Transformer, 6B:hl@1,1 | Clean small version:p@2,1
Picture, 1,024 × 1,024:ok@1,2 | Decoder:w@2,2
"a small house" > Text encoder
Text encoder > Vectors of the text
Vectors of the text > Transformer, 6B
Noise, 128 × 128 × 16 > Transformer, 6B
Transformer, 6B > Clean small version: 8 rounds
Clean small version > Decoder
Decoder > Picture, 1,024 × 1,024
::

**The small version (latent).** A picture of 1,024 × 1,024 dots has 3.1 million numbers. A separate network (**VAE**) learned to pack it into 262,000 numbers and to unpack it again. All rounds happen in the small version, only the last step unpacks. This idea of 2021 made Stable Diffusion possible.

**The transformer (DiT).** Its tokens are little squares of the small version: 64 × 64 = 4,096. There is no [mask](causal-mask.html), every token looks at all others. The vectors of the text are joined to the row.

**Guidance.** To follow the text more closely, many models run **twice** per step, once with the text and once without. Then they go further in the direction of the difference:

::matrix Exaggerate what the text changes (strength 4)
[without text]
0.2
0.5
op + 4 ×
[with − without]
0.1:warm
−0.1:warm
op =
[result]
0.6:ok
0.1:ok
::

## A completely different job for the card
This table is a good answer in an interview, because it shows that you understand **why** things are optimised differently:

::stack Writing text or cleaning a picture
cols: | Language model | Diffusion model
{plain} One pass makes | 1 token | a better version of all 4,096 tokens
{plain} Number of passes | as many as tokens | fixed: 8 to 50, often × 2
{plain} [KV cache](kv-cache.html) | yes, the heart of everything | no, every token changes in each step
{plain} The brake | [fetching the weights](memory-bound.html) | calculating
{plain} Length | unknown | known before, so batches are easy
{plain} Speculation | helps | does not fit
::

::bars One pass of the 6B picture model (H100 at half speed, calculated)
Fetch the weights | 4 ms | 4 | good
Calculate | 122 ms | 122 | hot
::

A language model is the other way round. That is why diffusion models want cards with many calculations per second, and language models want fast memory.

## How to make it faster
The time is simply the number of passes × the time of one pass:

::bars One picture, 6B model on one H100 (calculated)
50 steps with guidance = 100 passes | 12.2 s | 12.2 | hot
28 steps without guidance | 3.4 s | 3.4 | warm
8 steps, distilled | 1.0 s | 1 | good
::

**1. Fewer steps by [distillation](distillation.html).** A student learns to jump in one step where the teacher takes many. Known names are progressive distillation, consistency models and DMD. The effect of guidance can be learned too, so the second pass disappears. Today 1 to 8 steps are normal for quick models.

**2. Reuse between steps.** Two neighbouring steps calculate nearly the same. So the results of the middle blocks are kept and used again for one or two steps (**DeepCache**, **TeaCache**). This is about twice as quick, with a small loss.

::lanes Six steps, three of them mostly from the cache (time in full steps)
x: 0, 1, 2, 3, 4, 5, 6
lane Without :: 0-1 full:warm; 1-2 full:warm; 2-3 full:warm; 3-4 full:warm; 4-5 full:warm; 5-6 full:warm
lane With cache :: 0-1 full:warm; 1-1.5 old:ok; 1.5-2.5 full:warm; 2.5-3 old:ok; 3-4 full:warm; 4-4.5 old:ok
::

**3. Everything you know.** [Smaller numbers](quantization.html), [better kernels](flash-attention.html), [compilers](compilers.html). And with several cards: each card takes one part of the picture, or one card calculates "with text" and the other one "without".

**Video** is the same with time as a third direction, and very expensive. A clip of 5 seconds with 832 × 480 dots has 32,760 tokens in the model Wan, and it cleans all of them 50 times.

Engines for this are Diffusers, vLLM-Omni and SGLang. Some apps today have both: a language model that thinks about your wish and writes a good description, and a diffusion model that paints it.

> tip: Say it like this in an interview|"Diffusion inference is a fixed number of full passes over all latent tokens, without a KV cache. So it is compute-bound, while LLM decoding is memory-bound. The levers are fewer steps through distillation, dropping classifier-free guidance, reusing features between steps, quantization and compilation. Batching is simple, because all requests have the same shape and number of steps."

## The official words
| They say | It means |
| **Denoising** | Taking the noise away, step by step |
| **Classifier-free guidance (CFG)** | The official name of guidance: once with the text, once without |
| **Flow matching** | Learning directly the way from the noise to the picture |
| **Noise schedule** | How much noise is left after each step |
| **Latent diffusion** | All steps happen in the small, packed version |
| **DDPM** | The paper of 2020 that made this method known |

!! A diffusion model cleans the whole picture several times. It does not write from left to right.
!! Time = steps × time of one pass. So the most important trick is fewer steps.
!! Diffusion is limited by calculation, LLM decoding by memory.

?? What does the model learn in the training?
To guess what is noise and what is picture, for every strength of noise and with the help of the caption.
?? Why is the first guess always blurred?
At the beginning many different pictures fit the noise. The best guess is their average.
?? What is the VAE good for?
It packs the picture into about 12 times fewer numbers, so that all steps are much cheaper.
?? Why is there no KV cache?
All tokens change in every step, so nothing can be kept exactly. Only approximate reuse between steps is possible.
?? Why does guidance double the work?
The model must run once with the text and once without it in each step.
