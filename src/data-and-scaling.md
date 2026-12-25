title: Data and scaling laws: how much text, how big a model?
sum: Where trillions of tokens come from, why most of the web is thrown away, and the rule that says how much text a model of a given size should read. Plus a formula for the price of a training run.
words: pretraining data common crawl fineweb deduplication minhash quality filter scaling laws kaplan chinchilla 20 tokens per parameter compute flops training cost synthetic data packing knowledge cutoff contamination
---
Llama 3.1 has read about 15 trillion tokens. A person who reads 8 hours every day would need roughly 250,000 years for that. Where does so much text come from? And who decided that it should be 15 trillion, and not one or a hundred?

> ex: A library for one reader|You may send one very fast reader into a library. First you clear the shelves: advertising out, the same newspaper only once, no pages full of nonsense. Then you decide how long the reader may stay. A small head is full after some time. A big head needs many books, or it stays half empty.

## From the web to the training text
Most text comes from **Common Crawl**, a free copy of a large part of the web. Raw web pages are mostly menus, adverts, copies and rubbish. **FineWeb**, a public data set of 2024, shows how much is left at each step:

::bars FineWeb: 96 copies of the web, English text only
After taking out the text and the first simple filters | 36 trillion tokens | 36 | hot
Without copies of the same page | 20 trillion | 20 | warm
Without lists, menus and chopped lines | 15 trillion | 15 | good
Only very educational pages | 1.3 trillion | 1.3 | good
::

::steps What happens to a web page
Take out the text | leave menus, adverts and code of the page behind | HTML to text
Find the language | a small, quick program decides | keep or sort
Throw out the bad | spam, porn, broken lines, dangerous sites | simple rules
Remove copies | the same page, or nearly the same page | MinHash
Judge the quality | a small model gives points from 0 to 5 | keep the best more often
Remove private data | email addresses and similar things | patterns
Cut and pack | tokens in rows of equal length | ready for training
::

Quality beats quantity. A small model that read 38 billion tokens of the educational part did as well in a knowledge test as one that read 300 billion tokens of another good web collection.

### How do you find copies among billions of pages?
Comparing every page with every other one is impossible. **MinHash** gives each page a short fingerprint. Cut the text into groups of five words, give each group a number with a hash function, and keep only the **smallest** number. Do this with 112 different hash functions. Two pages that share 75% of their groups will agree in about 75% of these numbers.

::cells Two nearly equal pages have nearly equal fingerprints
row Page A: 17:ok, 4:ok, 93, 28:ok, 61:ok, 8:ok, 35:ok, 50
row Page B: 17:ok, 4:ok, 12, 28:ok, 61:ok, 8:ok, 35:ok, 77
row Page C: 40, 71, 22, 9, 83, 30, 66, 19
note: A and B agree in 6 of 8 places: probably copies. C is something else.
::

### Packing
At the end the texts are written one after the other, with an end sign between them, and cut into rows of equal length. No place is wasted with padding:

::cells Three texts in rows of eight tokens
row Row 1: A:cool, A:cool, A:cool, A:cool, A:cool, end:hot, B:warm, B:warm
row Row 2: B:warm, end:hot, C:ok, C:ok, C:ok, C:ok, C:ok, C:ok
::

## The mix
A model becomes what it reads. Pure web text makes it fluent, code makes it precise, mathematics makes it think in steps. GPT-3 (2020) told us its recipe:

::bars What one training batch of GPT-3 was made of
Filtered web pages | 60% | 60
Pages that people had linked and liked | 22% | 22
Books | 16% | 16
Wikipedia | 3% | 3
::

Today there is much more code, mathematics and other languages in the mix, and **synthetic** text: written or rewritten by other models. The day when the collection ended is the **knowledge cutoff**. Later events are unknown to the model, unless you put them into the prompt.

> warn: Test questions in the training text|If the questions of a famous test stand somewhere on the web, the model has already seen the answers. This is **contamination**, and it makes scores look better than they are. More in [evaluation](evaluation.html).

## Scaling laws: bigger is better, in a regular way
In 2020 researchers found something surprising: the [loss](next-token-loss.html) falls in a very regular curve when you add parameters, text and computing. So you can train ten small models, draw the curve, and know in advance how good the large one will be.

::curve Each step to the right is ten times more computing (formula of the Chinchilla paper)
x: computing for the training, in FLOP
y: best possible loss
xlog
xr: 1e21, 1e25
yr: 1.6, 2.4
xt: 1e21=10²¹, 1e22=10²², 1e23=10²³, 1e24=10²⁴, 1e25=10²⁵
yt: 1.69=1.69, 1.8=1.8, 2=2.0, 2.2=2.2, 2.4=2.4
line loss [hot]: 1e21 2.329, 3e21 2.231, 1e22 2.139, 3e22 2.068, 1e23 2.005, 3e23 1.955, 1e24 1.911, 3e24 1.876, 1e25 1.845
line cannot be guessed [dim]: 1e21 1.69, 1e25 1.69
::

Ten times more computing always helps, but each time a little less. And below 1.69 it never goes, because nobody can guess every word.

## The Chinchilla rule: 20 tokens per parameter
You have a fixed amount of computing. Should you train a giant that reads little, or a smaller model that reads much? In 2022 DeepMind trained over 400 models to find out. The answer: **grow both equally**, with about 20 tokens for each parameter. The proof was a model named Chinchilla:

::stack The same amount of computing, spent in two ways
cols: Model | Parameters | Tokens read | Result
{hot} Gopher | 280 billion | 300 billion | worse
{good} Chinchilla | 70 billion | 1,400 billion | better in nearly every test, and 4 times cheaper to run
::

Look at real models, though, and you find very different numbers:

::bars Tokens read per parameter
GPT-3, 2020 | 1.7 | 1.7 | hot
Chinchilla, 2022 | 20 | 20 | warm
Llama 3.1 405B, 2024 | 38 | 38 | warm
Llama 3.1 70B, 2024 | 213 | 213 | good
Llama 3.1 8B, 2024 | 1,868 | 1868 | good
scale: log
::

Why does the 8B model read 90 times more than the rule says? Because the rule only asks for the cheapest **training**. A small model that reads far too much costs more to train than a bigger one of the same quality, but it is cheaper for **every answer** afterwards. Training is paid once, [inference every day](training-or-inference.html).

## What does a training run cost?
One formula gives the size of the bill: **computing = 6 × parameters × tokens**. The 6 comes from the [backward pass](gradient-descent.html): 2 for the way there, 4 for the way back.

```python
def training(params, tokens, cards, tflops=989, used=0.40, dollars=3.0):
    flop = 6 * params * tokens
    seconds = flop / (cards * tflops * 1e12 * used)
    hours = cards * seconds / 3600
    return f"{flop:.1e} FLOP, {seconds / 86400:.1f} days, {hours * dollars / 1e6:.1f} million $"

print(training(8.03e9, 15e12, cards=1024))        # 7.2e+23 FLOP, 20.6 days, 1.5 million $
print(training(70.55e9, 15e12, cards=8192))       # 6.3e+24 FLOP, 22.7 days, 13.4 million $
print(training(405.85e9, 15.6e12, cards=16384))   # 3.8e+25 FLOP, 67.8 days, 80.0 million $
```

`used=0.40` means: the cards reach 40% of their top speed. That is a good value; Meta reported 38 to 43%. The last line gives exactly the 3.8 × 10²⁵ FLOP that Meta published for its largest model. The real bill is higher: failed runs, tests, salaries, and the long [work after the pretraining](fine-tuning.html).

For a model with [experts](mixture-of-experts.html) only the **active** parameters count: DeepSeek-V3 has 671 billion parameters, but trains like one with 37 billion.

> tip: Say it like this in an interview|"Training compute is about 6 times parameters times tokens. Chinchilla says that for a fixed compute budget parameters and tokens should grow together, roughly 20 tokens per parameter. In practice small models are trained far beyond that, because extra training is paid once and a smaller model saves money on every request. Data quality matters as much as quantity: extraction, filtering, deduplication."

## The official words
| They say | It means |
| **Kaplan scaling laws** | The first version, from OpenAI in 2020 |
| **Quality filter** | A program that throws away bad pages |
| **Data contamination** | A test question was already in the training texts |
| **Emergent abilities** | Skills that seem to appear only above a certain size |

!! Computing for training = 6 × parameters × tokens. An 8B model with 15 trillion tokens needs about 7 × 10²³ FLOP.
!! Chinchilla: for a fixed amount of computing, take about 20 tokens per parameter.
!! Small models read much more than that, because a smaller model is cheaper for every answer later.

?? Why is most of the web thrown away?
It is full of copies, menus, spam and broken text. A model learns more from less, but better text.
?? What does MinHash do?
It gives every page a short fingerprint. Pages with similar text have similar fingerprints, so copies are found without comparing all pages.
?? What did Chinchilla show?
With the same computing, a 70B model with 1.4 trillion tokens beat a 280B model with 300 billion tokens.
?? Why does the loss never reach 0?
Nobody can guess every next word. Many continuations are possible, and names or numbers are often free.
?? What is a knowledge cutoff?
The date when the training text was collected. The model knows nothing about later events.
