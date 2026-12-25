title: Pretraining and loss: learn by guessing the next word
sum: Cover the next word, let the model guess, show it the answer, and measure how surprised it was. That number is the loss. Do this trillions of times, and a language model comes out.
words: loss function cross-entropy next token prediction pretraining self-supervised learning teacher forcing perplexity negative log likelihood training objective mse mae contrastive loss labels base model
---
A new model is full of random numbers. It knows nothing. How does it become something that speaks? Nobody writes rules for it. It plays one game, again and again: **guess the next word**, then look at the real one. This first and longest part of training is called **pretraining**.

> ex: Reading with a card over the page|Put a card over a page and move it word by word. Before each move, guess the next word. Sometimes that is easy ("once upon a ..."), sometimes impossible (a new name). After some hundred books your guesses are good, because now you know the language, many facts and how people think. Nobody had to write exercises. The book was exercise and answer in one.

::tokens One round of the game
row The text: The| soup| burned| because| Ben| forgot{hot}| it{dim}
note: The model sees the first five tokens and guesses the red one. Then it is shown the answer.
::

This is called **self-supervised** learning: the right answer is already in the text, so no person has to write labels. Only for this reason can a model learn from trillions of tokens.

## One text is many exercises
Seven tokens hold six exercises. Take the text, move it by one place, and you have questions and answers:

::cells The answers are the same text, moved by one place
row Model reads: The, soup, burned, because, Ben, forgot
row Must guess: soup:ok, burned:ok, because:ok, Ben:ok, forgot:ok, it:ok
::

All six are solved in **one pass**. That works because of the [causal mask](causal-mask.html): each place sees only what stands before it, so it cannot cheat.

::flow From a text to one number
Text, 7 tokens:c@0,0 | The model:hl@1,0 | 6 × 128,256 chances:s@2,0
The same text,^moved by one:c@0,1 | Compare:p@2,1
Loss, one number:ok@2,2
Text, 7 tokens > The model: tokens 1 to 6
The model > 6 × 128,256 chances
6 × 128,256 chances > Compare: guesses
Text, 7 tokens ~> The same text,^moved by one
The same text,^moved by one > Compare: answers, tokens 2 to 7
Compare > Loss, one number
::

Even if the model guessed wrong at place 2, place 3 is calculated with the **real** text. This is called **teacher forcing**. So nothing must be written word by word, and training knows no slow [decode](prefill-decode.html):

::lanes Training solves all places at once, writing goes one by one
x: pass 1, pass 2, pass 3, pass 4, pass 5
lane Training :: 0-1 6 guesses:ok
lane Writing :: 0-1 guess 1:warm; 1-2 guess 2:warm; 2-3 guess 3:warm; 3-4 guess 4:warm; 4-5 ...:dim
::

## How surprised was the model?
For each place the model gives every token a chance (with [softmax](softmax.html)). We look at one of them only: the chance it gave to the token that **really** came. From this chance p we make a penalty: `loss = −log(p)`.

::curve Sure and right costs nothing, sure and wrong costs a lot
x: chance given to the real token
y: loss
xr: 0, 1
yr: 0, 5
xt: 0=0, 0.1=10%, 0.3=30%, 0.5=50%, 0.7=70%, 0.9=90%
yt: 0=0, 1=1, 2=2, 3=3, 4=4
line loss [hot]: 0.0082 4.8, 0.01 4.61, 0.015 4.2, 0.02 3.91, 0.03 3.51, 0.05 3, 0.07 2.66, 0.1 2.3, 0.15 1.9, 0.2 1.61, 0.25 1.39, 0.3 1.2, 0.4 0.92, 0.5 0.69, 0.6 0.51, 0.7 0.36, 0.8 0.22, 0.9 0.11, 1 0
mark 0.02 3.91 r: "impossible!", but it came
mark 0.5 0.69 ar: one of two
::

Why the logarithm? The chance of a whole text is the product of all its chances, a tiny number. Logarithms turn this product into a **sum**, and a sum is easy to average. For our sentence:

::matrix The loss of a text is the average over its places (example chances)
[ ]
cols: chance of the real token, loss
rows: The → soup, soup → burned, burned → because, because → Ben, Ben → forgot, forgot → it
2%, 3.91:hot
10%, 2.30
45%, 0.80
5%, 3.00:hot
30%, 1.20
60%, 0.51:ok
note: Average: 1.95. After "The" almost anything can follow, so even a perfect model is surprised here.
::

This average is the **cross-entropy loss**. All of training has one goal: make this number smaller.

```python
import numpy as np

words = ["The", "soup", "burned", "because", "Ben", "forgot", "it"]
V = len(words)
text = np.arange(7)
inputs, targets = text[:-1], text[1:]             # the same text, moved by one

rng = np.random.default_rng(0)
scores = rng.normal(size=(6, V)) * 0.1            # a model that has learned nothing

def loss(scores, targets):
    p = np.exp(scores - scores.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)                 # softmax: scores to chances
    return -np.log(p[np.arange(len(targets)), targets]).mean()

print(round(loss(scores, targets), 2), round(np.log(V), 2))      # 1.94 1.95
scores[np.arange(6), targets] += 5                # now it prefers the right words
print(round(loss(scores, targets), 2))                           # 0.04
```

## What does "loss 2.0" mean?
Turn it back with e^loss and you get the **perplexity**: the model is as unsure as if it had to choose between that many equally likely tokens.

::bars Loss and perplexity
Loss 11.76: random start, all 128,256 tokens equal | 128,256 | 128256 | hot
Loss 4 | 55 | 55 | warm
Loss 3 | 20 | 20 | warm
Loss 2 | 7.4 | 7.4 | good
Loss 1.5 | 4.5 | 4.5 | good
scale: log
::

> tip: A free test for training code|At the very start the loss must be close to log(size of the vocabulary): 11.76 for Llama 3.1, 10.8 for GPT-2. If it starts much higher, something is wrong with the start values. If it falls to nearly 0 at once, the model can see the answer: the mask is missing.

## What grows from this game
To guess well, the model has to pick up everything that helps:

::stack Why guessing is hard enough to learn a lot
cols: Text | What you must know
{tcp} The keys to the old house ... **are** | grammar: "keys", not "house"
{tcp} The capital of France is ... **Paris** | a fact
{tcp} 17 + 25 = ... **42** | to calculate
{tcp} Ben left the door open. Anna closed ... **it** | who and what is meant
{warm} Everybody knows the earth is ... | here the model learns what people **write**, true or not
::

The last line is important. The model learns what is likely in texts, not what is true. And it learns to **continue** texts, not to answer you. Asked a question, a fresh "base model" may simply write three more questions. [Fine-tuning](fine-tuning.html) changes that.

## Other jobs, other losses
A loss is a wish, written as a formula. With another wish you get another model:

::stack What do you want the model to do?
cols: Loss | The wish | Example
{good} Cross-entropy over all tokens | give the real next token a high chance | every language model
{plain} Cross-entropy over a few classes | choose the right box | spam or not spam
{plain} Squared error (MSE) | be close to a number, large errors hurt extra | prices, [quantization](gptq.html)
{plain} Absolute error (MAE) | be close, but one wild value may not rule | delivery times
{plain} Contrastive loss | similar things near, different things far | [search with vectors](vector-search.html)
{plain} Distance to a teacher | give the same chances as the big model | [distillation](distillation.html)
::

> tip: Say it like this in an interview|"Pretraining is next-token prediction. The labels are the inputs shifted by one, so no human labels are needed. With the causal mask one pass gives a prediction at every position, and we minimise the average cross-entropy, the negative log of the probability of the true token. A random model starts at log of the vocabulary size, about 11.8 for 128,000 tokens. e to the loss is the perplexity."

## The official words
| They say | It means |
| **Negative log-likelihood (NLL)** | Another name: minus the logarithm of the chance of the right token |
| **Objective function** | What the training tries to make as small as possible |
| **Ground truth** | The token that really comes next |
| **Self-supervised learning** | The text itself holds the right answers. Nobody must write labels |
| **Maximum likelihood** | Make the chance of the real texts as large as possible |

!! The training goal is one number: the average of −log(chance of the real next token).
!! The labels are the text itself, moved by one place. That is why a model can learn from trillions of tokens.
!! With the causal mask one pass solves all places at once, so training never has to write word by word.

?? Why does pretraining need no human labels?
The next word of the text is the right answer. Every text brings its own solutions.
?? What is the loss if the model gave the real token a chance of 50%?
−log(0.5) = 0.69. With 100% it would be 0.
?? What should the loss be at the very start with a vocabulary of 128,256 tokens?
About log(128,256) = 11.76, because all tokens are equally likely.
?? What is teacher forcing?
During training each place is calculated with the real text before it, not with the model's own guesses.
?? Why can a model with a low loss still say false things?
It learns what people are likely to write. A common mistake is also likely text.
