title: Fine-tuning: from a text writer to an assistant
sum: A fresh model only continues texts. A few thousand good examples turn it into an assistant, or into a specialist for your company. When this is the right tool, how it is done, and what usually goes wrong.
words: supervised fine-tuning sft instruction tuning transfer learning base model instruct model loss mask catastrophic forgetting overfitting data leakage validation set epochs continued pretraining fine-tuning vs rag vs prompting synthetic data feature extraction
---
After [pretraining](next-token-loss.html) a model knows a lot, but it has only one skill: it continues texts. Ask it a question and it may answer with more questions, because on the web questions often stand in lists. **Fine-tuning** means: train the finished model a little more, on examples that show exactly what you want.

> ex: The new cook|A cook has learned for years: knives, heat, spices. When they start in your restaurant, you do not teach them cooking again. You show them twenty of your dishes, and after a week they cook in your style. The long school is pretraining, the week is fine-tuning.

::stack The same question to the same model, before and after
cols: | "How long do I boil an egg?"
{hot} Base model | "How long do I boil a potato? How long do I boil rice? 10 kitchen questions ..."
{good} After fine-tuning | "About 6 minutes for a soft yolk, 10 minutes for a hard one."
::

Using knowledge from one task for another one is called **transfer learning**. It is the reason why a few thousand examples are enough: grammar, facts and logic are already there.

## What an example looks like
The first fine-tuning of every assistant is called **SFT**, supervised fine-tuning. An example is a question with a good answer, written with the [chat template](chat-templates.html):

::tokens Only the answer counts for the loss
row Question: <user>{dim}| How{dim}| long{dim}| for{dim}| an{dim}| egg{dim}| ?{dim}
row Answer: <assistant>{dim}| About{hot}| 6{hot}| minutes{hot}| .{hot}| <end>{hot}
note: Grey tokens are read but not graded. The model shall learn to answer, not to ask.
::

The [loss](next-token-loss.html) is the same as before: guess the next token. Only the grey places are left out. This is called a **loss mask**. And look at the last red token: the model must also learn to **stop**.

```python
import numpy as np

ids    = np.array([11, 12, 13, 14, 15, 21, 22, 23, 24, 2])   # question, then answer
answer = np.array([ 0,  0,  0,  0,  0,  1,  1,  1,  1, 1])
labels = np.where(answer == 1, ids, -100)        # -100: "do not grade this place"

def loss(logp, labels):
    goal, place = labels[1:], np.arange(len(labels) - 1)      # guess the next one
    keep = goal != -100
    return round(float(-logp[place[keep], goal[keep]].mean()), 2), int(keep.sum())

logp = np.full((10, 32), np.log(1 / 32))         # a model that knows nothing, 32 tokens
print(loss(logp, labels))                        # (3.47, 5): only 5 places count
```

## How many examples?
Much fewer than people think. The examples only show a **way of answering**.

::bars Tokens or examples: two different worlds
Pretraining of Llama 3.1 8B | 15 trillion tokens | 15000000000000 | hot
InstructGPT, 2022 | about 13,000 examples | 13000 | good
LIMA, 2023 | 1,000 examples | 1000 | good
scale: log
::

LIMA was an experiment with a 65B model: 1,000 excellent examples were enough for the style of a good assistant. The authors concluded that nearly all knowledge comes from pretraining. So quality and variety beat quantity.

## Your own fine-tuning: when is it right?
For most companies the model from the internet already is an assistant. The question is whether to train it further. Try the cheap things first:

::flow Three tools, from cheap to expensive
What is missing?:p@0,1 | Clear instructions:t@1,0 | Knowledge:t@1,1 | Style, form, a narrow skill:t@1,2
Better prompt, some examples:ok@2,0 | RAG, look it up:ok@2,1 | Fine-tuning:hl@2,2
What is missing? > Clear instructions
What is missing? > Knowledge
What is missing? > Style, form, a narrow skill
Clear instructions > Better prompt, some examples
Knowledge > RAG, look it up
Style, form, a narrow skill > Fine-tuning
::

::stack Good and bad reasons
cols: Wish | Fine-tune?
{good} Always answer in our tone and our format | yes, that is its strength
{good} A small, cheap model shall do **one** task like a big one | yes: [distillation](distillation.html)
{good} The prompt has become very long because of all the rules | yes, the rules move into the weights
{hot} Know our price list, which changes every week | no: [RAG](rag.html). Facts in weights are hard to update and cannot be checked
{hot} "Make it smarter" with 200 examples | no, take a better model
::

## Step by step
::steps From an idea to a better model
Write a test first | 100 to 200 cases with a clear "good" or "bad" | the scale for everything
Measure the model as it is | with your best prompt | this must be beaten
Collect examples | from real use, from experts, or written by a stronger model | 500 to 5,000
Clean them | remove copies, wrong answers and private data | the most important step
Split them | training, validation, test | no overlap!
Train | 1 to 3 rounds with a small learning rate, often as LoRA | minutes to hours
Compare | your test **and** a general test | better? worse elsewhere?
::

The computing is cheap. 5,000 examples with 500 tokens, read three times, are 7.5 million tokens. For an 8B model that is about 20 minutes of work for one H100, roughly **one dollar**. The good examples are what costs you weeks.

### Which weights may change?
::cells From "nearly nothing" to "everything" (a small model with six blocks)
row Only the last layer: fixed, fixed, fixed, fixed, fixed, fixed, last:hot
row Thaw step by step: fixed, fixed, fixed, 3rd:warm, 2nd:warm, 1st:warm, last:hot
row Everything: learns:hot, learns:hot, learns:hot, learns:hot, learns:hot, learns:hot, last:hot
row LoRA: + small:ok, + small:ok, + small:ok, + small:ok, + small:ok, + small:ok, fixed
::

The first two come from smaller networks, for example for pictures: with few examples you train only the last layer, with more you thaw deeper ones. For LLMs people use the last two. Training everything needs [16 bytes per parameter](zero-fsdp.html). [LoRA](lora.html) needs a fraction of that and is the usual start.

## Three typical accidents
**1. Learning by heart.** After too many rounds the model knows your examples word by word and gets worse on new ones. This is **overfitting**. Keep some examples aside, the **validation set**, and stop when it gets worse there:

::curve Stop where the validation line turns up (typical shape)
x: rounds through the examples
y: loss
xr: 0, 8
yr: 0, 2.2
xt: 0=0, 2=2, 4=4, 6=6, 8=8
yt: 0=0, 1=1, 2=2
line validation [hot]: 0 1.9, 1 1.35, 2 1.12, 3 1.05, 4 1.09, 5 1.2, 6 1.36, 7 1.55, 8 1.75
line training [dim]: 0 1.9, 1 1.25, 2 0.9, 3 0.65, 4 0.47, 5 0.34, 6 0.25, 7 0.19, 8 0.15
mark 3 1.05 a: stop here
::

**2. Forgetting.** A model that sees only contracts for days may forget how to write a poem or how to refuse a dangerous request. This is **catastrophic forgetting**. Cure: a small learning rate, few rounds, some general examples in the mix, or LoRA, which changes less.

**3. Cheating without noticing.** If the same customer's mails are in training and test, the test only shows memory:

::matrix Split by customer, not by mail
[ ]
cols: Anna 1, Anna 2, Anna 3, Ben 1, Ben 2
rows: wrong, right
train, train, test:hot, train, test:hot
train, train, train, test:ok, test:ok
note: In the first row the model has already seen Anna and Ben when the test begins.
::

> note: Continued pretraining|For a new language or a very special field (medicine, chip design) people first let the model read billions of tokens of **plain text** from this field, and then fine-tune. That changes knowledge, not only style, and it needs all weights and real computing.

> tip: Say it like this in an interview|"I start with prompting, then RAG for knowledge, and fine-tune only for behaviour: tone, format, or to make a small model do one task well. I need an evaluation set first, a few thousand clean examples, a split without leakage, and I train with LoRA for one to three epochs. I check the target task and general ability, because of overfitting and catastrophic forgetting."

## The official words
| They say | It means |
| **Instruction tuning** | Training with tasks and good answers |
| **Synthetic data** | Examples that another model has written |
| **Feature extraction** | The model stays frozen. You use only its vectors |
| **Domain adaptation** | Go on training with many texts of one field, for example law |

!! Pretraining gives knowledge, fine-tuning gives behaviour.
!! Prompt first, then RAG for facts, then fine-tuning for style, form and narrow skills.
!! The computing of a small fine-tuning costs about a dollar. Good examples and a good test are the real work.

?? Why does a base model not simply answer a question?
It has learned to continue texts. A question on the web is often followed by more questions.
?? What is the loss mask for?
Only the tokens of the answer are graded, so the model learns to answer and not to write questions.
?? Your product data changes every day. Fine-tune?
No. Put the data into the prompt with RAG. Weights are slow to update, and you cannot see where an answer comes from.
?? How do you notice overfitting?
The training loss keeps falling, but the loss on examples kept aside rises again.
?? What is data leakage in a test?
The test holds examples that are the same or nearly the same as in training. The result looks better than it is.
