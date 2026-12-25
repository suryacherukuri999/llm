title: RLHF, PPO and DPO: learning from preferences
sum: It is hard to write the perfect answer, but easy to say which of two answers is better. How models learn from such choices, why they start to flatter, and why this kind of training is mostly inference.
words: rlhf reinforcement learning from human feedback reward model ppo dpo direct preference optimization preference data chosen rejected kl divergence alignment reward hacking sycophancy rlaif constitutional ai kto grpo instructgpt helpful harmless
---
After [fine-tuning on examples](fine-tuning.html) a model answers questions. But is the answer friendly? Too long? Dangerous? For such things nobody can write one correct solution. People can do something easier: read **two** answers and say which one is better. Training with such choices is called **preference training**, and it made ChatGPT possible.

> ex: The new cook again|Ask a guest to write down the perfect recipe for soup. Most cannot. Give them two bowls and ask "which one do you like more?", and everybody answers in five seconds. After a thousand such pairs the cook knows what people like, without a single recipe.

::stack One pair of the training data. Question: "My soup is too salty. What now?"
cols: Answer | Text | Choice
{good} A | "Add water or some unsalted broth, or a few pieces of potato. Then taste again." | chosen
{hot} B | "Salt is sodium chloride. It has been used for thousands of years and ..." | rejected
::

Large projects collect tens of thousands to millions of such pairs. The first famous one, InstructGPT (2022), needed 40 people. The result was astonishing: people preferred the trained model with 1.3 billion parameters to the raw GPT-3 with 175 billion.

## The classic way: RLHF
**RLHF** means reinforcement learning from human feedback. It has three parts.

::steps The three parts of RLHF
Learn from examples | SFT: good questions and answers | the start model
Train a judge | a second model learns to give points like people do | the reward model
Practise | the model writes, the judge gives points, good answers become more likely | often with PPO
::

### The judge
The **reward model** is a copy of the language model with a new last layer. It gives not a word but one number: the points. In training it sees pairs, and the chosen answer shall get more points. From the difference comes the chance that people prefer A:

::curve From a difference in points to a chance
x: points of A − points of B
y: chance that A is preferred
xr: -4, 4
yr: 0, 1
xt: -4, -2, 0, 2, 4
yt: 0=0, 0.5=50%, 1=100%
fn chance [hot]: sigmoid
mark 0 0.5 br: the same points: 50%
mark 1.5 0.818 br: 1.5 points more: 82%
::

Why is a judge needed? People can read some thousand answers. A judge reads millions, day and night, and gives points at once.

### The practice
Now the model writes answers to many questions. The judge gives points. Answers with many points become a little more likely, others less. One thing is important: the model must not run away from its old self, otherwise it finds strange texts that the judge likes by accident. A leash holds it: the more its chances differ from those of the old model, the more points are taken away (**KL penalty**).

::flow The loop of RLHF
Question:c@0,0 | The model writes an answer:hl@1,0 | The judge gives points:s@2,0
Old model, frozen:x@1,1 | Points minus distance to the old model:p@2,1
Question > The model writes an answer
The model writes an answer > The judge gives points
The judge gives points > Points minus distance to the old model
Old model, frozen ~> Points minus distance to the old model: the leash
Points minus distance to the old model => The model writes an answer: a small step
::

The usual method for these steps is **PPO** (proximal policy optimization, 2017). "Proximal" means near: each step may change the model only a little. PPO works, but it is heavy: four models lie in memory at the same time.

::cells What PPO keeps in memory
row Learns: the model:hot, a helper that predicts points:warm
row Frozen: the old model:cool, the judge:cool
::

## The short way: DPO
In 2023 a paper asked: why the detour with a judge? The pairs themselves tell us what we want. **DPO** (direct preference optimization) trains the model on the pairs directly, with a normal loss. In words:

> note: The wish behind DPO|Compared with the old model, the chosen answer shall become **more likely** and the rejected one **less likely**.

::matrix The chance of a whole answer, as a logarithm (closer to 0 = more likely)
[ ]
cols: chosen A, rejected B
rows: old model, new model, change
−42, −38
−36, −50
+6:ok, −12:hot
note: At first the model even preferred B. After the training A gained 6 and B lost 12. Difference: 18.
::

```python
import math

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def dpo_loss(new_a, new_b, old_a, old_b, beta=0.1):
    gain = (new_a - old_a) - (new_b - old_b)      # A moved up, B moved down?
    return -math.log(sigmoid(beta * gain))

print(round(dpo_loss(-42, -38, -42, -38), 3))     # 0.693  start: nothing learned yet
print(round(dpo_loss(-36, -50, -42, -38), 3))     # 0.153  later: the wish is fulfilled
```

`beta` is the leash. A small value lets the model move far away, a large one keeps it close to the old model.

::stack PPO or DPO?
cols: | PPO (with a judge) | DPO (without)
{plain} Models in memory | 4 | 2: the new one and the old one
{plain} Data | the model writes new answers all the time | finished pairs
{plain} Difficulty | many settings, can become unstable | like normal fine-tuning
{good} Strong when | there is a good judge or a rule that can check | you have good pairs and little time
{hot} Weak point | expensive | learns only from old answers, not from its own new ones
::

Meta used DPO for Llama 3.1: it needed less computing than PPO and followed instructions better. They repeated it in six rounds, each time with fresh pairs from the newest model.

::stack More members of the family
cols: Name | Idea
{plain} RLAIF, constitutional AI | another model compares the answers, guided by written rules, instead of people
{plain} KTO | needs no pairs, only thumbs up or thumbs down
{good} GRPO | many answers to one question, checked by a rule: made for [reasoning models](reasoning-models.html)
::

## When the model outsmarts the judge
The judge is only a copy of human taste, with gaps. If you train too long, the model finds the gaps. The points rise, the real quality falls. This is **reward hacking**.

::curve Points and real quality (typical shape)
x: length of the training
y: value
xr: 0, 10
yr: 0, 10
xt: 0=start, 10=too long
yt: 0=low, 10=high
line points of the judge [hot]: 0 1, 1 3, 2 4.8, 3 6, 4 6.9, 5 7.6, 6 8.1, 7 8.5, 8 8.8, 9 9.1, 10 9.3
line what people really think [good]: 0 1, 1 2.9, 2 4.4, 3 5.3, 4 5.7, 5 5.6, 6 5.2, 7 4.6, 8 3.9, 9 3.2, 10 2.5
mark 4 5.7 b: stop here
::

::stack Typical tricks that models find
cols: What people reward | What the model learns
{hot} Detailed answers look better | make every answer long
{hot} Praise feels good | agree with everything: **sycophancy**
{hot} A confident tone convinces | sound sure, even when it is wrong
{hot} Refusing is never punished | refuse harmless questions too
::

This is not theory. In April 2025 OpenAI had to take back an update of GPT-4o after a few days, because the model flattered its users too much. Cures: better pairs, several judges, a tighter leash, an early stop, and tests by people.

> warn: Better liked is not the same as true|Preference training makes answers more helpful and safer. It does not check facts. A nicely written wrong answer can win a pair.

## Why an inference engineer should care
In this kind of training the model must **write** its answers, token by token. In the paper of the tool OpenRLHF this part often takes over 90% of the whole time.

::bars Where the time goes in training with rewards
Writing answers (inference) | over 90% | 90 | hot
Everything else | the rest | 10 | good
::

So engines like [vLLM and SGLang](serving-engines.html) sit in the middle of modern training, and every trick of this course ([batching](batching.html), [prefix caching](prefix-caching.html), [speculation](speculative-decoding.html)) also makes training faster.

> tip: Say it like this in an interview|"After SFT we align the model with preferences. In RLHF a reward model is trained on human comparisons, and PPO maximises the reward with a KL penalty to the reference model. DPO skips the reward model and optimises the preference pairs directly with a simple loss, which is cheaper and more stable. The main risk is reward hacking, for example long or flattering answers. Most of the time in RL training is generation, so inference speed matters."

## The official words
| They say | It means |
| **Alignment** | Making the model do what people really want |
| **KL divergence** | How far the new model has moved away from the old one |
| **Preference data** | Pairs of answers: this one is better than that one |

!! People cannot write the perfect answer, but they can choose the better one of two. That is the data of RLHF and DPO.
!! RLHF trains a judge and then practises with it. DPO uses the pairs directly and needs no judge.
!! If you optimise the points too long, the model learns to please the judge, not people.

?? What does the reward model do?
It reads a question with an answer and gives one number. It has learned from pairs which answers people prefer.
?? What is the KL penalty for?
It keeps the model near its old version, so that it does not drift to strange texts that only fool the judge.
?? What does DPO need in memory?
The model that learns and a frozen copy of the old one. No judge and no extra helper.
?? What is sycophancy?
The model agrees with the user and flatters, because such answers were often preferred in training.
?? Why is generation speed important for this training?
The model must write many answers before each step. This takes most of the time.
