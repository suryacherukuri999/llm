title: Distillation: a big model teaches a small one
sum: The small model does not learn from bare answers, but from the opinion of the big one. Soft labels, temperature, three kinds of teaching, and famous examples such as the small R1 models.
words: knowledge distillation teacher student soft labels dark knowledge temperature kl divergence logits hinton distilbert deepseek r1 distill on-policy distillation synthetic data self-distillation ensemble small model
---
[Quantization](quantization.html) keeps the model and stores it in fewer bits. **Distillation** goes another way: you train a **new, smaller** model, and a big one is its teacher. The big model is the **teacher**, the small one is the **student**. Most good small models of today were made with it.

> ex: The master and the apprentice|You can learn cooking from a book that says "right" or "wrong". Or a master stands next to you: "Good. A little thyme would work too. Never cinnamon!" The second way tells you much more with each dish: not only the best choice, but how good all the others are.

## Why the opinion of the teacher is worth more
The training text says: after "The soup is" comes "hot". In [normal training](next-token-loss.html) this is all the student learns from this place: "hot" 100%, everything else 0%. The teacher says much more:

::matrix What the student hears about the next word (percent)
[from the text] heat max=100
rows: hot, cold, good, ready, purple
100
0
0
0
0
op or
[from the teacher] heat max=100
rows: hot, cold, good, ready, purple
45
20
18
16
1
note: "Cold" and "good" are possible too, "purple" is nonsense. The bare text never says that.
::

These chances are called **soft labels**. The bare truth is a **hard label**. Each place in the text now teaches something about **all** words of the dictionary. So the student learns faster and gets better than with the same text alone.

::flow One training step
Text, The soup is:c@0,1 | Teacher, frozen:s@1,0 | Student, learns:hl@1,2
its chances:p@2,0 | loss = difference:w@2,1 | its own chances:p@2,2
Text, The soup is > Teacher, frozen
Text, The soup is > Student, learns
Teacher, frozen > its chances
Student, learns > its own chances
its chances > loss = difference
its own chances > loss = difference
loss = difference > Student, learns: correct
::

## Temperature makes the hints louder
A strong teacher is often very sure: 82% for one word and nearly nothing for the others. Then the soft labels look almost like hard ones. So both models divide their scores by a [temperature](temperature.html) before softmax. The order stays, but the small chances become visible:

::matrix The same scores of the teacher at three temperatures (percent)
[chances] heat max=100
cols: T = 1, T = 2, T = 4
rows: hot, cold, good, ready, purple
81.8, 57.6, 39.5
11.1, 21.2, 24.0
6.7, 16.5, 21.2
0.3, 3.7, 10.0
0.0, 1.1, 5.3
note: Scores: 6, 4, 3.5, 0.5 and −2. With T = 2 to 4 the student sees which wrong words are "less wrong".
::

::note The loss of the student
loss = a × soft part + (1 − a) × hard part || a is often 0.5 to 0.9
soft part || how far are the chances of the student from those of the teacher (KL divergence, with T)
hard part || the normal next-token loss with the real text
soft part × T² || a correction, because a high temperature makes the signals weaker
::

```python
import numpy as np

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

teacher = np.array([6.0, 4.0, 3.5, 0.5, -2.0])        # scores for five words
student = np.array([3.0, 1.0, 3.2, 1.5, 0.0])
T, a, truth = 2.0, 0.7, 0                             # the real next word is number 0

p, q = softmax(teacher / T), softmax(student / T)
soft = (p * np.log(p / q)).sum() * T ** 2             # KL divergence
hard = -np.log(softmax(student)[truth])
print(round(soft, 2), round(hard, 2), round(a * soft + (1 - a) * hard, 2))   # 1.11 0.97 1.07
```

## Three ways to teach
::stack From simple to clever
cols: Way | What happens | Good and bad
{tcp} **Texts of the teacher** | the teacher writes many answers, the student learns them like normal texts | simple, works with any teacher, but only the chosen words are seen
{good} **Soft labels** | the student learns all chances of the teacher | much information, but both need the same dictionary
{hot} **On-policy** | the student writes, the teacher corrects every word | best quality, most work
::

Why on-policy? A student that only reads perfect texts never learns to get out of its **own** mistakes. In real use it makes a small mistake, comes into a situation that it has never seen, and gets worse and worse. If the student writes itself and the teacher marks each word, it practises exactly these situations. DeepSeek-V4 (2026) was finished in this way, with several specialist teachers for one student.

::seq On-policy: the student writes, the teacher gives marks
Student | Teacher
0>1: my answer: The soup is cold because ...
1!: how likely was each word for me?
1>0: marks for every word
0+: learn from my own mistakes
0>1: next try
::

## Famous examples
::bars DistilBERT, 2019: compared with BERT
Size | 60% | 60
Speed | 160% | 160 | good
Quality in language tests | 97% | 97 | good
::

::bars Small DeepSeek-R1 models: solved tasks of a hard school contest (AIME 2024, percent)
Student 1.5B | 28.9 | 28.9
Student 7B | 55.5 | 55.5
Student 14B | 69.7 | 69.7
Student 32B | 72.6 | 72.6 | good
For comparison: o1-mini, a big thinking model | 63.6 | 63.6 | dim
::

DeepSeek let its big model R1 write solutions with all [thinking steps](reasoning-models.html), and existing open models learned from these texts. Learning to think by themselves, with rewards, worked much worse for the small models.

Other examples: the Llama 3.2 models with 1B and 3B learned from the chances of the 8B and 70B models. And every company that uses a cheap model for one narrow task often trains it with answers of an expensive one: 10,000 good examples are written in an afternoon.

## When is it worth it?
::flow Do you need distillation?
Model too slow or too expensive:c@0,0 | Is it enough in 4 or 8 bits?:p@1,0 | finished, very cheap:ok@2,0
Is the task narrow?:p@1,1 | train a small student:hl@2,1
use a ready small model:s@1,2
Model too slow or too expensive > Is it enough in 4 or 8 bits?
Is it enough in 4 or 8 bits? > finished, very cheap: yes
Is it enough in 4 or 8 bits? > Is the task narrow?: no
Is the task narrow? > train a small student: yes
Is the task narrow? > use a ready small model: no
::

- **Good**: a narrow task with many requests: sorting mails, extracting data, search. A factor of 10 to 50 in cost is possible.
- **Bad**: the student must know everything. Knowledge needs weights. A small model learns the **style and the thinking** of the big one, but not all its facts.

> warn: Ask before you copy|Many providers forbid to use the answers of their models for training competitors. Read the terms. Open models often allow it (DeepSeek-R1 does, in its licence).

## The official words
| They say | It means |
| **Soft labels (soft targets)** | The teacher's chances for all words, not only the right one |
| **Dark knowledge** | What the small chances tell about similar things |
| **Synthetic data** | Texts that the teacher has written for the student |
| **Self-distillation** | The teacher has the same size, or is an older version of the student |

!! The teacher gives chances for all words (soft labels), and that teaches more than the one right word.
!! A temperature above 1 makes the small chances visible.
!! Three ways: learn the texts of the teacher, learn its chances, or write yourself and be corrected (on-policy).

?? What is a soft label?
The chances that the teacher gives to all possible next words.
?? Why do you raise the temperature?
A sure teacher gives nearly 100% to one word. With T = 2 to 4 the opinion about the others becomes visible.
?? What is the advantage of on-policy distillation?
The student practises situations that come from its own mistakes.
?? Is distillation a kind of quantization?
No. Quantization stores the same weights in fewer bits. Distillation trains a new, smaller model.
?? What can a small student not learn from the teacher?
All its facts. For that it has too few weights.
