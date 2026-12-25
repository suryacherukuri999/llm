title: Vectors: meaning as a list of numbers
sum: A vector is just a list of numbers. With one small calculation, the dot product, you can say how well two lists fit together. Attention is built on exactly that.
words: vector dot product scalar product cosine similarity angle length norm dimension list of numbers arrow addition direction magnitude
---
A computer cannot compare "cocoa" with "tea". It can compare numbers. So you describe each thing with a few numbers, always in the same order. Such a list is called a **vector**. The number of entries is its **dimension**.

> ex: Describe a drink with two numbers|How sweet is it, from 0 to 10? How hot is it, from 0 to 10? Cocoa is (8, 9), tea is (2, 9), lemonade is (8, 1). Now a program can say which two drinks are similar, without knowing what a drink is.

::cells Three drinks as vectors with two numbers each
row Name: sweet:dim, hot:dim
row Cocoa: 8:hot, 9:hot
row Tea: 2, 9:hot
row Lemonade: 8:hot, 1
note: Same order for every drink. Otherwise the comparison makes no sense.
::

## A vector is a point, or an arrow
With two numbers you can draw it on paper: go 8 to the right and 9 up. Most people draw an arrow from zero to that point. Similar things point in similar directions.

::vec The same three drinks as arrows
range: 0,11,0,11
xl: sweet
yl: hot
v 8 9 [hot] r: cocoa
v 2 9 [cool] r: tea
v 8 1 [warm] a: lemonade
::

In a language model every token has such a list. Not with 2 numbers, but with thousands. You cannot draw that any more, but the calculation stays the same.

::bars How many numbers describe one token (model width)
GPT-2 small | 768 | 768
Llama 3.1 8B | 4,096 | 4096
DeepSeek-V3 | 7,168 | 7168
Llama 3.1 70B | 8,192 | 8192 | hot
::

## Adding two vectors
You add place by place. The result is the first arrow with the second one attached to its tip. In a transformer this happens all the time: each part of a block **adds** its result to the vector of the token.

::matrix Cocoa on a cold day: you want it even hotter
[cocoa]
rows: sweet, hot
8
9
op +
[a cold day]
rows: ,
0
1
op =
[result]
rows: ,
8:hot
10:hot
::

## The dot product: one number that says "how well do they fit?"
Multiply place by place, then add everything up. That is the **dot product**. If both lists are large in the same places, the result is large.

Say you want something sweet and hot. Your wish is the vector (7, 8). Which drink fits best?

::steps The dot product of your wish (7, 8) and cocoa (8, 9)
Multiply the first numbers | 7 × 8 = 56 | sweet with sweet
Multiply the second numbers | 8 × 9 = 72 | hot with hot
Add up | 56 + 72 = 128 | the score
::

::bars Your wish (7, 8) compared with each drink
Cocoa | 128 | 128 | good
Tea | 86 | 86
Lemonade | 64 | 64
::

Cocoa wins. This little trick, "make a wish vector and compare it with all the others", is the heart of [attention](attention-idea.html). There the wish is called the **query**, and what it is compared with is called a **key**.

::stack What the sign of a dot product tells you
cols: Result | The arrows | Meaning
{good} Large and positive | point the same way | they fit
{plain} About 0 | stand at a right angle | they have nothing to do with each other
{hot} Negative | point in opposite directions | they contradict each other
::

## Long arrows have an advantage. Cosine takes it away
A long arrow gets a high score only because its numbers are large. If you want to compare **direction only**, you divide by both lengths. The result is the **cosine similarity**. It lies between −1 and 1, and 1 means "exactly the same direction".

The length of an arrow comes from Pythagoras: square all numbers, add up, take the root. For the wish: √(49 + 64) = 10.6.

::vec The smaller the angle, the closer the cosine is to 1
range: 0,11,0,11
v 7 8 [good] l: wish
v 8 9 [hot] r: cocoa 1.00
v 2 9 [cool] l: tea 0.88
v 8 1 [warm] a: lemonade 0.75
::

::stack Two ways to compare
cols: | Dot product | Cosine similarity
{plain} Calculation | Multiply and add | The same, then divide by both lengths
{plain} Looks at | Direction and length | Direction only
{plain} Used in | Attention, inside the model | [Search by meaning](vector-search.html)
::

## The same in Python
```python
import numpy as np

wish = np.array([7, 8])
drinks = {"cocoa": [8, 9], "tea": [2, 9], "lemonade": [8, 1]}

for name, v in drinks.items():
    v = np.array(v)
    dot = wish @ v                                   # multiply and add
    cos = dot / (np.linalg.norm(wish) * np.linalg.norm(v))
    print(name, dot, round(float(cos), 2))
# cocoa 128 1.0
# tea 86 0.88
# lemonade 64 0.75
```

## What it costs
For two vectors with 4,096 numbers you need 4,096 multiplications and 4,095 additions, so about 8,200 small calculations. One such calculation with decimal numbers is called a **FLOP**, a floating point operation. A graphics card does about a million billion of them per second. Remember the word, you need it for every estimate later.

::flow One dot product, and where it leads
Two lists of 4096 numbers:c@0,0 | Multiply and add:s@1,0 | One number:ok@2,0
Many dot products:s@0,1 | Matrix product:hl@1,1 | A whole model:p@2,1
Two lists of 4096 numbers > Multiply and add
Multiply and add > One number: score
Many dot products > Matrix product
Matrix product > A whole model
::

> tip: You only need this|A vector describes a thing. Adding changes it a little. The dot product compares two of them. Everything in a transformer is made from these three sentences.

## The official words
| They say | It means |
| **Scalar** | One single number |
| **Norm (magnitude)** | The length of a vector |
| **Inner product** | Another name for the dot product |
| **Unit vector** | A vector with length 1 |

!! A dot product multiplies two vectors place by place and adds up. It is large when the two arrows point the same way.
!! Cosine similarity is the dot product divided by both lengths, so only the direction counts.
!! Attention compares a query vector with key vectors by dot products.

?? What is a vector in one sentence?
A list of numbers in a fixed order that describes something.
?? Calculate the dot product of (1, 2, 3) and (4, 0, 2).
1 × 4 + 2 × 0 + 3 × 2 = 10.
?? What does a dot product near zero mean?
The two directions have nothing to do with each other: the arrows stand at about a right angle.
?? Why divide by the lengths?
Without it, long vectors get high scores only because their numbers are large. After dividing, only the direction counts.
?? What is a FLOP?
One floating point operation: a single addition or multiplication with decimal numbers.
