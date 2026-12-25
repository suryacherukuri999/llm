title: Softmax: from scores to chances
sum: A model first gives raw scores. Softmax turns them into chances that add up to 100%. It appears twice in every language model: in attention and at the very end.
words: softmax probability logits exponential e to the x normalise distribution temperature overflow argmax sum to one
---
A model calculates a raw score for each possible next word. Scores can be anything: 3, 1, 0, −1. But you want to say "Paris with 83%". For that the numbers must be positive and add up to 100%. The small calculation that does it is called **softmax**.

> ex: Points become slices of a cake|Four teams have points. The cake is shared by points, but with a twist: each extra point does not add a bit, it **multiplies** the slice by about 2.7. So the best team gets much more than the others, and still nobody gets nothing.

## The two steps
Say the model reads "The capital of France is" and gives these scores to four words.

::matrix Scores, then e to the power of the score, then divided by the sum
[score]
rows: Paris, a, London, blue
3
1
0
-1
op →
[e to the score] heat max=21
rows: ,,,
20.09
2.72
1.00
0.37
op →
[chance] heat max=84
rows: ,,,
83.1%
11.2%
4.1%
1.5%
note: The sum in the middle is 24.17. And 20.09 divided by 24.17 is 83.1%.
::

::steps Softmax by hand
Make every score positive | Calculate e to the power of the score. The number e is about 2.718 | 3 becomes 20.09
Add up | 20.09 + 2.72 + 1.00 + 0.37 | 24.17
Divide each by the sum | 20.09 / 24.17 | 83.1%
::

## Why this strange e?
Look at the curve. It is never negative, also for a score of −100. And one step to the right always multiplies by the same number.

::curve e to the power of x: always positive, and growing faster and faster
x: score
y: e to the power of the score
xr: -3, 3
yr: 0, 21
xt: -3=-3, -2=-2, -1=-1, 0=0, 1=1, 2=2, 3=3
yt: 0=0, 5=5, 10=10, 15=15, 20=20
line eˣ [hot]: -3 0.05, -2.5 0.082, -2 0.135, -1.5 0.223, -1 0.368, -0.5 0.607, 0 1, 0.5 1.65, 1 2.72, 1.5 4.48, 2 7.39, 2.5 12.18, 2.8 16.44, 3 20.09
mark 0 1 al: score 0 gives 1
mark 2 7.39 l: score 2 gives 7.4
::

Because of that only the **distance** between scores counts. If you add 10 to every score, all chances stay exactly the same: 13, 11, 10, 9 gives again 83%, 11%, 4% and 1.5%.

::bars Four chances from the scores 3, 1, 0 and −1
Paris | 83.1% | 83.1 | good
a | 11.2% | 11.2
London | 4.1% | 4.1
blue | 1.5% | 1.5
::

## Larger distances make it more certain
Multiply all scores by 2 and the winner takes nearly everything. Divide them by 2 and the others get a better chance. That is the whole secret of the [temperature](temperature.html) setting.

::stack The same scores, stretched and squeezed
cols: Scores | Paris | a | London | blue
{hot} times 2: 6, 2, 0, −2 | 97.9% | 1.8% | 0.2% | 0.03%
{plain} normal: 3, 1, 0, −1 | 83.1% | 11.2% | 4.1% | 1.5%
{app} half: 1.5, 0.5, 0, −0.5 | 57.9% | 21.3% | 12.9% | 7.8%
::

> note: Why "soft"|A hard maximum would say: Paris 100%, all others 0%. Softmax is the soft version: the best one gets most, but the others keep a little. And this softness is needed for learning: if a small change of a score never changed the result, the model could not find out in which direction to improve.

## The two places in a language model
::flow Softmax appears in two places
Scores between tokens:s@0,0 | Softmax:hl@1,0 | How much to look at whom:ok@2,0
Scores of all words:s@0,1 | Softmax#2:hl@1,1 | Chance of each next word:ok@2,1
Scores between tokens > Softmax: in attention
Softmax > How much to look at whom
Scores of all words > Softmax#2: at the end
Softmax#2 > Chance of each next word
::

In attention it says: "look 60% at this word and 5% at that one". There are 32 blocks with 32 heads in an 8B model, so it runs a thousand times per token. At the end it runs over the whole vocabulary: 128,256 scores in Llama 3.1.

## In Python, and one trap
```python
import numpy as np

def softmax(scores):
    x = np.asarray(scores, dtype=np.float32)
    x = x - x.max()              # the trap: without this, large scores overflow
    e = np.exp(x)
    return e / e.sum()

print(softmax([3, 1, 0, -1]).round(3))        # [0.831 0.112 0.041 0.015]
print(softmax([1000, 998, 997, 996]).round(3)) # [0.831 0.112 0.041 0.015]
print(np.exp(np.float32(100)))                # inf
```

The normal 32 bit numbers of a computer end at about 3.4 × 10³⁸. And e to the power of 89 is already larger than that. The result is "infinity", and infinity divided by infinity is no number at all (NaN). So every library subtracts the largest score first. The chances do not change, because only distances count.

::matrix The trick: subtract the largest score first, then nothing can overflow
[scores]
1000
998
997
996
op − 1000 =
[small scores]
0
-2
-3
-4
op e to it =
[no overflow] heat max=1
1.000
0.135
0.050
0.018
op ÷ 1.203 =
[chance] heat max=84
83.1%
11.2%
4.1%
1.5%
::

> tip: In one line|Softmax: e to each score, divided by the sum of all of them. Always positive, always adds up to one, only distances count.

## The official words
| They say | It means |
| **Probability distribution** | Chances that are never negative and add up to 1 |
| **Argmax** | Simply take the place with the highest score |
| **Normalize** | Divide by the sum, so that all together make 1 |
| **Exponential function** | e to the power of x. It is never negative and grows quickly |

!! Softmax turns scores into positive numbers that add up to one: e to the score, divided by the sum.
!! Only differences between scores matter. Adding a constant changes nothing, multiplying makes it sharper or flatter.
!! In practice you subtract the maximum first, otherwise e to the score overflows.

?? What are the raw scores before softmax called?
Logits.
?? What happens to the chances if every score grows by 5?
Nothing. Only the distances between the scores count.
?? Two scores are equal. What do you know about their chances?
They are equal too.
?? One score is 1 higher than another. How do the chances compare?
The higher one is about 2.7 times as likely, because e to the power of 1 is 2.718.
?? Where is softmax used in a transformer?
In every attention head, over the scores between tokens, and once at the end, over all words of the vocabulary.
