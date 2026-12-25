title: Neurons, layers and networks
sum: A neuron weighs its inputs, adds them up and bends the result. A layer is many neurons side by side, and that is just a matrix. This is the smallest building block of every language model.
words: neural network neuron perceptron weight bias activation function relu gelu silu swish mlp multilayer perceptron hidden layer forward pass nonlinearity deep learning
---
"Neural network" sounds like a brain. In fact it is a calculation with three steps: multiply, add up, bend. This page builds one from a single neuron up to a network, with numbers small enough for your head.

> ex: Umbrella, yes or no?|You look at dark clouds, at the wind, and at the hat on your head. Clouds count a lot, wind a little, and a hat speaks against the umbrella. You weigh the three signs, add them up, and if the sum is high enough, you take the umbrella. A neuron does exactly this.

## One neuron
Each input gets a **weight**: how much it counts, and in which direction. A last number, the **bias**, says how hard it is to convince the neuron at all.

::net One neuron with three inputs
layer Input: 0.9, 0.4, 0
layer Sum: 1.2:hot
layer Output: 1.2:ok
note: The lines carry the weights 2, 0.5 and −1
::

::steps The calculation for a day with dark clouds
Weigh | clouds 0.9 × 2, wind 0.4 × 0.5, hat 0 × (−1) | 1.8 and 0.2 and 0
Add up, with the bias −0.8 | 1.8 + 0.2 + 0 − 0.8 | 1.2
Bend | negative results become 0, positive ones stay | 1.2, so take it
::

On a sunny day with a hat (0.1, 0.6, 1) the sum is 0.2 + 0.3 − 1 − 0.8 = −1.3. After the bend: 0. The neuron stays silent.

## The bend: the activation function
The last step is called the **activation function**. The simplest one is ReLU: below zero the result is 0, above zero the number passes unchanged. Language models today use softer curves with the names GELU and SiLU.

::curve The hard bend ReLU and its soft sister SiLU
x: sum of the neuron
y: output
xr: -4, 4
yr: -0.6, 4
xt: -4=-4, -2=-2, 0=0, 2=2, 4=4
yt: 0=0, 2=2, 4=4
fn ReLU [hot]: relu
line SiLU [good]: -4 -0.072, -3.5 -0.103, -3 -0.142, -2.5 -0.19, -2 -0.238, -1.5 -0.274, -1 -0.269, -0.5 -0.189, 0 0, 0.5 0.311, 1 0.731, 1.5 1.226, 2 1.762, 2.5 2.31, 3 2.858, 3.4 3.29
::

## A layer is a matrix
One neuron answers one question. Put many neurons side by side, all with the same inputs, and you have a **layer**. Write the weights of each neuron as one row, and the whole layer becomes one [matrix multiplication](matrices.html).

::matrix Two neurons with three inputs: one matrix, one vector
[weights]
cols: clouds, wind, hat
rows: umbrella?, kite?
2:cool, 0.5:cool, -1:cool
-1:warm, 2:warm, 0:warm
op ×
[input]
0.9
0.4
0
op +
[bias]
-0.8
-0.5
op =
[sum]
1.2
-0.6
op bend
[output]
1.2:ok
0:dim
note: The second neuron asks: a good day for flying a kite? Not today.
::

So a layer with 4,096 inputs and 14,336 neurons is a table of 14,336 × 4,096 weights. That is 58.7 million numbers, one of three such tables in each block of an 8B model.

## Why the bend is needed
Without it, many layers would be worth no more than one. Look at the simplest case: first times 2, then times 3. That is the same as times 6. With matrices it is the same: two of them in a row can always be replaced by a single one.

::flow Two layers without a bend are only one layer
x:c@0,0 | times 2:s@1,0 | times 3:s@2,0 | 6x:p@3,0
x#2:c@0,1 | times 6:hl@1,1 | 6x#2:p@3,1
x > times 2
times 2 > times 3
times 3 > 6x
x#2 > times 6
times 6 > 6x#2
::

With a bend between them, each layer can add something new. Three neurons with ReLU already make a small hill, and from enough hills you can build **any** curve.

::curve A hill from three bent lines: relu(x) − 2 × relu(x − 1) + relu(x − 2)
x: input
y: output
xr: -1, 4
yr: 0, 1.4
xt: -1=-1, 0=0, 1=1, 2=2, 3=3, 4=4
yt: 0=0, 1=1
line hill [hot]: -1 0, 0 0, 1 1, 2 0, 4 0
mark 1 1 r: the second neuron turns it down
mark 2 0 ar: the third one makes it flat again
::

## A network: layers in a row
The output of one layer is the input of the next one. The layers in the middle are called **hidden layers**. A network with many of them is **deep**, and that is where "deep learning" has its name from.

::net A small network: 3 inputs, two hidden layers, 2 outputs
layer Input: 0.9, 0.4, 0
layer Hidden 1: 1.2:cool, 0:dim, 0.7:cool, 0.3:cool
layer Hidden 2: 0.5:warm, 0:dim, 1.1:warm, 0.2:warm
layer Output: 0.8:ok, 0.1
note: Every line is one weight: 3 × 4 + 4 × 4 + 4 × 2 = 36
::

Running a text or a picture through all layers from left to right is the **forward pass**. Nobody chooses the weights by hand. They start as random numbers and are found by [training](gradient-descent.html).

::stack What the words mean in a language model
cols: Word | In the small network | In Llama 3.1 8B
{plain} Input | 3 numbers | 4,096 numbers for each token
{plain} Hidden neurons per layer | 4 | 14,336
{plain} Layers in a row | 3 | 32 blocks, each with attention and one such network
{plain} Weights | 36 | 8 billion
{plain} Bend | ReLU | SiLU, with a [switch](feed-forward.html)
::

## The network from above, in Python
```python
import numpy as np

def relu(x):
    return np.maximum(0, x)

W = np.array([[2.0, 0.5, -1.0],      # one row of weights per neuron
              [-1.0, 2.0, 0.0]])
b = np.array([-0.8, -0.5])           # one bias per neuron

def layer(x):
    return relu(W @ x + b)           # weigh, add up, bend

print(layer(np.array([0.9, 0.4, 0])))    # [1.2 0. ]
print(layer(np.array([0.1, 0.6, 1])))    # [0.  0.6]
```
The second day has little cloud and more wind. Now the umbrella neuron is silent, and the kite neuron speaks.

> tip: One picture to keep|A layer is `bend(W × x + b)`. A network is several of them in a row. A transformer adds only one new idea: attention, which lets the tokens talk to each other.

## The official words
| They say | It means |
| **Multilayer perceptron (MLP)** | The official name of a network with several full layers |
| **Nonlinearity** | The bend after each layer, for example ReLU |
| **Fully connected layer (dense layer)** | Every input goes to every neuron |
| **Swish (SiLU)** | A smooth relative of ReLU |

!! A neuron is a dot product of inputs and weights, plus a bias, followed by a non-linear function.
!! A layer is a matrix multiplication followed by an activation function.
!! Without the activation function, a stack of layers would be equal to one single layer.

?? What are the three steps of a neuron?
Multiply each input by its weight, add everything up with the bias, and send the sum through the activation function.
?? What does ReLU do?
Negative numbers become 0, positive numbers stay as they are.
?? How many weights has a layer with 100 inputs and 50 neurons?
5,000, and 50 more if each neuron has a bias.
?? Why is one row of the weight matrix like one question?
It makes one dot product with the input, so it reacts strongly to one certain pattern.
?? What is a hidden layer?
A layer between input and output. You see neither its input nor its output from outside.
