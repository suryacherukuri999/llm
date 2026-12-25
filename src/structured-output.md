title: Structured output: a model that must keep the form
sum: Programs need clean data, not nice sentences. Instead of begging for JSON you can make every wrong token impossible. You see how a server does that, token by token.
words: structured outputs json schema constrained decoding guided decoding grammar xgrammar guidance outlines function calling tool calls regex validation pydantic retry parsing json mode valid json
---
You ask a model to read an invoice and return the amount. It answers: "Sure! Here is your data: ..." A person is happy, a program crashes. A program needs exactly one form, for example JSON, every time. There are three ways to get it, from weak to strong.

> ex: A form at the town hall|You can ask people: "Please write your date of birth clearly." Many will not. Or you give them a form with eight small boxes where only digits fit. The second way needs no trust. Constrained decoding is the form with boxes.

## Three ways
::stack From asking to forcing
cols: Way | What you do | What can go wrong
{hot} Ask in the prompt | "Answer only with JSON" | A friendly sentence before it, a missing bracket. Works often, not always
{warm} JSON mode | The server guarantees valid JSON | Valid, but with wrong names or missing fields
{good} **Schema** | You give the exact form: names, types, allowed values | The form is always right. The content can still be wrong
::

## How forcing works
Remember: the model gives a [score to every token](next-token.html). Before one is chosen, the server can put **minus infinity** on all tokens that would break the form. They get the chance 0. What is left is always correct.

::flow One step with a guard
Text so far:c@0,0 | Model:hl@1,0 | Scores:p@2,0
Grammar, what may come now?:s@0,1 | Mask:w@1,1 | Only allowed tokens left:ok@2,1
Text so far > Model
Model > Scores
Text so far > Grammar, what may come now?
Grammar, what may come now? > Mask
Mask > Only allowed tokens left
Scores > Only allowed tokens left: + mask
::

This is called **constrained decoding** or guided decoding. Here is one step. The text so far is `{"age":` and the schema says that a number must follow.

::matrix The model would like to write "about", but it is not allowed
[score of the model]
rows: about, "4, 42, null, seven
9.1
7.0
8.4
5.5
6.2
op + mask
[mask]
-∞:hot
-∞:hot
0:ok
-∞:hot
-∞:hot
op =
[what is left]
-∞:dim
-∞:dim
8.4:ok
-∞:dim
-∞:dim
note: The best allowed token wins. The model still chooses, but only among correct ones.
::

## Who knows what is allowed?
The schema is turned into a small machine with states. After each token it moves to the next state, and each state has a list of allowed tokens.

::flow The machine for {"age": number}
start:p@0,0 | after {:p@1,0 | name written:p@2,0
end:ok@0,1 | digits:hl@1,1 | after the colon:p@2,1
start > after {: {
after { > name written: "age"
name written > after the colon: colon
after the colon > digits: 0 to 9
digits > end: }
::

For simple forms (a date, a choice of three words) a machine with fixed states is enough. This is the same as a **regular expression**. JSON can have brackets inside brackets, so it also needs a small stack that remembers which brackets are open. That is called a **context-free grammar**. Programs such as XGrammar and llguidance do this. vLLM and SGLang have them built in.

### What you send
You do not have to build any of this. You send the schema with the question, and the server does the rest.

::note A request to a vLLM server with a schema
"messages": [{"role": "user", "content": "Ben is 42."}] || the question, as always
"response_format": {"type": "json_schema", ...} || "I want this form"
{"type": "object", "properties": {"age": {"type": "integer"}}, || one field, named age, a whole number
"required": ["age"]} || it may not be missing
{"age": 42} || the answer, guaranteed in this form
::

The same servers also take a list of allowed words ("complaint" or "praise") or a regular expression, for example for a phone number.

### Is it slow?
A naive version would test 128,000 tokens in every step. The good programs prepare the masks once, when they see the schema for the first time, and save them. After that a step costs well under a millisecond. The first request with a **new** schema takes a bit longer.

There is even a gain. After `{"` the only possible name is `age`. So no model is needed for it: the server can write all fixed parts at once and jump forward.

::cells What the model must really decide (red). The rest is fixed by the form
row Output: {:dim, "age":dim, colon:dim, 42:hot, comma:dim, "city":dim, colon:dim, "Rome":hot, }:dim
note: Two decisions instead of nine tokens.
::

## The form is right. Is the content right?
Not always. If the text says nothing about the age, the form still wants a number, and the model will **invent** one. So:

1. Allow an empty value: age may be a number **or** `null`.
2. Check the content in your own code: is the age between 0 and 120?
3. If the check fails, send the error back and ask again, at most two or three times.

::seq Check, and ask again with the error
Your program | Server with schema
0>1: text + schema
1>0: {"age": 420}
0!: check fails: 420 is too old
0>1: your answer had age 420, allowed is 0 to 120
1+>0: {"age": 42}
0+: check passed
::

> warn: Do not squeeze the thinking|If the model may write only JSON, it has no place to think before the answer, and hard questions get worse. Let it think in free text first (or give the form a field "reason" **before** the field "result"), and force only the final part.

## Tool calls are the same thing
When a model [uses a tool](tools-agents.html), it writes the name of a function and its inputs as JSON. With constrained decoding these calls are always readable. That is why agents became reliable.

## A tiny version in Python
```python
import numpy as np

vocab = ["about ", "{", "}", '"age"', ":", "4", "2", "seven", " null"]
allowed = {                                # state: {token: next state}
    "start": {"{": "name"},
    "name": {'"age"': "colon"},
    "colon": {":": "first digit"},
    "first digit": {"4": "digits", "2": "digits"},
    "digits": {"4": "digits", "2": "digits", "}": "end"},
}
rng = np.random.default_rng(3)
state, text = "start", ""
while state != "end":
    scores = rng.normal(size=len(vocab))           # a model that writes nonsense
    mask = [0 if t in allowed[state] else -np.inf for t in vocab]
    token = vocab[int((scores + mask).argmax())]
    text, state = text + token, allowed[state][token]
print(text)                                        # {"age":44}
```
The "model" here is pure noise, and still the result is valid. That shows two things: the form is guaranteed, the truth is not.

## The official words
| They say | It means |
| **Logit masking** | Forbidden tokens get the score minus infinity |
| **Regular expression (regex)** | A pattern for simple texts, for example a date |
| **Pydantic** | A Python library in which many people write down the form |
| **Outlines, Guidance** | Two well known libraries for this |
| **Validation, retry** | Check the result, and ask again if it is wrong |

!! Constrained decoding sets the scores of all tokens that would break the format to minus infinity.
!! A schema guarantees the form, never the truth of the content. So check the values yourself.
!! Let the model think in free text first and force the format only for the final answer.

?? What is the difference between JSON mode and a schema?
JSON mode guarantees only valid JSON. A schema also guarantees the names, types and allowed values.
?? How does a server know which tokens are allowed next?
The schema was turned into a small machine with states. The current state has a list of allowed tokens.
?? Can constrained decoding make an answer faster?
Yes, a bit. Fixed parts of the form need no decision of the model and can be written at once.
?? The field "age" is not in the text, but the schema demands a number. What happens?
The model invents one. So allow null for missing values.
?? Why should thinking come before the forced part?
In a fixed form there is no room for steps in between, and hard tasks get worse results.
