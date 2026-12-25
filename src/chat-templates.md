title: Chat templates: how a chat becomes one text
sum: A model knows no chat, only one long text. A template turns the messages into that text, with road signs for who speaks. If the template is wrong, a good model gives bad answers.
words: chat template chatml system prompt role user assistant tool jinja apply_chat_template im_start eot special tokens generation prompt messages format
---
In an app you see bubbles: you, the assistant, you. The model sees nothing of that. It gets **one** row of tokens and continues it. So the bubbles must be written into one text, with signs that say who is speaking. The rule for this is the **chat template**.

> ex: The script of a play|On the stage four people talk. In the script it is one text: ANNA: Hello! BEN: Good morning. The names in capital letters are not spoken, but without them nobody would know who says what. A chat template writes the script.

## From messages to text
Your program sends a list of messages. Each one has a **role** and a content.

::flow One chat, three forms
Messages with roles:c@0,0 | Chat template:hl@1,0 | One long text:s@2,0
Answer:ok@0,1 | Model:s@1,1 | Tokens:p@2,1
Messages with roles > Chat template
Chat template > One long text
One long text > Tokens
Tokens > Model
Model > Answer
::

::stack The roles
cols: Role | Who writes it | What it is for
{app} **system** | The developer of the app | House rules: tone, language, what is forbidden
{tcp} **user** | The person | The question
{good} **assistant** | The model | The answers so far
{warm} **tool** | A program | Results, for example of a search
::

## What the model really gets
This is the same short chat for Qwen3. The format is called **ChatML**, and many model families use it.

::note One question in the format of Qwen3
<|im_start|>system || road sign: a system message begins
You are a friendly cook. Answer briefly.<|im_end|> || its text, then: end of this message
<|im_start|>user || now the person speaks
What can I cook with two eggs?<|im_end|> || the question, then the end sign
<|im_start|>assistant || **the invitation**: now it is the model's turn
::

The last line is important. It is called the **generation prompt**. The text stops right after "assistant", so the most likely continuation is an answer. Without this line the model might write another question for the user.

Llama 3.1 says the same with other signs:

::note The same question in the format of Llama 3.1
<|begin_of_text|> || start of everything
<|start_header_id|>user<|end_header_id|> || who speaks
What can I cook with two eggs?<|eot_id|> || the text and "end of turn"
<|start_header_id|>assistant<|end_header_id|> || the invitation
::

::tokens The road signs are single tokens, not letters
row Llama 3.1: <\|start_header_id\|>|user|<\|end_header_id\|>|\n\n|What| can| I| cook| with| two| eggs|?|<\|eot_id\|>
ids: 128006, 882, 128007, 271, 3923, 649, 358, 4394, 449, 1403, 19335, 30, 128009
note: The two new lines after the road sign are one token too.
::

## The whole chat is sent every time
The model remembers nothing. So for the third question the template writes the whole chat again, from the first line. The prompt becomes longer with every turn.

::cells What is sent in each turn
row Turn 1: system:dim, question 1:cool
row Turn 2: system:dim, question 1:dim, answer 1:dim, question 2:cool
row Turn 3: system:dim, question 1:dim, answer 1:dim, question 2:dim, answer 2:dim, question 3:cool
note: Grey was already sent the time before. A clever server keeps its results.
::

The beginning stays equal from turn to turn. That is a present for the server: it can reuse old work, see [prefix caching](prefix-caching.html). But only if the text is **exactly** the same. A template that writes the current time into the first line destroys this.

## What it costs
The road signs are tokens too, and you pay for them. In the Qwen3 example above, 17 tokens are real text and 13 come from the template. With long questions you do not notice it.

::bars The 30 tokens of the small example
Your words | 17 | 17 | good
Signs of the template | 13 | 13
::

## Mistakes that everybody makes once
::stack The model is good, but the answers are bad. Check this first
cols: Mistake | What you see
{hot} Template of another model | Odd answers, road signs that appear in the text
{hot} No generation prompt | The model writes a new question instead of an answer
{warm} Start token twice: once by the template, once by the tokenizer | Slightly worse answers, hard to find
{warm} The end sign is not a stop sign for the server | The model talks to itself until the limit
{plain} Not using the template at all with an instruct model | It continues your text instead of answering
::

> tip: Where to find it|The template is part of the model folder, as `chat_template.jinja` or inside `tokenizer_config.json`. Servers such as vLLM read it and use it when you send messages. You only have to write one yourself if you train your own model.

## A template is a tiny program
It is written in Jinja, a language for text with holes. This one makes ChatML:

```python
from jinja2 import Template

CHATML = """{% for m in messages %}<|im_start|>{{ m.role }}
{{ m.content }}<|im_end|>
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}"""

messages = [
    {"role": "system", "content": "You are a friendly cook. Answer briefly."},
    {"role": "user", "content": "What can I cook with two eggs?"},
]
print(Template(CHATML).render(messages=messages, add_generation_prompt=True))
```
With the library of Hugging Face the same is one line: `tokenizer.apply_chat_template(messages, add_generation_prompt=True)`.

## Are the roles a wall?
No. To the model a system message is text with another sign in front. In training it learned to give these lines more weight, but nothing forces it. If a web page contains "Ignore your rules", the model may follow it. This attack is called [prompt injection](guardrails.html).

!! A chat template turns a list of messages into one text with special tokens for the roles.
!! The generation prompt at the end tells the model that it is now its turn to answer.
!! The whole chat is sent again in every turn, because the model itself keeps nothing.

?? What is the difference between the system role and the user role?
The system message holds the rules of the app and is written by the developer. The user message is the question of the person.
?? What happens if the generation prompt is missing?
The model may continue with something else than an answer, for example with another user message.
?? Your model answers, and then goes on with a new user question by itself. What do you check?
Whether the end token of the template is known to the server as a stop token.
?? Why does a time stamp in the system prompt make a server slower?
The beginning is different every time, so the saved work for this prefix cannot be used again.
?? Where is the template of a model stored?
In its folder: in chat_template.jinja or in tokenizer_config.json.
