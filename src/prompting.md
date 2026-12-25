title: Prompting: zero-shot, few-shot and chain of thought
sum: You cannot change the weights for every question, but you can change the text in front of it. What a good prompt says, why three examples often beat a page of rules, when to let the model think first, and how to test a prompt like code.
words: prompt engineering prompting zero-shot one-shot few-shot in-context learning icl demonstrations chain of thought cot step by step prompt template prompt chaining decomposition role instruction delimiters output format example order prompt versioning regression test dspy automatic prompt optimization meta prompting prompt sensitivity prompt vs fine-tuning
---
The weights of a model are fixed. What you can change for every question is the text that it reads: the **prompt**. This text decides a lot. The same model can be useless with one prompt and excellent with another. Writing and testing prompts is called **prompt engineering**.

> ex: A new colleague|"Sort these letters!" Your new colleague is clever, but started this morning. Into which piles? What about a letter that fits nowhere? You show three sorted letters and say where the doubtful ones go. Now the work is right. The colleague did not get smarter. The task got clear.

## What stands in a good prompt?
::note A prompt that sorts the mail of a shoe shop
You sort mails for a shoe shop. || the **role** and the goal
Answer with one word: order, return, other. || the **form** of the answer, because a program reads it
If you are not sure, answer: other. || what to do **in doubt**
<mail> Where is my parcel? </mail> order || a solved **example**
<mail> They are too small. </mail> return || one more
<mail> My left shoe has a hole. </mail> || the **input**, with marks around it
::

Bad prompts are seldom too short. They leave something open. Say what the model should do, not only what it should not do:

::stack The same wish, open and clear
cols: Open | Clear
{plain} "Keep it short" | "At most three sentences"
{plain} "Do not invent anything" | "Use only the text between the marks. If the answer is not there, write: not found"
{plain} "Be careful with refunds" | "If the amount is over 100 euros, write: ask a person"
::

## Zero-shot and few-shot
**Zero-shot** means: only the task, no example. **One-shot** is one solved example, **few-shot** a handful, often 3 to 10.

::cells The same mail, asked in two ways
row Zero-shot: rules:cool, new mail:hot, answer?:gap
row Few-shot: rules:cool, mail + answer:warm, mail + answer:warm, mail + answer:warm, new mail:hot, answer?:gap
note: Yellow: solved examples. The model continues the pattern.
::

Why does that work? A model [continues a text](what-is-an-llm.html). After three solved mails, the most likely continuation is a fourth one, solved in exactly the same form. This is called **in-context learning** (ICL): the model picks up the task from the text it is reading. No weight changes, and after this request everything is forgotten.

::bars GPT-3 in a quiz with general knowledge (TriviaQA, 2020)
Zero-shot | 64% right | 64.3
One-shot | 68% | 68.0
Few-shot, 64 examples | 71% | 71.2 | good
::

::stack Two ways to learn from examples
cols: | In the prompt | [Fine-tuning](fine-tuning.html)
{plain} Examples | 3 to 50 | hundreds to many thousands
{plain} What changes | nothing in the model | the weights, or a small [add-on](lora.html)
{plain} Ready after | seconds | hours or days
{plain} You pay | with every request: the examples are read again | once, before the start
{plain} Best for | form, style, sorting rules | a lasting habit and very many requests
::

Examples cost tokens. 50 examples with 80 tokens each are 4,000 tokens, or 0.13 seconds of reading for Llama 3.1 8B on an H100. If they stand **in front**, always the same, the [prefix cache](prefix-caching.html) reads them only once.

### Which examples?
A study of 2021 changed only the choice, the form and the order of the examples for GPT-3. The results went from nearly guessing to nearly the best ever measured. So:

::steps Four rules for examples
Show the difficult cases | the doubtful mail, not three easy ones | shows where the line is
Mix the answers | not five times "order" in a row | or the model leans towards it
Test two orders | the last example pulls the most | easy to check
Keep the form exact | the same marks as in the real input | the form is copied too
::

## Let it think before it answers
Tokens are written from left to right. What stands first cannot use what comes later. So ask for the reason **before** the result:

::cells The order inside the answer
row Result first: return:hot, because ...:gap
row Reason first: the shoe has a hole:cool, so it comes back:cool, return:ok
note: In the first row the reason is only an excuse for a word that was already chosen.
::

This is the idea of **chain of thought** (CoT): let the model write the steps. In 2022 one sentence was enough:

::bars "Let's think step by step": school mathematics (GSM8K, a GPT-3 model of 2022)
Without the sentence | 10% right | 10.4 | hot
With it | 41% right | 40.7 | good
::

Today's [reasoning models](reasoning-models.html) do this by themselves. For them OpenAI advises against the sentence: it may bring nothing, and sometimes it even harms. Tell such a model the goal and the rules, not the way.

## One big task, or four small ones?
::flow A complaint, worked on in steps
Mail:c@0,0 | 1. Pull out the facts:s@1,0 | 2. Look up the order:db@2,0
Send:ok@0,1 | 4. Check the rules:hl@1,1 | 3. Write the answer:s@2,1
Mail > 1. Pull out the facts
1. Pull out the facts > 2. Look up the order
2. Look up the order > 3. Write the answer
3. Write the answer > 4. Check the rules
4. Check the rules > Send
::

Each step has one job, can be tested alone, and may use its own model: a small one for step 1, a large one for step 3. The price is more requests, so more waiting time.

## Test a prompt like code
A prompt is a program in plain language. One changed word can repair one case and break ten others.

::steps The way of a new prompt
Save it with a number | in Git, like code | version 12
Run the test set | 50 to 500 [real cases](evaluation.html) | 94% right
Compare case by case | with version 11 | 9 better, 2 worse
Give it to a few users | 5% first, then all | watch the numbers
::

A new model needs a new test, because prompts do not move well from one model to the next. A program can also search for you. Tools like **DSPy** try many instructions and examples, score each with your test set, and keep the best.

```python
RULES = "Sort the mail of a shoe shop. Answer with one word: order, return or other."
SOLVED = [("Where is my parcel?", "order"), ("They are too small.", "return"),
          ("Do you sell hats?", "other")]

def few_shot(mail, n):
    chat = [{"role": "system", "content": RULES}]
    for text, answer in SOLVED[:n]:                      # solved examples as an old chat
        chat += [{"role": "user", "content": text},
                 {"role": "assistant", "content": answer}]
    return chat + [{"role": "user", "content": mail}]    # the new mail stands at the end

for n in (0, 3):
    print(n, "examples:", len(few_shot("My left shoe has a hole.", n)), "messages")
# 0 examples: 2 messages
# 3 examples: 8 messages
```

::stack The prompt is not enough. What next?
cols: What you see | Try
{tcp} Facts are missing or old | [RAG](rag.html): look them up
{warm} The form breaks now and then | [structured output](structured-output.html)
{hot} It fails at several steps of thinking | small steps, a reasoning model, or a larger one
{app} The style is never quite right | more examples, then fine-tuning
::

> warn: Tricks from the internet|"You are the best expert in the world", threats, a promised tip: studies of 2023 and 2025 found no general gain from them. Clear rules, good examples and a test set work with every model.

> tip: Say it like this in an interview|"I start zero-shot with the goal, the constraints and the output format. If edge cases fail, I add a few diverse examples. That is in-context learning: no weights change, the model continues the pattern. For multi-step problems I split the task or use a reasoning model. Prompts are versioned and tested on a golden set, with the stable part first for the prefix cache. If facts are missing I add RAG, and I fine-tune only for a lasting behaviour."

## The official words
| They say | It means |
| **Demonstrations** | The solved examples inside a prompt |
| **Prompt template** | A text with gaps that a program fills for every request |
| **Prompt chaining** | The result of one prompt goes into the next one |
| **Delimiters** | Marks that show where a part begins and where it ends |
| **Meta prompting** | A model writes or improves the prompt |
| **Prompt sensitivity** | Small changes of the text change the result |

!! Zero-shot gives only the task. Few-shot adds solved examples, and the model continues the pattern without any change of its weights.
!! Ask for the reason before the result. Reasoning models think by themselves and do not need "step by step".
!! A prompt is code: version it, test it on real cases, and keep the fixed part in front.

?? What is the difference between few-shot prompting and fine-tuning?
Few-shot puts examples into the request and changes nothing in the model. Fine-tuning changes the weights once, and needs far more examples.
?? Why can the order of the examples change the result?
A model leans towards answers that came often or came last. Mix them, and test more than one order.
?? Why should the reason stand before the result?
Tokens are written from left to right, so the result can only use what is already written.
?? Why do the examples stand before the question?
They are the same in every request, so the prefix cache reads them only once.
?? The model does not know today's prices. Which wording helps?
None. The facts must be in the prompt: look them up with RAG or a tool.
