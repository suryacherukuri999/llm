title: Hallucination: why a model invents things, and what helps
sum: A model can be wrong in perfect sentences. Where that comes from, how you notice it without knowing the answer yourself, and what makes it rare.
words: hallucination confabulation factuality faithfulness factual error grounding grounded answer abstention refuse i do not know calibration uncertainty semantic entropy self-consistency logprobs fact checking verifier entailment nli citation check simpleqa truthfulqa knowledge cutoff intrinsic extrinsic reduce mitigate prevent hallucinations wrong answers trust
---
You ask a model for the birthday of a little known writer. It gives you a date, friendly and precise, and the date is wrong. A false statement that sounds right is called a **hallucination**. It is no rare accident. It follows from the way the machine works. So you cannot switch it off, but you can make it rare and easy to see.

> ex: The friendly passer-by|You ask somebody for the way to the museum. They do not know it, but they want to help, so they point to the left and smile. It sounds exactly like a right answer. You notice the difference twenty minutes later.

## Where does it come from?
The last step of a model is always [a list of chances](next-token.html). It looks different for a known and for an unknown fact:

::bars "The capital of France is ..." (example chances)
Paris | 97% | 97 | good
a | 1% | 1
the | 0.5% | 0.5
::

::bars "The baker Anna Meyer was born in ..." (example chances)
1978 | 6% | 6 | hot
1969 | 5% | 5 | hot
1981 | 5% | 5 | hot
1984 | 4% | 4 | hot
::

In the second list no year stands out. The model has read many birthdays, so it knows the **form** of the answer, but not this fact. One year is picked anyway, and from now on the text continues as if it were true.

::stack Five sources of invented answers
cols: Source | What happens
{hot} Rare facts | seen once or never in training. The form is known, the fact is not
{hot} Guessing was rewarded | in most tests "I do not know" gives no point, a lucky guess does
{warm} Old knowledge | nothing after the end of the [training texts](data-and-scaling.html) is known
{warm} Wrong pages | the [search](rag.html) brought a bad or an old text
{plain} One wrong word | the model believes its own text and goes on from there
::

### A test that teaches guessing
A paper of September 2025, with authors from OpenAI, calls this a main reason why the problem does not go away:

::matrix Ten questions. Both models know six answers. A guess is right one time in four
[ ]
cols: right, wrong, no answer, points today, −1 if wrong
rows: A always guesses, B says "I do not know"
7, 3, 0, 7:hot, 4
6, 0, 4, 6, 6:ok
note: Today the guesser wins. If each wrong answer cost one point, the honest one would win.
::

You see it in real tests too. SimpleQA is a set of 4,326 short questions that were chosen because they are difficult:

::bars GPT-4o in SimpleQA, without any search (2024)
Right | 38% | 38.2 | good
Wrong | 61% | 60.8 | hot
"I do not know" | 1% | 1
::

## Two kinds
::stack Wrong against what?
cols: | Against the world | Against your own text
{plain} Example | a book that does not exist | the page says 30 days, the answer says 60
{plain} Name | not **factual** | not **faithful**
{plain} How to check | search, a database, a person | compare each sentence with the page
{plain} Difficulty | hard | much easier
::

This is the deeper reason why [RAG](rag.html) helps. It turns the hard question "is this true?" into an easy one: "does it stand there?"

## How do you notice it?
Ask the same question several times, at a normal temperature:

::cells The same question five times
row Capital of France: Paris:ok, Paris:ok, Paris:ok, Paris:ok, Paris:ok
row Year of birth: 1978:hot, 1969:hot, 1984:hot, 1981:hot, 1978:hot
note: What the model knows comes again. What it invents changes.
::

```python
from collections import Counter

def agreement(answers):
    best, n = Counter(a.strip().lower() for a in answers).most_common(1)[0]
    return best, n / len(answers)

for answers in (["Paris"] * 5, ["1978", "1969", "1984", "1981", "1978"]):
    best, share = agreement(answers)
    print(best, share, "-> answer" if share >= 0.6 else "-> say: I am not sure")
# paris 1.0 -> answer
# 1978 0.4 -> say: I am not sure
```

The careful form of this idea is **semantic entropy** (Nature, 2024): answers with the same meaning are counted as one, and the spread is the warning. It does not help if the model makes the same mistake every time.

::stack Four ways to find invented statements
cols: Way | Weak side
{good} A small model checks each sentence against the source | you need a source
{good} A program checks links, order numbers, sums | only for exact things
{tcp} Ask several times and compare | more writing. The [prompt is read once](prefix-caching.html)
{plain} Low chances ([logprobs](temperature.html)) at names and numbers | only a hint
::

## What helps?
::flow A careful assistant
Question:c@0,0 | Search:s@1,0
Say "not found":w@0,1 | Found it?:p@1,1 | Write from the pages:s@2,1
Answer with sources:ok@1,2 | Check each sentence:hl@2,2
Question > Search
Search > Found it?
Found it? > Say "not found": no
Found it? > Write from the pages: yes
Write from the pages > Check each sentence
Check each sentence > Answer with sources
::

::stack From strong to weak
cols: Measure | Why
{good} Give it the facts, with RAG or a [tool](tools-agents.html) | it copies instead of remembering
{good} Allow "I do not know" | write it into the rules, show one [example](prompting.html), and give points for it in your own tests
{good} Check before sending | each sentence, each link, each number
{tcp} Ask for one thing at a time | less room for guessing
{warm} A larger or a [reasoning](reasoning-models.html) model | knows more, but still invents
{hot} Temperature 0 | removes the dice, not the mistake. The most likely year can still be wrong
::

You choose how careful the system is. A strict one is seldom wrong, but it often refuses:

::matrix The same assistant with three settings, 100 questions (example)
[ ]
cols: right, wrong, refused
rows: Answers everything, Normal, Strict
80, 20:hot, 0
77, 8:warm, 15
58, 2:ok, 40:hot
note: Always report both numbers. A system that refuses everything is never wrong, and useless.
::

> warn: Do not promise zero|Say "we measure it for our task, and it is below our limit". For money, medicine and law a person has the last word.

> tip: Say it like this in an interview|"A language model always produces a likely continuation. It has no built-in notion of true. Rare facts and training that rewards guessing make it invent. I reduce that by grounding: retrieve, answer only from the sources, cite them, verify each claim, and allow the model to abstain. I track faithfulness and the refusal rate separately. Temperature zero does not fix it, it only makes the error repeatable."

## The official words
| They say | It means |
| **Confabulation** | Another word for an invented answer |
| **Factuality** | Is it true in the world? |
| **Abstention** | The model says that it does not know |
| **Calibration** | "80% sure" is right in 80 of 100 cases |
| **Entailment (NLI)** | Does this sentence follow from that text? The usual check |
| **Intrinsic, extrinsic hallucination** | It contradicts the given text, or adds what the text does not say |

!! A model picks likely words. It knows the form of an answer even when it does not know the fact.
!! Give it sources, allow "I do not know", and check each statement against its source.
!! Measure wrong answers and refusals separately. Temperature 0 is no cure.

?? Why does a model not simply say "I do not know"?
It learned to continue text, and most tests give no points for this sentence, so guessing was rewarded.
?? Does temperature 0 stop hallucinations?
No. It takes the most likely token every time, and that one can be wrong. The mistake is only repeatable now.
?? How can you find an invented fact without knowing the truth?
Ask several times. Known facts come again, invented ones change. Or compare with the sources.
?? Why is an answer from given pages easier to check?
You only ask if the sentence stands in the page, not if it is true in the world. A small model can do that.
?? A new version is never wrong, but it refuses 40% of the questions. Better?
Not by itself. Look at both numbers and decide what a mistake and what a refusal costs you.
