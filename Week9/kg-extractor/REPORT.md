# Exercise 9 report: Text to Knowledge Graph

The tables marked *generated* are filled in by the evaluation cell of the notebook from the last run.

## Ontology

Domain: AI research (people, labs, models, datasets, papers). 8 classes, 10 relations.

| Class | Meaning |
|---|---|
| Person | researcher, engineer or founder |
| Organization | company, lab, university or institute |
| Place | city, region or country |
| Model | named AI model or architecture (BERT, GPT-3, AlexNet) |
| Method | technique or idea (self-attention, reinforcement learning) |
| Dataset | dataset or corpus (ImageNet, Common Crawl) |
| Paper | research paper, by title |
| Award | prize or award |

| Relation | Domain (subject) | Range (object) |
|---|---|---|
| works_at | Person | Organization |
| founded | Person | Organization |
| located_in | Organization | Place |
| part_of | Organization | Organization |
| authored | Person | Paper |
| introduced_in | Model, Method | Paper |
| developed | Person, Organization | Model, Method, Dataset |
| based_on | Model, Method | Model, Method |
| trained_on | Model | Dataset |
| received | Person | Award |

The validator rejects a triple with an unknown class or relation, a domain or range violation,
a pronoun or reference instead of a name ("he", "the model"), or a self loop.

## Evaluation (generated)

Six paragraphs, 49 hand-written reference triples. Recall and precision count entity pairs only
(as in 9.2). Precision understates quality: a true fact that is not in the reference counts as wrong.

<!-- eval -->
Model: `llama3.2:3b`, 1 repair round(s). Merges: spaCy 4 references + 3 names, LLM 0 references + 0 names.

| system | triples | recall | precision | distinct relation names |
|---|---|---|---|---|
| spaCy, no ontology (raw verbs) | 46 | 0.59 | 0.63 | 23 |
| spaCy + ontology | 19 | 0.37 | 0.95 | 7 |
| LLM, no ontology (free) | 39 | 0.61 | 0.79 | 20 |
| LLM + ontology (+ repair) | 35 | 0.59 | 0.86 | 10 |
<!-- /eval -->

## Failures (checked by hand against the `llama3.2:3b` run)

**spaCy**

| Text | Output | Why it failed |
|---|---|---|
| "The Transformer was introduced in the paper Attention Is All You Need" | (Transformer, introduced_in, the paper), rejected; the real fact is missed | The parser reads the title as a clause ("Attention *is* All"), so the object stops at "the paper". No named paper comes before it, so the reference cannot be resolved. |
| "It is based on the encoder of the Transformer." (BERT) | (It, based_on, the encoder), rejected; (BERT, based_on, Transformer) is missed | spaCy has no coreference, so "It" stays a pronoun. The object also stops at "the encoder" instead of reaching "Transformer". |
| "Google acquired the company in 2014" (DeepMind) | (Demis Hassabis, part_of, Google), accepted | NER tagged "Demis Hassabis" as an organisation, so "the company" was resolved to him and not to DeepMind. The triple has valid types, so the validator let a false fact in. |

**LLM**

| Text | Output | Why it failed |
|---|---|---|
| "Ashish Vaswani and Noam Shazeer, who worked at Google Brain" | (Google Brain, works_at, Ashish Vaswani), rejected | The model reversed subject and object. The repair round got the error message and returned the same reversed triple, so a correct fact was lost. The same thing happened with "was founded by" (DeepMind) and "was developed by" (AlexNet): 12 of the 22 rejected triples are only reversed. |
| "LeCun was the Chief AI Scientist at Meta, and he developed convolutional neural networks." | nothing (guided); (Yoshua Bengio, developed, CNNs) (free) | Pronoun resolution failed. The guided run skipped the fact, and the free run gave "he" to the wrong person. |
| "Hassabis received the Nobel Prize in Chemistry" | (Mustafa Suleyman, received, Nobel Prize in Chemistry) and (Demis Hassabis, authored, Nobel Prize in Chemistry), accepted | Both were added in the repair round. The first is false; in the second the model typed the prize as a Paper. The validator trusts the model's classes, so well-typed false facts pass. |

## What I would change

- **Fix reversed triples in code.** The biggest LLM loss is direction: 12 of the 22 rejected
  triples become valid if subject and object are swapped, and the repair round did not fix them.
  Swapping them in code before asking the model again would bring back up to 11 of the 20
  reference facts the LLM missed.
- **spaCy typing.** Many spaCy errors come from NER (Mila tagged as a person, Demis Hassabis as an
  organisation, some model names missed). An `EntityRuler` with a small list of model and dataset names, or a
  classifier trained on the accepted LLM triples, would fix most of them.
- **spaCy coverage.** It only finds facts that hang off a verb. Pronoun subjects ("It is based on")
  and appositions ("Fei-Fei Li, a professor at Stanford") are lost. A coreference step before
  parsing and a rule for appositions would add most of the missed facts.
- **LLM invented facts.** The validator checks types, not truth, so a well-typed wrong fact passes
  (and the repair round can add new ones). I would ask the model for the supporting sentence of
  each triple and drop triples whose evidence is not in the text.
- **Ontology gaps.** Roles ("Chief AI Scientist at Meta") and dates ("in 2018") have no place in
  the ontology, so they are skipped or forced into the wrong relation. A `role` property on
  `works_at` and a `year` on facts would keep them, and would feed the timestamped graph.
- **Evaluation.** Six paragraphs are few. I would add more, score the relation name too (possible
  now that both methods use the ontology's names), and have a second person write references.
