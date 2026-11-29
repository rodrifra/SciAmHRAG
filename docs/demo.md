# Demo

Back to the [README](../README.md).

Screenshots of the Gradio app, taken on the author's machine. The interface is in Spanish; the questions and the answers in these screenshots are in English. They show two questions in a row: a search, and a follow-up that refers to the first results by number.

## 1. Search

Question: `Search for articles on quantum black holes`. The panel on the right lists the five retrieved articles with date, authors, score and a link to the PDF. The answer cites them as [1] to [5] and ends with a list of sources.

![Search for articles on quantum black holes: five retrieved articles with score and PDF link, and an answer with citations](images/find.png)

## 2. Follow-up comparison

Question: `compare article 1 an 4`. The typo is in the original question, and the model handles it. The answer compares results [1] and [4] of the previous search. It is too long for one screen, so it is shown in five screenshots, in order. Each one starts with text that the previous one ended with, so the sequence can be followed without cuts or edits.

![Comparison, part 1 of 5: the question and the opening of the answer](images/compare-1.png)

![Comparison, part 2 of 5](images/compare-2.png)

![Comparison, part 3 of 5](images/compare-3.png)

![Comparison, part 4 of 5](images/compare-4.png)

![Comparison, part 5 of 5: conclusion and sources](images/compare-5.png)

## What these screenshots are not

They are examples of behaviour, not an evaluation. They do not show that every citation matches the text of its article. Retrieval quality is measured in [Testing and evaluation](testing.md#evaluation).
