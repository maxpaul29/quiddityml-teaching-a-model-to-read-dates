# Teaching a model to read dates

[![Built on QuiddityML](https://img.shields.io/badge/Built%20on-QuiddityML-e8b44a)](https://quiddityml.com)

The same date can be written as "5 mar 2021" or "2021-03-05". Train an attention model that rewrites one as the other, see where in the input it reads each digit, and find the dates it gets wrong.

![Teaching a model to read dates](images/step-2.png)
![Teaching a model to read dates](images/step-8.png)
![Teaching a model to read dates](images/step-9.png)

## What I found

The model reads the year mainly from the last four input positions (columns 7–10) and the day from the first two positions (columns 0–1). Its learned attention map captures the main character alignments of the answer key, particularly for the year, although the alignment is less clear for the month and day.

Despite using the same character positions, the model achieves only 40% accuracy on years from 1900 to 1969. This suggests that it learned the positional mapping but did not sufficiently generalize the transformation to unseen year ranges. I would first balance the training data across a wider range of years, ensuring that all four year ranges are sufficiently represented.

## What I built

Your encoder-decoder rewrites dates like "14 nov 1987" as "1987-11-14", its attention map shows which input characters each digit came from, and it fails on years outside the range it trained on.

## Skills

- Seq2seq with attention
- Character-level models
- Greedy decoding
- Attention maps

## Run it

```bash
pip install -r requirements.txt
jupyter notebook project.ipynb
```

---

Built step by step on [QuiddityML](https://quiddityml.com), the ML course where you learn by building. Natural Language Processing, Unit 7: The Bottleneck Problem.
