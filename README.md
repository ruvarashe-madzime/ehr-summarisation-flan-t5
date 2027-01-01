# EHR summarisation with Flan-T5

Code for my honours project at the University of the Western Cape, supervised by Clement Nyirenda. It fine-tunes `google/flan-t5-base` on question-answer pairs from clinical notes, so that you can ask for a summary of one topic instead of reading the whole note.

Paper: [Enhanced Electronic Health Records Text Summarization Using Large Language Models](https://arxiv.org/abs/2410.09628)

This is a research prototype trained on a small dataset. It is not for clinical use.

## Files

- `preprocess.py`: converts the annotation spreadsheet to SQuAD format
- `train.py`: fine-tunes the model and scores it on the test split
- `app.py`: Streamlit page for trying the trained model

## Data

The data is not in this repository because it can't be redistributed. I used the why-QA annotations by Jungwei Fan (277 sentences from the 2010 i2b2 discharge summaries). You can request them through the [n2c2 portal](https://portal.dbmi.hms.harvard.edu/projects/n2c2-du/), which requires signing a data use agreement.

Put `relations_whyqa_ann-v7-share.xlsx` in a folder called `data/`.

## Running it

```
pip install -r requirements.txt
python preprocess.py
python train.py
streamlit run app.py
```

I trained on a Google Colab GPU. `train.py` splits the notes 70/15/15 and reports exact match, F1, ROUGE and BLEU. The trained model is saved in `model/`, which is where the app looks for it.

## Reference

Fan, J. (2019). [Annotating and Characterizing Clinical Sentences with Explicit Why-QA Cues](https://aclanthology.org/W19-1913/). Clinical NLP Workshop.
