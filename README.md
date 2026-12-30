<p  align="center">
    <br>
    <img src="https://raw.githubusercontent.com/voidful/TFkit/master/docs/img/tfkit.png" width="300"/>
    <br>
</p>
<br/>
<p align="center">
    <a href="https://pypi.org/project/tfkit/">
        <img alt="PyPI" src="https://img.shields.io/pypi/v/tfkit">
    </a>
    <a href="https://github.com/voidful/tfkit">
        <img alt="Download" src="https://img.shields.io/pypi/dm/tfkit">
    </a>
    <a href="https://github.com/voidful/tfkit">
        <img alt="Last Commit" src="https://img.shields.io/github/last-commit/voidful/tfkit">
    </a>
    <a href="https://www.codefactor.io/repository/github/voidful/tfkit/overview/master">
        <img src="https://www.codefactor.io/repository/github/voidful/tfkit/badge/master" alt="CodeFactor" />
    </a>
    <a href="https://github.com/voidful/tfkit">
        <img src="https://visitor-badge.glitch.me/badge?page_id=voidful.tfkit" alt="Visitor" />
    </a>
    <a href="https://codecov.io/gh/voidful/TFkit">
      <img src="https://codecov.io/gh/voidful/TFkit/branch/master/graph/badge.svg" />
    </a>
</p>

[Sample data](demo_data) · [Documentation](docs) · [Dependencies](requirements.txt) · [Test runner](run_tests.py)

## What is it
TFKit is a tool kit mainly for language generation.  
It leverages the use of transformers on many tasks with different models in this all-in-one framework.   
All you need is a little change of config.  

## Task Supported
With transformer models - BERT/ALBERT/T5/BART......  
|  |  |
|-|-|
| Text Generation | :memo: seq2seq language model |
| Text Generation | :pen: causal language model |
| Text Generation | :printer: once generation model / once generation model with ctc loss |
| Text Generation | :pencil: onebyone generation model |

# Getting Started
Learn more from the [document](https://voidful.github.io/TFkit/).  

## How To Use

### Step 0. Install this checkout

```bash
git clone https://github.com/voidful/TFkit.git
cd TFkit
python -m pip install .
```

### Step 1. Check a classification CSV locally

Classification is a legacy task. The CSV reader and label mapping have offline tests.
For a first check, run this from the repository root. It does not download model weights.

```bash
python -m tfkit.task.clas.check demo_data/classification.csv
```

Expect 3 rows and a multi-label target. To check your own splits, use UTF-8 CSV
**without a header**. Keep the same number and order of target columns in each
file. Quote text containing commas and separate multiple labels with `///`.
Both the checker and the training reader warn about common first rows such as
`text,label` and `input,target`. All rows still count. Remove a header from
the file before training so its column names do not create extra labels.

```csv
"Fast, accurate service",positive
Delivery was late,negative
```

```bash
python -m tfkit.task.clas.check training_data.csv --test testing_data.csv
```

A test split can omit labels. New labels require a matching training example.
For an unseen test label, the checker points to a record and the one-based
CSV column. For example, `testing_data.csv:4-5: column 3` means the second
target of a quoted record spanning physical lines 4 and 5. Check for typos
before changing the training vocabulary. Keep held-out examples out of training.
After editing CSVs, remove any previously generated dataset caches before reusing them.
See [other task formats](docs/tasks.md).

### Step 2. Train a legacy classifier

The following example needs a compatible Transformers installation and access to
the pretrained weights. Use your own two split files from Step 1.

```bash
tfkit-train \
--task clas \
--config xlm-roberta-base \
--train training_data.csv \
--test testing_data.csv \
--lr 4e-5 \
--maxlen 384 \
--epoch 10 \
--savedir roberta_sentiment_classifier
```

### Step 3: Evaluate
```bash
tfkit-eval \
--model roberta_sentiment_classifier/1.pt \
--metric clas \
--valid testing_data.csv
```

## Advanced features
<details>
  <summary>Multi-task training </summary>

  ```bash
  tfkit-train \
    --task clas clas \
    --config xlm-roberta-base \
    --train training_data_taskA.csv training_data_taskB.csv \
    --test testing_data_taskA.csv testing_data_taskB.csv \
    --lr 4e-5 \
    --maxlen 384 \
    --epoch 10 \
    --savedir roberta_sentiment_classifier_multi_task
  ```
</details>

## Legacy tasks
The following training pipelines are outside the actively maintained generation tasks.

|  |  |
|-|-|
| Classification  | :label: multi-class and multi-label classification |
| Question Answering  | :page_with_curl: extractive qa |
| Question Answering  | :radio_button: multiple-choice qa |
| Tagging  | :eye_speech_bubble: sequence level tagging / sequence level with crf  |
| Self-supervise Learning | :diving_mask: mask language model |

## Supplement
- [transformers models list](https://huggingface.co/models): you can find any pretrained models here   
- [nlprep](https://github.com/voidful/NLPrep): download and preprocessing data in one line     
- [nlp2go](https://github.com/voidful/nlp2go): create demo api as quickly as possible.


## Contributing
Thanks for your interest.There are many ways to contribute to this project. Get started [here](https://github.com/voidful/tfkit/blob/master/CONTRIBUTING.md).

## License ![PyPI - License](https://img.shields.io/github/license/voidful/tfkit)

* [License](https://github.com/voidful/tfkit/blob/master/LICENSE)

## Icons reference
Icons modify from <a href="http://www.freepik.com/" title="Freepik">Freepik</a> from <a href="https://www.flaticon.com/" title="Flaticon">www.flaticon.com</a>      
Icons modify from <a href="https://www.flaticon.com/authors/nikita-golubev" title="Nikita Golubev">Nikita Golubev</a> from <a href="https://www.flaticon.com/" title="Flaticon">www.flaticon.com</a>      
