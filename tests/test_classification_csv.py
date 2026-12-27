from types import SimpleNamespace

import pytest
import torch
from transformers import BertConfig, BertModel

from tfkit.task.clas import Model, Preprocessor
from tfkit.utility.data_filereader import (
    align_classification_tasks, classification_mapping, classification_schema,
    get_multiclas_data_from_file,
)
from tfkit.utility.data_loader import dataloader_collate


def test_bom_multiline_and_delimiters(tmp_path):
    path = tmp_path / "training.csv"
    path.write_text('"a, b",high /// low\n"測試\n兩行",low\n', encoding='utf-8-sig')
    assert classification_schema(path) == (2, {"input_target_0_multi_label": ["high", "low"]})
    examples = next(get_multiclas_data_from_file(path))
    assert [x['input'] for x in examples] == ['a, b', '測試\n兩行']
    assert examples[0]['target'] == ['high', 'low']


@pytest.mark.parametrize("contents,match", [
    ("", "empty classification"),
    ("x,a\ny\n", ":2: expected"),
    ("x,a\ny,b,c\n", ":2: expected"),
    ("x,a///", ":1: empty label"),
    (" ,a", ":1: empty input"),
    ('x,"a', ":1:"),
])
def test_invalid_rows(tmp_path, contents, match):
    path = tmp_path / "bad.csv"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        next(get_multiclas_data_from_file(path))


def test_incompatible_test_split():
    train = {"input_target_0": ["a", "z"]}
    for test in ({"input_target_0": ["other"]}, {"input_target_0_multi_label": ["a", "z"]}, {}):
        with pytest.raises(ValueError):
            classification_mapping(test, train)


@pytest.mark.parametrize("train_row,expected", [("a", [1]), ("a///z", [[0, 1]])])
def test_test_split_uses_training_indices(tmp_path, train_row, expected):
    train, test = tmp_path / 'train.csv', tmp_path / 'test.csv'
    train.write_text(f"x,{train_row}\ny,z\n", encoding='utf8')
    test.write_text("held out,z\n", encoding='utf8')
    tasks = classification_schema(train)[1]
    held_out = classification_schema(test)[1]
    item = next(get_multiclas_data_from_file(test))[0]
    ds = SimpleNamespace(task=held_out, task_dict=held_out, sample={'task': [item['task']]})
    align_classification_tasks(ds, tasks)
    assert ds.task == ds.task_dict == tasks
    tokenizer = type("Tokenizer", (), {
        "special_tokens_map": {}, "convert_tokens_to_ids": lambda self, t: 1,
        "__len__": lambda self: 8,
    })()
    pre = Preprocessor(tokenizer)
    row = pre.postprocess(dict(item, task=ds.sample['task'][0], task_dict=ds.task_dict,
                               input=[2, 3]), tokenizer, maxlen=16)
    assert row['target'].tolist() == expected
    bert = BertModel(BertConfig(vocab_size=8, num_hidden_layers=1, hidden_size=8,
                                num_attention_heads=2, intermediate_size=16))
    model = Model(tokenizer, bert, tasks)
    batch = dataloader_collate([row])
    loss = model(batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.classifier_list[0].weight.grad is not None
    assert list(model(batch, eval=True)['label_prob'][0]) == list(tasks)


@pytest.mark.parametrize("header", ["text,label", " Input , TARGET ", "文字,標籤", "text,label,target"])
def test_header_warning_keeps_valid_records(tmp_path, header):
    path = tmp_path / "train.csv"
    path.write_text("\n" + header + "\n", encoding="utf-8-sig")
    with pytest.warns(UserWarning, match="header.*counted as data") as notes:
        examples = next(get_multiclas_data_from_file(path))
    assert len(notes) == 1
    assert len(examples) == header.count(",")
    assert examples[0]["input"] == header.split(",")[0]


def test_later_label_and_unrelated_first_row_are_not_flagged(tmp_path):
    import warnings

    path = tmp_path / "train.csv"
    path.write_text("input,negative\ntext,label\n")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert classification_schema(path) == (2, {"input_target_0": ["label", "negative"]})


@pytest.mark.parametrize("bad,location,label", [
    ('secret,new,a', ':3: column 2', 'new'),
    ('"secret\ncontinued",yes,a///bad', ':3-4: column 3', 'bad'),
])
def test_unknown_test_label_points_to_record_without_printing_text(tmp_path, bad, location, label):
    path = tmp_path / "test.csv"
    path.write_text(f"x,yes,a///b\n\n{bad}\n", encoding="utf-8-sig")
    train = {"input_target_0_multi_label": ["yes"], "input_target_1_multi_label": ["a", "b"]}
    test = classification_schema(path)[1]
    with pytest.raises(ValueError) as exc:
        classification_mapping(test, train, test_path=path)
    msg = str(exc.value)
    assert f"{path}{location}" in msg
    assert label in msg and "secret" not in msg and "continued" not in msg


def test_no_second_csv_scan_for_compatible_labels(tmp_path):
    tasks = {"input_target_0": ["yes"]}
    assert classification_mapping(tasks, tasks, test_path=tmp_path / 'absent.csv') == {
        "input_target_0": "input_target_0"
    }
