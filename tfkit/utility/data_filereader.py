import csv
import warnings
from collections import defaultdict

import nlp2
from tqdm.auto import tqdm

from tfkit.utility import tok


def _classification_rows(fpath):
    """One input and a fixed number of target columns, with no header."""
    width = None
    with open(fpath, encoding='utf-8-sig', newline='') as source:
        reader = csv.reader(source, strict=True)
        end = 0
        try:
            for row in reader:
                start, end = end + 1, reader.line_num
                if not row:
                    continue
                span = str(end) if start == end else f"{start}-{end}"
                location = f"{fpath}:{span}"
                if width is None:
                    width = len(row)
                if len(row) < 2 or len(row) != width:
                    raise ValueError(f"{location}: expected {max(2, width)} CSV columns, got {len(row)}")
                if not row[0].strip():
                    raise ValueError(f"{location}: empty input")
                targets = [[label.strip() for label in field.split(tok.UNIVERSAL_SEP)]
                           for field in row[1:]]
                if any(not all(labels) for labels in targets):
                    raise ValueError(f"{location}: empty label")
                yield row[0], targets, location
        except csv.Error as exc:
            raise ValueError(f"{fpath}:{reader.line_num}: {exc}") from exc
    if width is None:
        raise ValueError(f"{fpath}: empty classification CSV")


def classification_schema(fpath):
    """Infer label vocabularies before yielding any training examples."""
    labels, multi = [], False
    count = 0
    for text, targets, _ in _classification_rows(fpath):
        if (count == 0 and text.strip().casefold() in {"input", "text", "sentence", "文字", "文本"}
                and all(len(column) == 1 and column[0].casefold() in
                        {"label", "labels", "target", "標籤", "标签"} for column in targets)):
            warnings.warn(
                f"{fpath}: first record looks like a CSV header. It is counted as data. "
                "Remove that record from the file if it contains column names.",
                UserWarning, stacklevel=2,
            )
        count += 1
        if not labels:
            labels = [set() for _ in targets]
        for index, values in enumerate(targets):
            labels[index].update(values)
            multi |= len(values) > 1
    # Preserve the legacy shared head type across columns in a split.
    tasks = {f"input_target_{i}" + ("_multi_label" if multi else ""): sorted(values)
             for i, values in enumerate(labels)}
    return count, tasks


def get_multiclas_data_from_file(fpath):
    _, tasks = classification_schema(fpath)
    chunk = []
    for text, targets, _ in _classification_rows(fpath):
        for task, labels in zip(tasks, targets):
            chunk.append({"task": task, "input": text, "target": labels})
        if len(chunk) >= 70000:
            yield chunk
            chunk = []
    if chunk:
        yield chunk
    return tasks


def _unknown_label_error(task, unknown, test_path):
    # Only rescan on error. No per-row index or input text is needed.
    column = task.split('_multi_label')[0].partition('input_target_')[2]
    if test_path is not None and column.isdecimal():
        index = int(column)
        for _, targets, location in _classification_rows(test_path):
            if index >= len(targets):
                continue
            missing = unknown.intersection(targets[index])
            if missing:
                return (f"{location}: column {index + 2} ({task}): "
                        f"labels missing from training data: {sorted(missing)}")
    return f"{task}: labels missing from training data: {sorted(unknown)}"


def classification_mapping(test_tasks, train_tasks, *, test_path=None):
    """Map each test column to the corresponding training head, even on subsets."""
    suffix = '_multi_label'
    by_column = {name.split(suffix)[0]: name for name in train_tasks}
    mapping = {}
    for test, labels in test_tasks.items():
        train = by_column.get(test.split(suffix)[0])
        if train is None or (test.endswith(suffix) and not train.endswith(suffix)):
            raise ValueError(f"Incompatible test column: {test}")
        unknown = set(labels).difference(train_tasks[train])
        if unknown:
            raise ValueError(_unknown_label_error(test, unknown, test_path))
        mapping[test] = train
    if len(mapping) != len(train_tasks):
        raise ValueError("Train and test CSVs must have the same number of target columns")
    return mapping


def align_classification_tasks(dataset, train_tasks, *, test_path=None):
    mapping = classification_mapping(dataset.task, train_tasks, test_path=test_path)
    dataset.sample['task'] = [mapping[task] for task in dataset.sample['task']]
    dataset.task = dataset.task_dict = train_tasks


def get_clas_data_from_file(fpath):
    task_label_dict = defaultdict(list)
    task = 'clas'
    task_label_dict[task] = []
    for rows in nlp2.read_csv_chunk(fpath, ','):
        chunk = []
        for row in rows:
            source_text = row[0]
            target_text = row[1]
            if target_text not in task_label_dict[task]:
                task_label_dict[task].append(target_text)
            chunk.append({"task": task, "input": source_text, "target": task_label_dict[task].index(target_text)})
        yield chunk
    return task_label_dict


def get_gen_data_from_file(fpath):
    task_label_dict = defaultdict(list)
    task = 'gen'
    task_label_dict[task] = []
    print("Reading data from file...")
    for rows in nlp2.read_csv_chunk(fpath, ','):
        chunk = []
        for row in rows:
            source_text = str(row[0]).strip()
            target_text = str(row[1]).strip()
            negative_text = str(row[2]).strip() if len(row) > 2 else None
            if len(source_text) == 0 or len(target_text) == 0:
                continue
            chunk.append({"task": task, "input": source_text, "target": target_text, "ntarget": negative_text})
        yield chunk
    return task_label_dict


def get_qa_data_from_file(fpath):
    task_label_dict = defaultdict(list)
    task = 'qa'
    task_label_dict[task] = []
    for rows in nlp2.read_csv_chunk(fpath, ','):
        chunk = []
        for row in rows:
            context, start, end = row
            chunk.append({"task": task, "input": context, "target": [start, end]})
        yield chunk
    return task_label_dict


def get_tag_data_from_file(fpath, text_index: int = 0, label_index: int = 1, separator=" "):
    task_label_dict = defaultdict(list)
    task = 'tag'
    labels = []
    for rows in nlp2.read_csv_chunk(fpath, ','):
        for row in rows:
            for i in row[1].split(separator):
                if i not in labels and len(i.strip()) > 0:
                    labels.append(i)
                    labels.sort()
    task_label_dict[task] = labels

    for rows in nlp2.read_csv_chunk(fpath, ','):
        chunk = []
        for row in rows:
            chunk.append({"task": task, "input": row[text_index].strip(), "target": row[label_index].strip(),
                          'separator': separator})
        yield chunk
    return task_label_dict


def get_tag_data_from_file_col(fpath, text_index: int = 0, label_index: int = 1, separator=" ", **kwargs):
    tasks = defaultdict(list)
    task = 'default'
    labels = []
    with open(fpath, 'r', encoding='utf-8') as f:
        lines = f.read().splitlines()
        for line in tqdm(lines):
            rows = line.split(separator)
            if len(rows) > 1:
                if rows[label_index] not in labels and len(rows[label_index]) > 0:
                    labels.append(rows[label_index])
                    labels.sort()
    tasks[task] = labels
    with open(fpath, 'r', encoding='utf-8') as f:
        lines = f.read().splitlines()
        x, y = "", ""
        for line in tqdm(lines):
            rows = line.split(separator)
            if len(rows) == 1:
                yield tasks, task, x.strip(), [y.strip()]
                x, y = "", ""
            else:
                if len(rows[text_index]) > 0:
                    x += rows[text_index].replace(" ", "_") + separator
                    y += rows[label_index].replace(" ", "_") + separator
