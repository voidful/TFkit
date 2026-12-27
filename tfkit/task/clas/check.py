"""Check local classification splits without creating a model or tokenizer."""
import argparse

from tfkit.utility.data_filereader import classification_mapping, classification_schema


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train', help='headerless CSV with text,label or text,label1///label2')
    parser.add_argument('--test', help='held-out CSV with the same target columns')
    args = parser.parse_args()
    try:
        count, tasks = classification_schema(args.train)
        print(f"Train: {count} rows")
        for task, labels in tasks.items():
            print(f"{task}: {len(labels)} labels")
        if args.test:
            count, held_out = classification_schema(args.test)
            classification_mapping(held_out, tasks, test_path=args.test)
            print(f"Test: {count} compatible rows")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
