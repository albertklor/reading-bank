import argparse
import json
from pathlib import Path

from datasets import Dataset, DatasetDict, Features, Sequence, Value
from rich.console import Console
from rich.progress import (
    Progress,
    BarColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

console = Console()


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                yield json.loads(line)


def count_jsonl(path: Path) -> int:
    with path.open("r", encoding="utf-8") as file:
        return sum(1 for line in file if line.strip())


def process_split(split_directory: Path, split_name: str) -> Dataset:
    console.print(f"[bold cyan][{split_name}][/bold cyan] start")

    features = Features(
        {
            "file_name": Value("string"),
            "page_number": Value("int32"),
            "bounding_boxes": Sequence(Sequence(Value("int32"))),
            "text": Sequence(Value("string")),
            "reading_order_indices": Sequence(Value("int32")),
        }
    )

    examples = []

    for model_id in [1, 2, 3, 4, 6, 7]: # m5 is not present
        text_path = split_directory / f"dataset-{split_name}-s2s-text-m{model_id}.json"
        layout_path = split_directory / f"dataset-{split_name}-s2s-layout-m{model_id}.json"

        total_pages = count_jsonl(text_path)
        console.print(f"[{split_name}] m{model_id}: {total_pages} pages")

        text_iterator = read_jsonl(text_path)
        layout_iterator = read_jsonl(layout_path)

        with Progress(
            TextColumn("{task.description}"),
            BarColumn(bar_width=None),
            TextColumn("{task.percentage:>3.0f}%"),
            TextColumn("•"),
            TimeElapsedColumn(),
            TextColumn("• ETA"),
            TimeRemainingColumn(),
            transient=True,
            console=console,
        ) as progress:
            task_id = progress.add_task(
                f"{split_name} m{model_id}", total=total_pages
            )

            for text_record in text_iterator:
                layout_record = next(layout_iterator)

                source_words = text_record["src"].split()
                source_bounding_boxes = layout_record["src"]
                target_index = text_record["tgt_index"]

                n = len(target_index)
                assert len(source_words) == len(source_bounding_boxes) == n

                # reorder both words and boxes into reading order
                word_reading_order = [None] * n
                boxes_reading_order = [None] * n
                for target_position, source_index in enumerate(target_index):
                    word_reading_order[target_position] = source_words[source_index]
                    boxes_reading_order[target_position] = source_bounding_boxes[source_index]

                examples.append(
                    {
                        "file_name": text_record["filename"],
                        "page_number": int(text_record["page_idx"]),
                        "bounding_boxes": boxes_reading_order,
                        "text": word_reading_order,
                        "reading_order_indices": list(range(n)), 
                    }
                )

                progress.update(task_id, advance=1)

    console.print(f"[bold cyan][{split_name}][/bold cyan] done. pages={len(examples)}")
    return Dataset.from_list(examples, features=features)
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_directory", type=str, required=True, help="Path to ReadingBank directory")
    parser.add_argument("--hub_repo", type=str, required=True, help="Hub repo, e.g. username/readingbank",)
    parser.add_argument("--hf_token", type=str, required=True, help="Hugging Face auth token")
    args = parser.parse_args()

    console.print("[bold green][convert][/bold green] processing splits: train, dev, test")
    dataset_directory = Path(args.dataset_directory)
    dataset_train = process_split(dataset_directory / "train", "train")
    dataset_dev = process_split(dataset_directory / "dev", "dev")
    dataset_test = process_split(dataset_directory / "test", "test")

    dataset_dict = DatasetDict({"train": dataset_train, "dev": dataset_dev, "test": dataset_test})

    console.print(f"[bold magenta][hub][/bold magenta] pushing to {args.hub_repo}")
    dataset_dict.push_to_hub(args.hub_repo, token=args.hf_token)
    console.print(f"[bold magenta][hub][/bold magenta] push complete")
