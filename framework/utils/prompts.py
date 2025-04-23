# framework/utils/prompts.py
from pathlib import Path
from typing import NamedTuple, List


class Prompt(NamedTuple):
    category: str
    text: str


class PromptCollection:
    def __init__(self):
        self.prompts: list[Prompt] = []
        self.categories: list[str] = []

    def add_prompt(self, category: str, text: str) -> None:
        self.prompts.append(Prompt(category, text))
        if category not in self.categories:
            self.categories.append(category)

    def get_prompts(self, categories: list[str] | None = None) -> list[Prompt]:
        """Get prompts, optionally filtered by categories."""
        if categories is None:
            return self.prompts
        return [p for p in self.prompts if p.category in categories]

    def get_categories(self) -> list[str]:
        return self.categories


def load_prompts(file_path: str | Path) -> PromptCollection:
    """
    Load categorized prompts from a text file.

    Format:
    Category1
    prompt1
    prompt2

    Category2
    prompt3
    prompt4

    Categories are single lines that follow blank lines (or start of file).
    All other non-blank lines are prompts belonging to the current category.
    """
    # Convert string path to Path if needed
    path = Path(file_path) if isinstance(file_path, str) else file_path

    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")

    prompts = PromptCollection()
    current_category = None
    previous_line_blank = True  # Consider start of file as after a blank line

    with open(path, 'r', encoding='utf-8') as file:
        for line in file:
            line = line.strip()

            if not line:  # Blank line
                previous_line_blank = True
                continue

            if previous_line_blank:  # Line after blank is a category
                current_category = line
                previous_line_blank = False
            else:  # All other non-blank lines are prompts
                if current_category:  # Should always be true after first category
                    prompts.add_prompt(current_category, line)
                previous_line_blank = False

    return prompts
