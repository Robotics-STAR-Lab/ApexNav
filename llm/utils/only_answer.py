import ast
import re
from typing import Any, List, Optional

def _parse_item(item: str) -> Any:
    """Parse one answer item without evaluating arbitrary Python code."""
    item = item.strip()
    if not item:
        return None

    # Preserve quoted strings and parse numeric values through the safe literal
    # parser.  LLM output commonly omits quotes around object names, so those
    # are treated as plain strings.
    if item[0:1] in {"'", '"'} and item[-1:] == item[0]:
        try:
            return ast.literal_eval(item)
        except (SyntaxError, ValueError):
            return item[1:-1]

    if re.fullmatch(r"-?(?:\d+\.\d*|\d*\.\d+|\d+)", item):
        try:
            return float(item) if "." in item else int(item)
        except ValueError:
            pass
    return item


def only_answer(response: str) -> Optional[List[Any]]:
    """
    Extract and parse answer list from LLM response
    
    This function searches for answers in the format "Answer: [item1, item2, ...]"
    and converts them to Python lists, automatically adding quotes to string elements.
    
    Args:
        response (str): LLM response text containing answer
        
    Returns:
        list: Parsed answer list, or None if parsing fails
    """
    if not isinstance(response, str):
        return None

    match = re.search(r"Answer:\s*(\[[^\]]*\])", response, flags=re.IGNORECASE)
    if match:
        list_str = match.group(1)
        try:
            parsed = ast.literal_eval(list_str)
            if isinstance(parsed, list):
                return parsed
        except (SyntaxError, ValueError):
            # Fall back to the deliberately limited item parser for common
            # unquoted labels such as ``[chair, dining table, 0.5, kitchen]``.
            content = list_str[1:-1].strip()
            if not content:
                return []
            return [_parse_item(item) for item in content.split(",")]
    return None
