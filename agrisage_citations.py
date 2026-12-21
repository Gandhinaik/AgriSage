from typing import Iterable


def format_sources(sources: Iterable[dict]) -> str:
    lines = []
    for source in sources:
        lines.append(
            f"{source.get('source', 'Unknown')} (page {source.get('page', 'Unknown')})"
        )
    return "\n".join(lines)
