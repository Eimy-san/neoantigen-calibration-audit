"""Replace \\multirow{n}{*}{text} with plain text.

The local multirow stub does not implement the standard optional argument, so
the standard syntax prints a literal '*'. The visual result is identical when
the label is placed in the first row and the following cells are left blank.
"""

import re
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
FILES = list((ROOT / "revised").glob("*.tex")) + list((ROOT / "revised" / "sections").glob("*.tex"))


def strip(text):
    return re.sub(r"\\multirow\{\d+\}\{\*\}\{([^{}]*)\}", r"\1", text)


def main():
    for p in FILES:
        s = p.read_text()
        t = strip(s)
        if t != s:
            p.write_text(t)
            print("stripped", p.name)


if __name__ == "__main__":
    main()
