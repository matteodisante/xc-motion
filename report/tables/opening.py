"""Table: closed, in-between and open flights to study on each terrain. Writes the Italian table and its English
translation (_en).

Run from the repository folder: uv run python -m report.tables.opening
"""
from pathlib import Path

from report.numbers.clean import count
from report.numbers.opening import study_openings
from src.opening.opening import CLOSED, OPEN
from src.terrain.terrain import TERRAINS

HERE = Path(__file__).parent
WORDS = {"": ["terreno", "voli", "intermedi", "misto", "tutti"],  # Italian report
         "_en": ["terrain", "flights", "in between", "mixed", "all"]}  # English translation

flights = study_openings()
for lang, (terrain, number, between, mixed, every) in WORDS.items():
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             rf"{terrain} & {number} & closed ($\rho < {CLOSED}$) & {between} & open ($\rho > {OPEN}$) \\", r"\midrule"]
    for name in [*TERRAINS, "mixed", "all"]:
        here = flights if name == "all" else flights[flights["terrain"] == name]
        cells = [f"{count(int(n))} ({100 * n / len(here):.1f}\\%)"
                 for n in ((here["opening"] == o).sum() for o in ["closed", "between", "open"])]
        if name == "all":
            lines.append(r"\midrule")
        lines.append(" & ".join([{"mixed": mixed, "all": every}.get(name, name), count(len(here)), *cells]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (HERE / f"opening{lang}.tex").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
