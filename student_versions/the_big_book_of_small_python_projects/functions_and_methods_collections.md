### Built in (no import)

| Name | Project | Works on | What it does |
|---|---|---|---|
| `.isdecimal()` | 1 | str | Checks that all characters are decimal digits |
| `.isalpha()` | 54 | str, bytes | Checks that all characters are letters |
| `.istitle()` | 54 | str, bytes | Checks for Title Case |
| `.startswith()` / `.endswith()` | 6 / 23 | str, bytes | Tests how text begins or ends |
| `.find()` | 7 | str, bytes | Gives the position of the first match, or `-1` |
| `.index()` | 38 | str, bytes, list, tuple, range | Gives the position of the first match, or raises an error |
| `.center()` / `.ljust()` / `.rjust()` | 41 / — / 49 | str, bytes | Pads to a width, aligning center, left or right |
| `.zfill()` | 64 | str, bytes | Pads with leading zeros |
| `.splitlines()` | 3 | str, bytes | Splits text into a list of lines |
| `.pop()` | 4 | list, dict, set | Removes an item and returns it |
| `.keys()` | 38 | dict | Gives a view of the keys |
| `hex()` | 52 | integers | Converts to a base-16 string |
| `bin()` | 52 | integers | Converts to a base-2 string |

### Standard library (import needed)

| Name | Project | Import | What it does |
|---|---|---|---|
| `time.sleep(n)` | 15 | `time` | Pauses for `n` seconds |
| `datetime.date(y, m, d)` | 2 | `datetime` | Creates a calendar date |
| `datetime.timedelta()` | 2 | `datetime` | Represents a duration, for date arithmetic |
| `.weekday()` | 8 | `datetime` | Gives a date's day of the week (Monday is 0) |
| `random.shuffle(x)` | 2 | `random` | Reorders a list in place |
| `random.choice(x)` | 11 | `random` | Picks one random item |
| `shutil.get_terminal_size()` | 20 | `shutil` | Gets the terminal's width and height |
| `sys.stdout.flush()` | 3 | `sys` | Forces buffered output to appear now |

### Similar, but watch the difference

| Pair | Project | Difference |
|---|---|---|
| `.find()` vs `.index()` | 7 / 38 | A missing item gives `-1` vs `ValueError`, and lists and tuples only have `.index()` |
| `.zfill(3)` vs `.rjust(3, "0")` | 64 / 49 | Same for `"7"`, but `"-7"` becomes `"-07"` vs `"0-7"` |
| `.pop(i)` vs `del x[i]` | 4 | Only `.pop()` hands back the removed value |
| `random.shuffle(x)` vs `random.sample(x, len(x))` | 2 | `shuffle` changes `x`, while `sample` returns a new list |
| `.splitlines()` vs `.split("\n")` | 3 | With a trailing newline, `split` adds an empty string at the end |
| `.isdecimal()` vs `.isdigit()` | 1 | `"²"` passes only `.isdigit()`, yet `int("²")` fails |
| `.weekday()` vs `.isoweekday()` | 8 | Monday is 0 vs 1 |
| `shutil.get_terminal_size()` vs `os.get_terminal_size()` | 20 | With no terminal, `shutil` falls back to a default size, while `os` raises an error |

### Modules imported

| Module | Project | What it's for | In your list |
|---|---|---|---|
| `shutil` | 20 | High-level file and folder operations ("shell utilities") | `shutil.get_terminal_size()` |
| `sys` | — | Access to the Python interpreter and its environment | `sys.stdout.flush()` (project 3) |

### Other common uses

| Module | Name | What it does |
|---|---|---|
| `shutil` | `shutil.copy(src, dst)` | Copies a file |
| `shutil` | `shutil.copytree(src, dst)` | Copies a folder and everything in it |
| `shutil` | `shutil.move(src, dst)` | Moves or renames a file or folder |
| `shutil` | `shutil.rmtree(path)` | Permanently deletes a folder and its contents |
| `shutil` | `shutil.make_archive()` | Creates a zip or tar archive |
| `shutil` | `shutil.which("git")` | Finds where a program is installed |
| `sys` | `sys.argv` | Lists the command-line arguments given to the script |
| `sys` | `sys.exit()` | Stops the program |
| `sys` | `sys.path` | Lists the places Python searches for imports |
| `sys` | `sys.version` | Shows the Python version |
| `sys` | `sys.platform` | Identifies the operating system |
| `sys` | `sys.stdin` / `sys.stdout` / `sys.stderr` | Handles input, output and error streams |