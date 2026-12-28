#!/usr/bin/env python3
"""Check a skill folder with the same rules as the Mference app.

    python3 Scripts/check_skill.py <folder> [<folder> ...]

Exit code 0: every skill can be added. 1: at least one cannot. Needs Python 3.9
or later and nothing else. The rules are those of
App/Sources/MferenceAppCore/Skills; Scripts/tests/skill_cases.json tests both.
"""
import os
from pathlib import Path
import re
import stat
import sys
from typing import Dict, List, NamedTuple, Optional, Tuple
import urllib.parse

# The tools a skill can list, with what each does when the chat is on Ask
# first. `SkillFolderTests` fails when the app has another one.
TOOLS = {
    "web_search": "looks something up on the web",
    "open_page": "opens a web page",
    "search_files": "reads the folders chosen in Find",
    "find_events": "reads the calendar",
    "create_event": "changes the calendar, asks first",
    "edit_event": "changes the calendar, asks first",
    "delete_event": "deletes an event, always asks",
    "add_reminder": "adds a to-do, asks first",
    "create_note": "adds a note, asks first",
    "draft_mail": "prepares a mail and never sends it, asks first",
}

# The same for the mail tools, which a chat has only when Mference can read the
# person's mail. `OwnSkillsTests` compares them with the app's.
MAIL_TOOLS = {
    "find_mail": "searches the person's mail, asks first",
    "read_mail": "reads an email, asks first",
    "list_newsletters": "lists who sends the person newsletters, asks first",
    "unsubscribe": "asks senders to stop, always asks",
    "list_recurring_charges": "finds charges that come back, in the person's receipts, asks first",
    "check_leaks": "downloads a public list of breaches and compares it on this Mac, asks first",
}
KNOWN_TOOLS = {**TOOLS, **MAIL_TOOLS}

FILE_LIMIT = 200
ENTRY_LIMIT = 1_000
DEPTH_LIMIT = 20
BYTE_LIMIT = 5_000_000
SKILL_FILE_LIMIT = 100_000
TOKEN_LIMIT = 4_000

SPACE = " \t"
FENCE = re.compile(r"---[ \t]*\Z")
KEY = re.compile(r"([A-Za-z0-9_.-]+)[ \t]*:(?:[ \t](.*))?\Z")
NAME = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*\Z")
# [text](place), [text](<a place>), [text]: place and <file:place>. Only the
# opening is used up, so a link inside another one is found too. The app finds
# the same by hand (`SkillFolder.links`).
LINK = re.compile(r"\]\((?=\s*(?:<([^<>\n]*)>|((?!\[)(?:[^\s()]|\([^\s()]*\))+)))"
                  r"|(?m:^)[ ]{0,3}\[[^\]\n^][^\]\n]*\]:"
                  r"(?=[ \t]*(?:<([^<>\n]*)>|([^\s<\[]\S*)(?!\S))[ \t]*(?:[\"'(\n]|\Z))"
                  r"|<(?=([Ff][Ii][Ll][Ee]:[^<>\s]*)>)", re.ASCII)
# Lines that open and close a block of code, also inside a list or a quotation.
CODE_OPENS = re.compile(r"(?:[ \t>]|[-+*][ \t]|[0-9]{1,9}[.)][ \t])*(`{3,}(?=[^`]*\Z)|~{3,})")
CODE_CLOSES = re.compile(r"[ \t>]*(`{3,}|~{3,})[ \t\r]*\Z")
SCHEME = re.compile(r"([A-Za-z][A-Za-z0-9+.\-]*):")
# Characters nobody sees on the card but the model would read; more in a row of
# those that emoji and some scripts need than any of them takes; and those
# after a sign that never takes one ("1", "#" and "*" can become emoji).
HIDDEN = re.compile(
    "[\x00-\x08\x0b-\x1f\x7f-\x9f\u00ad\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b\u2028\u2029"
    "\u200e\u200f\u202a-\u202e\u2060-\u206f\u3164\ufeff\uffa0\ufff0-\ufffb\U0001bca0-\U0001bca3\U0001d173-\U0001d17a"
    "\U000e0000-\U000e0fff]"
    "|[\u034f\u200c\u200d\ufe00-\ufe0f]{3}"
    "|[A-Za-z][\u034f\u200c\u200d]"
    "|[\ufe00-\ufe0f]{2}"
    "|(?:\\A|[\t\n -\"$-)+-/:-~\u00c0-\u024f\u0370-\u0fff\u10a0-\u1fff])[\ufe00-\ufe0f]")


class Finding(NamedTuple):
    code: str
    message: str


class Field(NamedTuple):
    value: str
    lines: List[str]


class Skill(NamedTuple):
    """What the app would read from the folder."""
    name: str
    description: str
    license: Optional[str]
    compatibility: Optional[str]
    metadata: Dict[str, str]
    allowed_tools: Optional[List[str]]
    instructions: str

    @property
    def does(self) -> List[str]:
        return points(self.metadata.get("mference-does"))

    @property
    def never(self) -> List[str]:
        return points(self.metadata.get("mference-never"))


class Report(NamedTuple):
    skill: Optional[Skill]
    problems: List[Finding]
    notes: List[Finding]
    references: List[str]


# The top of SKILL.md: the small part of YAML that skills use.

def without_comment(text: str) -> str:
    if text.startswith("#"):
        return ""
    return re.split(r"[ \t]#", text, maxsplit=1)[0].strip(SPACE)


def split_names(text: str, spaces: bool) -> List[str]:
    """Splits at commas, and at spaces if `spaces`, outside quotes and parentheses."""
    parts, depth, quote = [""], 0, ""
    for character in text:
        if quote:
            quote = "" if character == quote else quote
        elif character in "\"'" and not parts[-1].strip(SPACE):
            quote = character
        elif depth == 0 and (character == "," or spaces and character.isspace()):
            parts.append("")
            continue
        elif character == "(":
            depth += 1
        elif character == ")":
            depth = max(0, depth - 1)
        parts[-1] += character
    return [part for part in parts if part.strip(SPACE)]


def is_tool_key(key: str) -> bool:
    """allowed-tools written in another way, or another limit that Mference would not keep."""
    return re.search(r"tools?(?:[-_.]|\Z)", key.lower()) is not None


def is_item(line: str) -> bool:
    return line == "-" or line.startswith("- ")


def indentation(line: str) -> int:
    return len(line) - len(line.lstrip(SPACE))


def pair(line: str) -> Optional[Tuple[str, str]]:
    match = KEY.match(line)
    return (match[1], (match[2] or "").strip(SPACE)) if match else None


def quoted(value: str) -> Optional[str]:
    quote, out, index = value[0], [], 1
    while index < len(value):
        character = value[index]
        index += 1
        if character == quote:
            if quote == "'" and value[index:index + 1] == "'":
                out.append("'")
                index += 1
                continue
            return "".join(out) if not without_comment(value[index:].strip(SPACE)) else None
        if quote == '"' and character == "\\":
            escaped = {"n": "\n", "t": "\t", '"': '"', "\\": "\\", "/": "/"}.get(value[index:index + 1])
            if escaped is None:
                return None
            out.append(escaped)
            index += 1
            continue
        out.append(character)
    return None


def block(lines: List[str], folded: bool) -> str:
    indent = next((indentation(line) for line in lines if line.strip(SPACE)), 0)
    texts = [line[min(indent, indentation(line)):] for line in lines]
    if not folded:
        return "\n".join(texts).strip("\n")
    parts: List[List[str]] = [[]]
    for text in texts:
        if text.strip(SPACE):
            parts[-1].append(text.strip(SPACE))
        elif parts[-1]:
            parts.append([])
    return "\n".join(" ".join(part) for part in parts if part)


def field_text(field: Field) -> Optional[str]:
    """A field as text; None when it is written another way."""
    value = field.value
    if value[:1] in ("|", ">"):
        if without_comment(value[1:]) not in ("", "-", "+"):
            return None
        return block(field.lines, value[0] == ">")
    lines = [line.strip(SPACE) for line in field.lines if line.strip(SPACE)]
    if value[:1] in ('"', "'"):
        return quoted(" ".join([value] + lines))
    if value and value[0] in "&*!{}[]%@`":
        return None
    first = next((line for line in lines if not line.startswith("#")), None)
    if not without_comment(value) and first is not None and (is_item(first) or pair(first)):
        return None
    return " ".join(part for part in map(without_comment, [value] + lines) if part)


def field_list(field: Field) -> Optional[List[str]]:
    """A field as a list; None when it is not one."""
    lines = [line.strip(SPACE) for line in field.lines]
    lines = [line for line in lines if line and not line.startswith("#")]
    if not without_comment(field.value):
        if not lines or not all(map(is_item, lines)):
            return None
        items = [line[1:].strip(SPACE) for line in lines]
    else:
        whole = without_comment(" ".join([field.value] + lines))
        if not (whole.startswith("[") and whole.endswith("]") and len(whole) > 1):
            return None
        inside = whole[1:-1]
        items = [item.strip(SPACE) for item in split_names(inside, spaces=False)]
    texts = [field_text(Field(item, [])) for item in items]
    return None if None in texts else [text for text in texts if text is not None]


def field_map(field: Field) -> Dict[str, str]:
    """The keys one level under a field whose values are text."""
    if without_comment(field.value):
        return {}
    entries: List[Tuple[str, Field]] = []
    indent = None
    for line in field.lines:
        text = line.strip(SPACE)
        if text.startswith("#"):
            continue
        depth = indentation(line)
        found = pair(text) if text and (indent is None or depth <= indent) else None
        if found:
            indent = depth
            entries.append((found[0], Field(found[1], [])))
        elif entries:
            entries[-1][1].lines.append(line)
    texts = {}
    for key, entry in entries:
        text, items = field_text(entry), field_list(entry)
        if text is not None:
            texts[key] = text
        elif items is not None:
            texts[key] = "\n".join(items)
    return texts


def frontmatter(lines: List[str]) -> Tuple[Dict[str, Field], List[Finding]]:
    fields: Dict[str, Field] = {}
    problems: List[Finding] = []

    def unreadable(line):
        problems.append(Finding("unreadableField",
                                f"The top of SKILL.md has a line that is not “field: value”: “{line[:60]}”."))

    # Read as no list, it would give the skill more tools than its author meant.
    misplaced = Finding("allowedTools", "The tools must stand on a line of their own that starts with “allowed-tools:”.")
    current = None
    for line in lines:
        if line[:1] in (" ", "\t") or is_item(line):
            nested = pair(line.strip(SPACE))
            if nested and re.sub(r"[-_.]", "", nested[0].lower()) == "allowedtools":
                problems.append(misplaced)
            if current is None:
                unreadable(line)
            else:
                fields[current].lines.append(line)
        elif not line or line.startswith("#"):
            if current is not None and not line:
                fields[current].lines.append(line)
        else:
            found = pair(line)
            if found:
                current = found[0]
                if is_tool_key(current) and current != "allowed-tools":
                    problems.append(misplaced)
                if current in fields:
                    problems.append(Finding("unreadableField", f"The top of SKILL.md has “{current}” twice."))
                fields[current] = Field(found[1], [])
            else:
                unreadable(line)
                current = None
    return fields, problems


# SKILL.md

def points(text: Optional[str]) -> List[str]:
    parts = [part.strip(SPACE) for part in re.split(r"[;\n]", text or "")]
    parts = [part[2:].strip(SPACE) if part.startswith("- ") else part for part in parts]
    return [part for part in parts if part]


def without_windows_marks(text: str) -> str:
    text = text.replace("\r\n", "\n")
    return text[1:] if text.startswith("\ufeff") else text


def read_document(data: bytes) -> Tuple[Optional[Skill], List[Finding]]:
    if len(data) > SKILL_FILE_LIMIT:
        return None, [Finding("tooLong", "SKILL.md is larger than 100 KB. Move details into files under references/.")]
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None, [Finding("notText", "SKILL.md is not plain text in UTF-8.")]
    text = without_windows_marks(text)
    hidden = HIDDEN.search(text)
    if hidden:
        line = text.count("\n", 0, hidden.end() - 1) + 1
        return None, [Finding("hiddenCharacters", f"Line {line} of SKILL.md has characters nobody can see. "
                              "They could hide instructions, so remove them.")]
    lines = text.split("\n")
    end = next((index for index, line in enumerate(lines) if index and FENCE.match(line)), None)
    if not FENCE.match(lines[0]) or end is None:
        return None, [Finding("noFrontmatter", "SKILL.md must start with a line “---”, then its name and "
                              "description, then another line “---”.")]
    fields, problems = frontmatter(lines[1:end])

    def text_of(key: str) -> Optional[str]:
        if key not in fields:
            return None
        value = field_text(fields[key])
        if value is None:
            problems.append(Finding("unreadableField", f"“{key}” must be text. Put it in quotes if it has "
                                    "special characters."))
        return value or None

    name, description = text_of("name") or "", text_of("description") or ""
    license_text, compatibility = text_of("license"), text_of("compatibility")
    if not NAME.match(name) or len(name) > 64:
        problems.append(Finding("name", "The name must be 1 to 64 lowercase letters (a to z), digits and "
                                "single hyphens, like “trip-packing”."))
    if not description or len(description) > 1_024:
        problems.append(Finding("description", "The description must say what the skill does and when to use "
                                "it, in at most 1,024 characters."))
    if compatibility and len(compatibility) > 500:
        problems.append(Finding("compatibility", "“compatibility” can be at most 500 characters."))
    allowed = None
    if "allowed-tools" in fields:
        allowed = field_list(fields["allowed-tools"])
        if allowed is None:
            written = field_text(fields["allowed-tools"])
            allowed = None if written is None else split_names(written, spaces=True)
        # "search_files (work)" is one narrowed tool, not all of search_files.
        if allowed is None or not all(re.match(r"[A-Za-z0-9_]", name) for name in allowed if name):
            allowed = None
            problems.append(Finding("allowedTools", "“allowed-tools” must be tool names with spaces between."))
        else:
            allowed = [name for name in dict.fromkeys(allowed) if name]
    instructions = "\n".join(lines[end + 1:]).strip()
    tokens = (len(instructions) * 2 + 6) // 7
    if not instructions:
        problems.append(Finding("noInstructions", "There are no instructions below the second “---”."))
    elif tokens > TOKEN_LIMIT:
        problems.append(Finding("tooLong", f"The instructions are about {tokens:,} tokens long. The limit is "
                                "4,000. Move details into files under references/."))
    if problems:
        return None, problems[:20]
    metadata = field_map(fields["metadata"]) if "metadata" in fields else {}
    return Skill(name, description, license_text, compatibility, metadata, allowed, instructions), []


# The folder

def read_files(root: Path) -> Tuple[Dict[str, bytes], List[Finding]]:
    """Every file but those whose name starts with "."; links are read as the file they point to."""
    root = root.resolve()
    files: Dict[str, bytes] = {}
    problems: List[Finding] = []
    room, entries = BYTE_LIMIT, 0

    def unreadable(path: str):
        problems.append(Finding("notText", f"“{path}” can't be read."))

    def walk(folder: str) -> bool:
        nonlocal room, entries
        try:
            names = sorted(os.listdir(root / folder))
        except OSError as error:
            if folder:
                unreadable(folder)
            elif isinstance(error, PermissionError):
                problems.append(Finding("notText", "This folder can't be read."))
            return True
        for name in names:
            if name.startswith("."):
                continue
            entries += 1
            if entries > ENTRY_LIMIT:
                problems.append(Finding("tooManyFiles", "The folder has more than 1,000 files and folders."))
                return False
            if HIDDEN.search(name) or "\n" in name or "\t" in name:
                # Not printed, and nothing of it is read.
                place = f"“{folder}”" if folder else "the skill's folder"
                problems.append(Finding("hiddenCharacters", f"A name in {place} has characters nobody can see. "
                                        "Rename it."))
                continue
            path = f"{folder}/{name}" if folder else name
            place = root / path
            try:
                is_link = place.is_symlink()
                place = Path(os.path.realpath(place)) if is_link else place
                mode = place.stat().st_mode if not is_link or place.exists() else 0
            except OSError:
                unreadable(path)
                continue
            if is_link:
                if not stat.S_ISREG(mode) or root not in place.parents:
                    problems.append(Finding("linkLeavesFolder", f"“{path}” is a link to something that is not a "
                                            "file in the skill's folder. Put the file itself there."))
                    continue
            if stat.S_ISDIR(mode):
                if path.count("/") >= DEPTH_LIMIT:
                    problems.append(Finding("tooManyFiles", "The folder has more than 20 folders inside each other."))
                    return False
                if not walk(path):
                    return False
            elif stat.S_ISREG(mode):
                if len(files) >= FILE_LIMIT:
                    problems.append(Finding("tooManyFiles", "The folder has more than 200 files."))
                    return False
                try:
                    with place.open("rb") as handle:
                        data = handle.read(room + 1)
                except OSError:
                    unreadable(path)
                    continue
                if len(data) > room:
                    problems.append(Finding("tooLarge", "The folder is larger than 5 MB."))
                    return False
                room -= len(data)
                files[path] = data
        return True

    walk("")
    return files, problems


def link_path(link: str, file: str = "SKILL.md") -> Optional[str]:
    """The path a link in `file` names inside the skill's folder; None when it leaves it."""
    path = bare = re.split(r"[#?]", link, maxsplit=1)[0]
    if not re.search(r"%(?![0-9A-Fa-f]{2})", bare):
        try:
            path = urllib.parse.unquote(bare, errors="strict")
        except UnicodeDecodeError:
            pass
    if path.startswith(("/", "~")) or path.lower().startswith("file:"):
        return None
    parts = file.split("/")[:-1]
    for part in path.replace("\\", "/").split("/"):
        if part in ("", "."):
            continue
        if part != "..":
            parts.append(part)
        elif parts:
            parts.pop()
        else:
            return None
    return "/".join(parts)


def short(link: str) -> str:
    """Enough of a link to find it again."""
    return link if len(link) <= 100 else link[:100] + "…"


def without_code_in(line: str) -> str:
    """`Code` as a row of backticks. Not if one backtick is left over: code that
    goes on in the next line would turn what is code and what is not around."""
    runs = list(re.finditer(r"(?<!\\)(\\*)(`+)", line))
    parts, end, index = [], 0, 0
    while index < len(runs):
        start, size = runs[index].start(2), len(runs[index][2])
        if len(runs[index][1]) % 2:  # \` is only a sign.
            start, size = start + 1, size - 1
        if size:
            index = next((n for n in range(index + 1, len(runs)) if len(runs[n][2]) == size), -1)
            if index < 0:
                return line
            parts += [line[end:start], "`" * (runs[index].end() - start)]
            end = runs[index].end()
        index += 1
    return "".join(parts) + line[end:]


def without_code(text: str) -> str:
    """Code as a row of backticks: what a skill only shows is no link."""
    if "`" not in text and "~~~" not in text:
        return text
    lines, fence = text.split("\n"), ""
    for number, line in enumerate(lines):
        if fence:
            closes = CODE_CLOSES.match(line)
            fence = "" if closes and closes[1].startswith(fence) else fence
            lines[number] = "`" * len(line)
        elif opens := CODE_OPENS.match(line):
            fence = opens[1]
            lines[number] = "`" * len(line)
        elif "`" in line:
            lines[number] = without_code_in(line)
    return "\n".join(lines)


def links(text: str) -> List[str]:
    found = []
    for match in LINK.finditer(without_code(text)):
        # Code inside a place is part of the place.
        target = text[slice(*match.span(match.lastindex))]
        scheme = SCHEME.match(target)
        if target and not target.startswith("#") and (scheme is None or scheme[1].lower() == "file"):
            found.append(target)
    return found


def check(folder) -> Report:
    """Everything the app would say about the skill in `folder`."""
    root = Path(folder)
    files, problems = read_files(root)
    references = sorted(path for path in files if path.startswith("references/"))
    if "SKILL.md" not in files:
        return Report(None, problems[:20] or [Finding("noSkillFile", "There is no file named SKILL.md in this folder.")],
                      [], references)
    skill, faults = read_document(files["SKILL.md"])
    problems += faults
    # The card shows only the instructions, so nobody would see it there
    # either. What is not text the model cannot read.
    for path in references:
        try:
            text = without_windows_marks(files[path].decode("utf-8"))
        except UnicodeDecodeError:
            continue
        hidden = HIDDEN.search(text)
        if hidden:
            line = text.count("\n", 0, hidden.end() - 1) + 1
            problems.append(Finding("hiddenCharacters", f"Line {line} of “{path}” has characters nobody can see. "
                                    "They could hide instructions, so remove them."))
        outside = next((link for link in links(text) if link_path(link, path) is None), None) \
            if path.lower().endswith((".md", ".markdown")) else None
        if outside is not None:
            problems.append(Finding("linkLeavesFolder", f"“{path}” links to “{short(outside)}”, which is outside the "
                                    "skill's folder."))
    notes: List[Finding] = []
    if skill:
        for target in links(skill.instructions):
            path = link_path(target)
            if path is None:
                problems.append(Finding("linkLeavesFolder", f"The instructions link to “{short(target)}”, which is "
                                        "outside the skill's folder."))
            elif not path.startswith("references/") or path not in files:
                notes.append(Finding("unreadableLink", f"The instructions link to “{short(target)}”, which Mference "
                                     "can't read. Only files under references/ can be read."))
        notes = notes[:20]
        if skill.name != Path(os.path.abspath(root)).name:
            notes.append(Finding("folderName", f"The folder should have the skill's name, “{skill.name}”."))
        if any(path.startswith("scripts/") for path in files):
            notes.append(Finding("scripts", "Includes scripts. Mference doesn't run them."))
    return Report(None if problems else skill, problems[:20], notes, references)


def one_line(name: str) -> str:
    """A name the skill's author wrote, short and without line breaks."""
    name = " ".join(name.split())
    return name if len(name) <= 60 else name[:59] + "…"


def describe(folder) -> bool:
    """Prints what the app would say. True when the skill can be turned on."""
    report = check(folder)
    skill, problems = report.skill, list(report.problems)
    unknown: List[str] = []
    if skill and skill.allowed_tools:
        unknown = [tool for tool in skill.allowed_tools if tool not in KNOWN_TOOLS]
        if len(unknown) == len(skill.allowed_tools):
            problems.append(Finding("noKnownTool", "Mference has none of the tools it asks for: "
                                    + ", ".join(map(one_line, unknown)) + ". If a connection has them, the skill works only for "
                                    "people who have that connection."))
    print(HIDDEN.sub("?", str(folder)) + ": " + ("cannot be used" if problems else "ready to add"))
    for finding in problems:
        print(f"  Problem: {finding.message}")
    if skill and not problems:
        if skill.allowed_tools is None:
            print("  Tools: no allowed-tools line, so only tools that look and never change anything")
        elif not skill.allowed_tools:
            print("  Tools: none")
        for tool in skill.allowed_tools or []:
            if tool in KNOWN_TOOLS:
                print(f"  Tool: {tool} ({KNOWN_TOOLS[tool]})")
        for tool in map(one_line, unknown):
            print(f"  Note: “{tool}” is not one of Mference's own tools. A connection's tool works only for "
                  "people who have that connection.")
    for finding in report.notes:
        print(f"  Note: {finding.message}")
    return not problems


def main(arguments: List[str]) -> int:
    if not arguments or any(argument.startswith("-") for argument in arguments):
        print(__doc__.strip(), file=sys.stderr)
        return 2
    return 0 if all([describe(folder) for folder in arguments]) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
