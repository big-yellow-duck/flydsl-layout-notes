"""Embed BF16 matmul CSV presets into standalone lesson scripts."""

import argparse
import ast
import csv
import re
from pathlib import Path

LESSONS = Path(__file__).resolve().parents[1] / "lessons/01-gpu-programming/13-matmul"
BEGIN = "# BEGIN GENERATED MATMUL CONFIGS"
END = "# END GENERATED MATMUL CONFIGS"
SHAPE_FIELDS = ("m", "n", "k")


def config_fields(source):
    for node in ast.parse(source).body:
        if isinstance(node, ast.ClassDef) and node.name == "Config":
            return {
                field.target.id: ast.literal_eval(field.value)
                for field in node.body
                if isinstance(field, ast.AnnAssign)
            }
    return None


def parse_value(value, default):
    if type(default) is bool:
        return {"true": True, "false": False}[value.lower()]
    if type(default) is int:
        return int(value)
    if type(default) is str:
        return value
    raise TypeError(f"Unsupported Config default {default!r}")


def read_configs(path, fields):
    configs = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = (*SHAPE_FIELDS, *fields)
        if tuple(next(reader, ())) != header:
            raise ValueError(f"{path}: expected CSV header {','.join(header)}")
        for row in reader:
            location = f"{path}:{reader.line_num}"
            if len(row) != len(header):
                raise ValueError(f"{location}: expected {len(header)} columns")
            try:
                shape = tuple(int(value) for value in row[:3])
            except ValueError as error:
                raise ValueError(f"{location}: expected integer M,N,K") from error
            if min(shape) <= 0 or shape in configs:
                raise ValueError(f"{location}: invalid or duplicate shape {shape}")
            values = {}
            for (name, default), value in zip(fields.items(), row[3:], strict=True):
                try:
                    values[name] = parse_value(value, default)
                except (KeyError, ValueError) as error:
                    raise ValueError(
                        f"{location}: invalid {name} value {value!r}"
                    ) from error
            configs[shape] = values
    return configs


def render_rows(configs, fields, indent):
    for shape, config in configs.items():
        prefix = f"{indent}{shape}: Config("
        args = [
            f"{name}={value!r}"
            for name, value in config.items()
            if value != fields[name]
        ]
        line = prefix + ", ".join(args) + "),"
        if len(line) <= 88:
            yield line
        else:
            yield prefix
            yield from (f"{indent}    {arg}," for arg in args)
            yield f"{indent}),"


def render_configs(folder, fields):
    defaults = read_configs(folder / "default.csv", fields)
    lines = [
        BEGIN,
        "# Edit configs/*.csv, then run tools/sync_matmul_configs.py.",
        "CONFIGS_BY_SHAPE = {",
        *render_rows(defaults, fields, "    "),
        "}",
    ]
    paths = sorted(folder.glob("*_config.csv"))
    if paths:
        lines.append("CONFIGS_BY_ARCH = {")
        for path in paths:
            arch = path.name.removesuffix("_config.csv")
            if re.fullmatch(r"gfx[0-9a-f]+", arch) is None:
                raise ValueError(f"{path}: expected <gfx>_config.csv")
            lines.append(f"    {arch!r}: {{")
            lines.extend(render_rows(read_configs(path, fields), fields, "        "))
            lines.append("    },")
        lines.append("}")
    else:
        lines.append("CONFIGS_BY_ARCH = {}")
    return "\n".join((*lines, END))


def replace_block(path, source, block):
    if source.count(BEGIN) != 1 or source.count(END) != 1:
        raise ValueError(f"{path}: expected one generated config block")
    before, _, rest = source.partition(BEGIN)
    _, separator, after = rest.partition(END)
    if not separator:
        raise ValueError(f"{path}: generated config markers are out of order")
    return before + block + after


def sync_configs(*, check=False):
    pending = {}
    for solution in sorted(LESSONS.glob("*/solution.py")):
        source = solution.read_text(encoding="utf-8")
        fields = config_fields(source)
        if fields is None:
            continue
        practice = solution.with_name("practice.py")
        starter = practice.read_text(encoding="utf-8")
        if fields != config_fields(starter):
            raise ValueError(f"{practice}: Config fields differ from the solution")
        block = render_configs(solution.parent / "configs", fields)
        for path, original in ((solution, source), (practice, starter)):
            updated = replace_block(path, original, block)
            if updated != original:
                pending[path] = updated
    if check and pending:
        print("Stale config tables. Run tools/sync_matmul_configs.py.")
        for path in pending:
            print(path.relative_to(LESSONS))
        raise SystemExit(1)
    for path, source in pending.items():
        path.write_text(source, encoding="utf-8")
    return len(pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Fail if generated blocks are stale"
    )
    args = parser.parse_args()
    updated = sync_configs(check=args.check)
    print(f"Matmul config tables are in sync ({updated} scripts updated).")


if __name__ == "__main__":
    main()
