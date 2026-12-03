"""Interactive console prompt primitives shared across CLI scripts."""

import math


class PromptCancelled(SystemExit):
    pass


class PromptBack(Exception):
    pass


def ask(prompt, default=None, *, allow_back=False):
    hint = f" [默认: {default}]" if default is not None else ""
    raw = input(f"{prompt}{hint}: ").strip()
    if raw.lower() in {"q", "quit", "exit", "退出"}:
        raise PromptCancelled("已退出。")
    if allow_back and raw.lower() == "b":
        raise PromptBack
    return str(default) if not raw and default is not None else raw


def number(prompt, default, cast=float, valid=lambda value: True, *, allow_back=False):
    while True:
        raw = ask(prompt, default, allow_back=allow_back)
        try:
            value = cast(raw)
            if math.isfinite(value) and valid(value):
                return value
        except (ValueError, OverflowError):
            pass
        print("输入不合法，请重新输入。")


def choice(prompt, choices, default=0, *, allow_back=False):
    print(prompt)
    for index, (_, label) in enumerate(choices, 1):
        print(f"  {index}. {label}" + ("（默认）" if index - 1 == default else ""))
    default_number = None if default is None else default + 1
    selected = number("请输入序号", default_number, int, lambda value: 1 <= value <= len(choices), allow_back=allow_back)
    return choices[selected - 1][0]
