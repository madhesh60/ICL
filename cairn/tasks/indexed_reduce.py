"""Lower a recognized Qwen-generated value/index reduction to a bounded Triton tile."""

import ast
from pathlib import Path

from cairn.tasks.kernel import WrapperSignature


def repaired_indexed_reduction(code: str, signature: WrapperSignature) -> str | None:
    # This pass only knows the scalar index and the (value, index) interfaces.
    # Require the corresponding operation in a generated, launched Triton kernel.
    wrapper = signature.full_name
    if wrapper not in {"argmax", "max"}:
        return None
    names = tuple(p.name for p in signature.params)
    expected = ("input", "dim", "keepdim") + (("out",) if wrapper == "max" else ())
    if names != expected:
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    host = functions.get(wrapper)
    if host is None:
        return None
    launched = {
        n.func.value.id
        for n in ast.walk(host)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Subscript)
        and isinstance(n.func.value, ast.Name)
    }
    for name in launched & functions.keys():
        fn = functions[name]
        if not any(ast.unparse(d) == "triton.jit" for d in fn.decorator_list):
            continue
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.Call)
                and ast.unparse(node.func) == "tl.max"
                and any(
                    k.arg == "return_indices"
                    and isinstance(k.value, ast.Constant)
                    and k.value.value is True
                    for k in node.keywords
                )
            ):
                source = (
                    Path(__file__).with_name("_indexed_max_kernel.py").read_text(encoding="utf-8")
                )
                template = ast.parse(source)
                other = "max" if wrapper == "argmax" else "argmax"
                template.body = [
                    item
                    for item in template.body
                    if not (isinstance(item, ast.FunctionDef) and item.name == other)
                ]
                return ast.unparse(template) + "\n"
    return None
