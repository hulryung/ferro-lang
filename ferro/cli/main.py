"""CLI entry point for the Ferro compiler."""

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax

from ferro.compiler.codegen import generate_ir
from ferro.compiler.parser import parse
from ferro.compiler.semantic import type_check

console = Console()


@click.group(invoke_without_command=True)
@click.pass_context
@click.version_option(version="0.1.0", prog_name="ferroc")
def main(ctx: click.Context) -> None:
    """Ferro Compiler - A systems programming language."""
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


@main.command()
@click.argument("source", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output", type=click.Path(path_type=Path), help="Output file path")
@click.option("--emit-llvm", is_flag=True, help="Emit LLVM IR instead of executable")
@click.option("--emit-ast", is_flag=True, help="Print the AST and exit")
@click.option("--emit-tokens", is_flag=True, help="Print tokens and exit")
@click.option("-O", "--optimize", type=int, default=0, help="Optimization level (0-3)")
@click.option("-v", "--verbose", is_flag=True, help="Verbose output")
def compile(
    source: Path,
    output: Optional[Path],
    emit_llvm: bool,
    emit_ast: bool,
    emit_tokens: bool,
    optimize: int,
    verbose: bool,
) -> None:
    """Compile a Ferro source file."""
    try:
        source_code = source.read_text()
    except Exception as e:
        console.print(f"[red]Error reading file:[/red] {e}")
        sys.exit(1)

    # Emit tokens
    if emit_tokens:
        _emit_tokens(source_code, str(source))
        return

    # Parse
    if verbose:
        console.print(f"[blue]Parsing[/blue] {source}")

    ast, parse_errors = parse(source_code, str(source))

    if parse_errors:
        _print_errors("Parse errors", parse_errors)
        sys.exit(1)

    if ast is None:
        console.print("[red]Failed to parse source file[/red]")
        sys.exit(1)

    # Emit AST
    if emit_ast:
        _emit_ast(ast)
        return

    # Type check
    if verbose:
        console.print("[blue]Type checking[/blue]")

    symbol_table, type_errors = type_check(ast)

    if type_errors:
        _print_errors("Type errors", type_errors)
        sys.exit(1)

    # Generate LLVM IR
    if verbose:
        console.print("[blue]Generating LLVM IR[/blue]")

    module = generate_ir(ast, symbol_table, source.stem)

    # Determine output path
    if output is None:
        if emit_llvm:
            output = source.with_suffix(".ll")
        else:
            output = source.with_suffix("")

    if emit_llvm:
        output.write_text(str(module))
        console.print(f"[green]Wrote LLVM IR to[/green] {output}")
        return

    # Compile to native code
    if verbose:
        console.print("[blue]Compiling to native code[/blue]")

    _compile_to_native(str(module), output, optimize, verbose)

    console.print(f"[green]Compiled to[/green] {output}")


@main.command()
@click.argument("source", type=click.Path(exists=True, path_type=Path))
def check(source: Path) -> None:
    """Type check a Ferro source file without compiling."""
    try:
        source_code = source.read_text()
    except Exception as e:
        console.print(f"[red]Error reading file:[/red] {e}")
        sys.exit(1)

    # Parse
    ast, parse_errors = parse(source_code, str(source))

    if parse_errors:
        _print_errors("Parse errors", parse_errors)
        sys.exit(1)

    if ast is None:
        console.print("[red]Failed to parse source file[/red]")
        sys.exit(1)

    # Type check
    _, type_errors = type_check(ast)

    if type_errors:
        _print_errors("Type errors", type_errors)
        sys.exit(1)

    console.print("[green]✓[/green] No errors found")


@main.command()
@click.argument("source", type=click.Path(exists=True, path_type=Path))
@click.option("--args", "-a", multiple=True, help="Arguments to pass to the program")
def run(source: Path, args: tuple[str, ...]) -> None:
    """Compile and run a Ferro source file."""
    try:
        source_code = source.read_text()
    except Exception as e:
        console.print(f"[red]Error reading file:[/red] {e}")
        sys.exit(1)

    # Parse
    ast, parse_errors = parse(source_code, str(source))

    if parse_errors:
        _print_errors("Parse errors", parse_errors)
        sys.exit(1)

    if ast is None:
        console.print("[red]Failed to parse source file[/red]")
        sys.exit(1)

    # Type check
    symbol_table, type_errors = type_check(ast)

    if type_errors:
        _print_errors("Type errors", type_errors)
        sys.exit(1)

    # Generate LLVM IR
    module = generate_ir(ast, symbol_table, source.stem)

    # Compile and run
    with tempfile.TemporaryDirectory() as tmpdir:
        exe_path = Path(tmpdir) / "ferro_program"
        _compile_to_native(str(module), exe_path, optimize=0, verbose=False)

        # Run the program
        result = subprocess.run([str(exe_path), *args])
        sys.exit(result.returncode)


def _emit_tokens(source: str, filename: str) -> None:
    """Print tokens from source code."""
    from ferro.compiler.lexer import tokenize

    tokens, errors = tokenize(source, filename)

    if errors:
        _print_errors("Lexer errors", errors)
        return

    for tok in tokens:
        console.print(f"[cyan]{tok.type:20}[/cyan] {tok.value!r:20} line {tok.lineno}")


def _emit_ast(ast: object) -> None:
    """Print the AST."""
    import json
    from dataclasses import asdict, is_dataclass

    def serialize(obj: object) -> object:
        if is_dataclass(obj) and not isinstance(obj, type):
            d = asdict(obj)
            d["_type"] = type(obj).__name__
            return d
        elif isinstance(obj, list):
            return [serialize(item) for item in obj]
        elif isinstance(obj, tuple):
            return [serialize(item) for item in obj]
        elif isinstance(obj, dict):
            return {k: serialize(v) for k, v in obj.items()}
        else:
            return repr(obj)

    ast_json = json.dumps(serialize(ast), indent=2)
    syntax = Syntax(ast_json, "json", theme="monokai")
    console.print(syntax)


def _print_errors(title: str, errors: list[object]) -> None:
    """Print compilation errors."""
    console.print(Panel(f"[red]{title}[/red]", expand=False))
    for error in errors:
        if hasattr(error, "location") and error.location is not None:
            loc = error.location
            console.print(f"  [red]error[/red] at {loc}: {error.message}")
        else:
            console.print(f"  [red]error[/red]: {getattr(error, 'message', str(error))}")


def _compile_to_native(llvm_ir: str, output: Path, optimize: int, verbose: bool) -> None:
    """Compile LLVM IR to native code using clang."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".ll", delete=False) as f:
        f.write(llvm_ir)
        ll_path = f.name

    try:
        # Try clang first, then gcc
        for compiler in ["clang", "gcc"]:
            try:
                opt_flag = f"-O{optimize}" if optimize > 0 else ""
                cmd = [compiler, ll_path, "-o", str(output)]
                if opt_flag:
                    cmd.insert(1, opt_flag)

                if verbose:
                    console.print(f"[dim]Running: {' '.join(cmd)}[/dim]")

                result = subprocess.run(cmd, capture_output=True, text=True)

                if result.returncode == 0:
                    return

                if verbose:
                    console.print(f"[yellow]{compiler} failed:[/yellow] {result.stderr}")

            except FileNotFoundError:
                continue

        console.print("[red]Error:[/red] No suitable compiler found (tried clang, gcc)")
        console.print("Please install clang or gcc to compile to native code")
        sys.exit(1)

    finally:
        Path(ll_path).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
