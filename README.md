# Ferro

A systems programming language with Rust-like syntax, compiling to native code via LLVM.

## Features

- **Rust-like Syntax**: Familiar syntax for systems programmers
- **Static Typing**: Strong type system with type inference
- **LLVM Backend**: Compiles to efficient native code
- **Memory Safety**: Ownership system (planned for Phase 2+)

## Quick Start

```bash
# Install
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Compile and run
ferroc compile examples/hello_world.ferro -o hello
./hello
```

## Example

```ferro
fn add(a: i32, b: i32) -> i32 {
    return a + b;
}

fn main() -> i32 {
    let result = add(20, 22);
    return result - 42;  // returns 0
}
```

## CLI Commands

```bash
ferroc compile <file.ferro>           # Compile to executable
ferroc compile <file.ferro> --emit-llvm  # Emit LLVM IR
ferroc check <file.ferro>             # Type check only
ferroc run <file.ferro>               # Compile and run
```

## Supported Types

| Type | Description |
|------|-------------|
| `i8`, `i16`, `i32`, `i64` | Signed integers |
| `u8`, `u16`, `u32`, `u64` | Unsigned integers |
| `f32`, `f64` | Floating point |
| `bool` | Boolean |
| `[T; N]` | Fixed-size array |
| `&T`, `&mut T` | References |

## Project Structure

```
ferro/
├── ferro/
│   ├── compiler/
│   │   ├── lexer/      # Tokenization (PLY)
│   │   ├── parser/     # Parsing (PLY)
│   │   ├── ast/        # Abstract Syntax Tree
│   │   ├── semantic/   # Type checking
│   │   └── codegen/    # LLVM IR generation
│   └── cli/            # Command-line interface
├── tests/              # Test suite
└── examples/           # Example programs
```

## Development

```bash
# Run tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=ferro

# Type check
mypy ferro/

# Lint
ruff check ferro/
```

## Roadmap

- [x] **Phase 1**: Basic compiler (functions, variables, arithmetic, structs)
- [ ] **Phase 2**: Full type system, loops, methods
- [ ] **Phase 3**: Generics, traits, ownership system
- [ ] **Phase 4**: Standard library, optimizations

## Requirements

- Python 3.10+
- LLVM/Clang (for native compilation)

## License

MIT
