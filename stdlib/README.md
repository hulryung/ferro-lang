# Ferro Standard Library

The Ferro standard library provides essential types and functions for Ferro programs.

## Modules

### `alloc` - Memory Allocation

Low-level memory allocation primitives.

```ferro
use alloc::{alloc, realloc, free, memcpy, memset, panic};
```

- `alloc(size: i64) -> *i8` - Allocate memory
- `realloc(ptr: *i8, new_size: i64) -> *i8` - Reallocate memory
- `free(ptr: *i8)` - Free memory
- `memcpy(dest: *i8, src: *i8, size: i64)` - Copy memory
- `memset(dest: *i8, value: i8, size: i64)` - Set memory
- `panic(msg: *i8, len: i64)` - Abort with message

### `collections` - Data Structures

Common collection types.

#### `Vec<T>` - Growable Array

```ferro
use collections::Vec;

fn main() {
    let mut v = Vec::new();
    v.push(1);
    v.push(2);
    v.push(3);

    let len = v.len();  // 3
    let first = v.get(0);  // &1

    v.pop();  // removes 3
}
```

Methods:
- `Vec::new() -> Vec<T>` - Create empty Vec
- `Vec::with_capacity(n: i64) -> Vec<T>` - Create Vec with capacity
- `len(&self) -> i64` - Get length
- `is_empty(&self) -> bool` - Check if empty
- `capacity(&self) -> i64` - Get capacity
- `push(&mut self, value: T)` - Add element
- `pop(&mut self) -> T` - Remove last element
- `get(&self, index: i64) -> &T` - Get element
- `get_mut(&mut self, index: i64) -> &mut T` - Get mutable element
- `set(&mut self, index: i64, value: T)` - Set element
- `clear(&mut self)` - Remove all elements
- `reserve(&mut self, additional: i64)` - Reserve capacity

#### `HashMap<K, V>` - Hash Map

```ferro
use collections::HashMap;

fn main() {
    let mut map = HashMap::new();
    map.insert(1, "one");
    map.insert(2, "two");

    if map.contains_key(&1) {
        let value = map.get(&1);
    }

    map.remove(&1);
}
```

Methods:
- `HashMap::new() -> HashMap<K, V>` - Create empty map
- `HashMap::with_capacity(n: i64) -> HashMap<K, V>` - Create with capacity
- `len(&self) -> i64` - Get number of entries
- `is_empty(&self) -> bool` - Check if empty
- `insert(&mut self, key: K, value: V) -> bool` - Insert entry
- `get(&self, key: &K) -> *V` - Get value pointer
- `contains_key(&self, key: &K) -> bool` - Check if key exists
- `remove(&mut self, key: &K) -> bool` - Remove entry
- `clear(&mut self)` - Remove all entries

### `string` - String Type

UTF-8 encoded string type.

```ferro
use string::String;

fn main() {
    let mut s = String::new();
    s.push_char('H');
    s.push_char('i');

    let len = s.len();  // 2
}
```

Methods:
- `String::new() -> String` - Create empty string
- `String::with_capacity(n: i64) -> String` - Create with capacity
- `String::from_bytes(bytes: *i8, len: i64) -> String` - Create from bytes
- `len(&self) -> i64` - Get byte length
- `is_empty(&self) -> bool` - Check if empty
- `as_ptr(&self) -> *i8` - Get pointer to data
- `push_byte(&mut self, b: i8)` - Append byte
- `push_char(&mut self, c: char)` - Append character
- `push_str(&mut self, other: &String)` - Append string
- `clear(&mut self)` - Clear string
- `cmp(&self, other: &String) -> i32` - Compare strings
- `eq(&self, other: &String) -> bool` - Check equality
- `byte_at(&self, index: i64) -> i8` - Get byte at index

### `io` - Input/Output

File and console I/O operations.

```ferro
use io::{File, print, println, print_i64};

fn main() {
    // Console output
    let mut s = String::from_bytes("Hello, World!", 13);
    println(&s);

    print_i64(42);

    // File I/O
    let file = File::open_read(&path);
    if file.is_open() {
        let size = file.size();
        let buffer = alloc(size);
        file.read(buffer, size);
        file.close();
    }
}
```

File operations:
- `File::open(path: &String, mode: i32) -> File` - Open file
- `File::open_read(path: &String) -> File` - Open for reading
- `File::open_write(path: &String) -> File` - Open for writing
- `File::open_append(path: &String) -> File` - Open for appending
- `is_open(&self) -> bool` - Check if open
- `close(&mut self)` - Close file
- `read(&self, buffer: *i8, size: i64) -> i64` - Read bytes
- `write(&self, buffer: *i8, size: i64) -> i64` - Write bytes
- `write_str(&self, s: &String) -> i64` - Write string
- `size(&self) -> i64` - Get file size

Console functions:
- `print(s: &String)` - Print string
- `println(s: &String)` - Print string with newline
- `print_bytes(bytes: *i8, len: i64)` - Print raw bytes
- `print_i64(value: i64)` - Print integer
- `print_f64(value: f64)` - Print float
- `newline()` - Print newline

### `prelude` - Common Imports

Automatically imported in all Ferro programs.

```ferro
// These are available without explicit imports:
// Vec, HashMap, String
// print, println, print_i64, print_f64
// alloc, free, panic
```

## Building with the Standard Library

The standard library requires linking with the Ferro runtime (`ferro_runtime.c`).

```bash
# Compile Ferro program
ferroc myprogram.ferro -o myprogram.ll

# Link with runtime
clang myprogram.ll ferro_runtime.c -o myprogram

# Run
./myprogram
```

## Memory Management

Ferro uses manual memory management with ownership semantics:

1. **Ownership**: Each value has a single owner
2. **Borrowing**: References can borrow values temporarily
3. **Drop**: When a value goes out of scope, its memory should be freed

For collections, use the drop functions:
```ferro
let mut v = Vec::new();
// ... use v ...
drop_vec(&mut v);  // Free memory
```
