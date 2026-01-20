"""Built-in runtime functions for the Ferro standard library.

These functions are exposed to LLVM IR via extern declarations and provide
low-level operations that cannot be implemented in pure Ferro.
"""

from llvmlite import ir


def declare_builtins(module: ir.Module) -> dict[str, ir.Function]:
    """Declare all built-in functions in the LLVM module.

    Returns a dictionary mapping function names to their LLVM declarations.
    """
    builtins: dict[str, ir.Function] = {}

    # Common types
    i8 = ir.IntType(8)
    i32 = ir.IntType(32)
    i64 = ir.IntType(64)
    void = ir.VoidType()
    ptr = ir.PointerType(i8)  # Generic pointer (i8*)

    # Memory allocation functions
    # void* ferro_alloc(i64 size)
    builtins["ferro_alloc"] = ir.Function(
        module,
        ir.FunctionType(ptr, [i64]),
        name="ferro_alloc"
    )

    # void* ferro_realloc(void* ptr, i64 new_size)
    builtins["ferro_realloc"] = ir.Function(
        module,
        ir.FunctionType(ptr, [ptr, i64]),
        name="ferro_realloc"
    )

    # void ferro_free(void* ptr)
    builtins["ferro_free"] = ir.Function(
        module,
        ir.FunctionType(void, [ptr]),
        name="ferro_free"
    )

    # void ferro_memcpy(void* dest, void* src, i64 size)
    builtins["ferro_memcpy"] = ir.Function(
        module,
        ir.FunctionType(void, [ptr, ptr, i64]),
        name="ferro_memcpy"
    )

    # void ferro_memset(void* dest, i8 value, i64 size)
    builtins["ferro_memset"] = ir.Function(
        module,
        ir.FunctionType(void, [ptr, i8, i64]),
        name="ferro_memset"
    )

    # I/O functions
    # void ferro_print_str(i8* str, i64 len)
    builtins["ferro_print_str"] = ir.Function(
        module,
        ir.FunctionType(void, [ptr, i64]),
        name="ferro_print_str"
    )

    # void ferro_print_i64(i64 value)
    builtins["ferro_print_i64"] = ir.Function(
        module,
        ir.FunctionType(void, [i64]),
        name="ferro_print_i64"
    )

    # void ferro_print_f64(f64 value)
    builtins["ferro_print_f64"] = ir.Function(
        module,
        ir.FunctionType(void, [ir.DoubleType()]),
        name="ferro_print_f64"
    )

    # void ferro_println()
    builtins["ferro_println"] = ir.Function(
        module,
        ir.FunctionType(void, []),
        name="ferro_println"
    )

    # File I/O
    # i64 ferro_file_open(i8* path, i64 path_len, i32 mode) -> file handle or -1
    builtins["ferro_file_open"] = ir.Function(
        module,
        ir.FunctionType(i64, [ptr, i64, i32]),
        name="ferro_file_open"
    )

    # void ferro_file_close(i64 handle)
    builtins["ferro_file_close"] = ir.Function(
        module,
        ir.FunctionType(void, [i64]),
        name="ferro_file_close"
    )

    # i64 ferro_file_read(i64 handle, i8* buffer, i64 size) -> bytes read or -1
    builtins["ferro_file_read"] = ir.Function(
        module,
        ir.FunctionType(i64, [i64, ptr, i64]),
        name="ferro_file_read"
    )

    # i64 ferro_file_write(i64 handle, i8* buffer, i64 size) -> bytes written or -1
    builtins["ferro_file_write"] = ir.Function(
        module,
        ir.FunctionType(i64, [i64, ptr, i64]),
        name="ferro_file_write"
    )

    # i64 ferro_file_size(i64 handle) -> file size or -1
    builtins["ferro_file_size"] = ir.Function(
        module,
        ir.FunctionType(i64, [i64]),
        name="ferro_file_size"
    )

    # String functions
    # i64 ferro_str_len(i8* str) -> length (null-terminated)
    builtins["ferro_str_len"] = ir.Function(
        module,
        ir.FunctionType(i64, [ptr]),
        name="ferro_str_len"
    )

    # i32 ferro_str_cmp(i8* a, i64 a_len, i8* b, i64 b_len) -> -1, 0, or 1
    builtins["ferro_str_cmp"] = ir.Function(
        module,
        ir.FunctionType(i32, [ptr, i64, ptr, i64]),
        name="ferro_str_cmp"
    )

    # Panic/abort
    # void ferro_panic(i8* msg, i64 len)
    builtins["ferro_panic"] = ir.Function(
        module,
        ir.FunctionType(void, [ptr, i64]),
        name="ferro_panic"
    )

    # Hash function for HashMap
    # i64 ferro_hash_bytes(i8* data, i64 len, i64 seed) -> hash value
    builtins["ferro_hash_bytes"] = ir.Function(
        module,
        ir.FunctionType(i64, [ptr, i64, i64]),
        name="ferro_hash_bytes"
    )

    return builtins


# C runtime implementation (for linking)
RUNTIME_C_SOURCE = '''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

// Memory allocation
void* ferro_alloc(long long size) {
    return malloc((size_t)size);
}

void* ferro_realloc(void* ptr, long long new_size) {
    return realloc(ptr, (size_t)new_size);
}

void ferro_free(void* ptr) {
    free(ptr);
}

void ferro_memcpy(void* dest, void* src, long long size) {
    memcpy(dest, src, (size_t)size);
}

void ferro_memset(void* dest, char value, long long size) {
    memset(dest, value, (size_t)size);
}

// I/O
void ferro_print_str(char* str, long long len) {
    fwrite(str, 1, (size_t)len, stdout);
}

void ferro_print_i64(long long value) {
    printf("%lld", value);
}

void ferro_print_f64(double value) {
    printf("%g", value);
}

void ferro_println() {
    printf("\\n");
    fflush(stdout);
}

// File I/O (mode: 0=read, 1=write, 2=append)
long long ferro_file_open(char* path, long long path_len, int mode) {
    char* path_copy = malloc(path_len + 1);
    memcpy(path_copy, path, path_len);
    path_copy[path_len] = '\\0';

    int flags;
    switch (mode) {
        case 0: flags = O_RDONLY; break;
        case 1: flags = O_WRONLY | O_CREAT | O_TRUNC; break;
        case 2: flags = O_WRONLY | O_CREAT | O_APPEND; break;
        default: free(path_copy); return -1;
    }

    int fd = open(path_copy, flags, 0644);
    free(path_copy);
    return fd;
}

void ferro_file_close(long long handle) {
    close((int)handle);
}

long long ferro_file_read(long long handle, char* buffer, long long size) {
    return read((int)handle, buffer, (size_t)size);
}

long long ferro_file_write(long long handle, char* buffer, long long size) {
    return write((int)handle, buffer, (size_t)size);
}

long long ferro_file_size(long long handle) {
    struct stat st;
    if (fstat((int)handle, &st) != 0) return -1;
    return st.st_size;
}

// Strings
long long ferro_str_len(char* str) {
    return strlen(str);
}

int ferro_str_cmp(char* a, long long a_len, char* b, long long b_len) {
    long long min_len = a_len < b_len ? a_len : b_len;
    int result = memcmp(a, b, min_len);
    if (result != 0) return result < 0 ? -1 : 1;
    if (a_len < b_len) return -1;
    if (a_len > b_len) return 1;
    return 0;
}

// Panic
void ferro_panic(char* msg, long long len) {
    fprintf(stderr, "panic: ");
    fwrite(msg, 1, (size_t)len, stderr);
    fprintf(stderr, "\\n");
    abort();
}

// FNV-1a hash
long long ferro_hash_bytes(char* data, long long len, long long seed) {
    unsigned long long hash = 14695981039346656037ULL ^ seed;
    for (long long i = 0; i < len; i++) {
        hash ^= (unsigned char)data[i];
        hash *= 1099511628211ULL;
    }
    return (long long)hash;
}
'''


def get_runtime_c_source() -> str:
    """Return the C source code for the Ferro runtime."""
    return RUNTIME_C_SOURCE
