#!/usr/bin/env python3
"""Verify real exports and the target manifest for PhoenixDB packages."""

import argparse
import ctypes
import platform
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DESKTOP = {
    "aarch64-apple-darwin": ("mach", "aarch64", "libphoenixdb.dylib"),
    "x86_64-apple-darwin": ("mach", "x86_64", "libphoenixdb.dylib"),
    "aarch64-unknown-linux-gnu": ("elf", "aarch64", "libphoenixdb.so"),
    "x86_64-unknown-linux-gnu": ("elf", "x86_64", "libphoenixdb.so"),
    "x86_64-pc-windows-msvc": ("coff", "x86_64", "phoenixdb.dll"),
}
ANDROID = {
    "arm64-v8a": "aarch64",
    "armeabi-v7a": "arm",
    "x86": "i386",
    "x86_64": "x86_64",
}


def shipped():
    for target, (kind, arch, name) in DESKTOP.items():
        yield ROOT / "native" / target / name, kind, arch
    for abi, arch in ANDROID.items():
        yield ROOT / "android/src/main/jniLibs" / abi / "libphoenixdb.so", "elf", arch


def command(*args):
    result = subprocess.run(args, text=True, capture_output=True, check=False)
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"{args[0]} failed")
    return result.stdout


def llvm_tools():
    target_lib = Path(command("rustc", "--print", "target-libdir").strip())
    return target_lib.parent / "bin"


def inspect(binary, tools):
    def run(tool, *args):
        executable = tools / (tool + (".exe" if sys.platform == "win32" else ""))
        return command(str(executable), *args, str(binary))

    if binary.suffix == ".a":
        output = run("llvm-nm", "--extern-only", "--defined-only", "--format=posix")
        return "archive", None, set(re.findall(r"^_?(phoenix_\w+)\s", output, re.MULTILINE))

    header = run("llvm-readobj", "--file-headers")
    kind = re.search(r"^Format: (.+)$", header, re.MULTILINE)
    arch = re.search(r"^Arch: (\S+)$", header, re.MULTILINE)
    if not kind or not arch:
        raise ValueError("unknown binary architecture or format")
    kind = kind.group(1).lower()
    if kind.startswith("elf"):
        output = run("llvm-nm", "--dynamic", "--defined-only", "--format=posix")
        symbols = re.findall(r"^(phoenix_\w+)(?:@\S+)?\s", output, re.MULTILINE)
        return "elf", arch.group(1), set(symbols)
    if kind.startswith("mach-o"):
        output = run("llvm-objdump", "--macho", "--exports-trie")
        symbols = re.findall(r"\b_(phoenix_\w+)\s*$", output, re.MULTILINE)
        return "mach", arch.group(1), set(symbols)
    if kind.startswith("coff"):
        output = run("llvm-readobj", "--coff-exports")
        symbols = re.findall(r"^\s*Name: (phoenix_\w+)\s*$", output, re.MULTILINE)
        return "coff", arch.group(1), set(symbols)
    raise ValueError(f"unsupported binary format {kind}")


def is_host_binary(binary, kind, arch):
    system_formats = {"Linux": "elf", "Darwin": "mach", "Windows": "coff"}
    host = platform.machine().lower()
    host = {"arm64": "aarch64", "amd64": "x86_64", "i686": "i386"}.get(host, host)
    android = any("android" in part or part == "jniLibs" for part in binary.parts)
    return not android and kind == system_formats.get(platform.system()) and arch == host


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shipped", action="store_true", help="verify the complete package manifest")
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args()
    if args.shipped == bool(args.files):
        parser.error("choose --shipped or provide one or more native binaries")

    header = (ROOT / "native/include/phoenixdb.h").read_text(encoding="utf-8")
    declarations = re.sub(r"/\*.*?\*/", "", header, flags=re.DOTALL)
    required = set(re.findall(r"\b(phoenix_\w+)\s*\(", declarations))
    if "phoenix_abi_version" not in required:
        raise ValueError("generated C header lacks the ABI declaration")
    version_source = (ROOT / "rust/src/ffi/mod.rs").read_text(encoding="utf-8")
    version = re.search(r"fn phoenix_abi_version\(\) -> u32 \{\s*(\d+)\s*\}", version_source)
    if not version:
        raise ValueError("could not identify the expected ABI version")
    expected_version = int(version.group(1))
    tools = llvm_tools()

    failures = 0
    artifacts = shipped() if args.shipped else ((path, None, None) for path in args.files)
    for binary, expected_kind, expected_arch in artifacts:
        try:
            if not binary.is_file():
                raise ValueError("required native binary is missing")
            kind, arch, symbols = inspect(binary, tools)
            if expected_kind and (kind, arch) != (expected_kind, expected_arch):
                raise ValueError(f"expected {expected_kind}/{expected_arch}, found {kind}/{arch}")
            missing = required - symbols
            if missing:
                raise ValueError("missing exports: " + " ".join(sorted(missing)))
            if is_host_binary(binary, kind, arch):
                library = ctypes.CDLL(str(binary.resolve()))
                library.phoenix_abi_version.restype = ctypes.c_uint32
                version = library.phoenix_abi_version()
                if version != expected_version:
                    raise ValueError(f"expected runtime ABI {expected_version}, found {version}")
            print(f"ok: {binary} ({kind}/{arch or 'static'}, {len(required)} exports)")
        except (OSError, ValueError) as error:
            print(f"::error::{binary}: {error}", file=sys.stderr)
            failures += 1
    return int(failures != 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        sys.exit(str(error))
