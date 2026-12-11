#!/usr/bin/env python3
"""Build, smoke-test, and package RWKV-Infer4CUDA releases on Linux/Windows x64 runners."""
import hashlib
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = platform.system() == "Windows"
SUFFIX = ".exe" if WINDOWS else ""
BUILD = ROOT / "build"
VCPKG = ROOT / "third_party/vcpkg"
TRIPLET = "x64-windows" if WINDOWS else "x64-linux"
ARCHS = os.environ.get("CUDA_ARCHITECTURES", "75;80;86;89;90;100;120")

# CPU-only unit tests that run without a GPU on hosted runners.
CPU_TESTS = (
    "tokenizer",
    "pth_archive",
    "quantized_archive",
    "prefill_admission",
    "uploaded_state_store",
    "prefix_cache_index",
    "state_cache",
)

BINARIES = (
    "rwkv_infer_server",
    "rwkv_cli",
    "rwkv_quantize",
)


def run(*args, cwd=ROOT, env=None):
    command = [str(arg) for arg in args]
    print("+", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def check_version(binary, flag, expected, cwd, env):
    print("+", subprocess.list2cmdline([str(binary), flag]), flush=True)
    output = subprocess.run(
        [str(binary), flag],
        cwd=cwd,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if output.strip() != expected or output.count("\n") != 1:
        raise RuntimeError(f"{binary.name} {flag}: expected {expected!r}, got {output!r}")


def package_version():
    value = os.environ.get(
        "RWKV_RELEASE_VERSION", os.environ.get("GITHUB_REF_NAME", "local")
    )
    return re.sub(r"[^A-Za-z0-9._-]", "-", value)


def main():
    if platform.system() not in ("Windows", "Linux"):
        raise SystemExit("CUDA release builds require Linux or Windows")
    if platform.machine().lower() not in ("x86_64", "amd64"):
        raise SystemExit("These release packages target x86-64")

    cuda = Path(os.environ["CUDA_PATH"])
    version = package_version()
    cuda_tag = "cuda" + ".".join(os.environ.get("CUDA_VERSION", "12.9.0").split(".")[:2])
    name = f"rwkv-infer4cuda-{version}-{'windows' if WINDOWS else 'linux'}-x64-{cuda_tag}"
    bundle = BUILD / name
    if bundle.exists():
        shutil.rmtree(bundle)
    bundle.mkdir(parents=True)
    (ROOT / ".vcpkg-cache").mkdir(exist_ok=True)

    if WINDOWS:
        run("cmd", "/c", VCPKG / "bootstrap-vcpkg.bat", "-disableMetrics")
    else:
        run("bash", VCPKG / "bootstrap-vcpkg.sh", "-disableMetrics")

    configure = [
        "cmake", "-S", ROOT, "-B", BUILD, "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_CUDA_ARCHITECTURES={ARCHS}",
        f"-DCMAKE_TOOLCHAIN_FILE={VCPKG / 'scripts/buildsystems/vcpkg.cmake'}",
        f"-DVCPKG_MANIFEST_DIR={ROOT}",
        f"-DVCPKG_TARGET_TRIPLET={TRIPLET}",
        "-DRWKV_BUILD_SERVER=ON",
        "-DRWKV_BUILD_TOOLS=ON",
        "-DRWKV_BUILD_TESTS=ON",
    ]
    if WINDOWS:
        # CUDA compiler probes otherwise use Debug (/Zi), whose shared PDB
        # cannot be replayed by sccache's nvcc/MSVC integration.
        configure += ["-DCMAKE_TRY_COMPILE_CONFIGURATION=Release"]
        configure += [
            "-DCMAKE_CXX_FLAGS=/Zc:preprocessor /EHsc /utf-8",
            "-DCMAKE_CUDA_FLAGS=-Xcompiler=/Zc:preprocessor",
        ]
    run(*configure)

    # Limit parallelism: multiple nvcc processes can exhaust hosted-runner RAM.
    run("cmake", "--build", BUILD, "--config", "Release", "--parallel", "2")

    dependency_dirs = [BUILD / "vcpkg_installed" / TRIPLET / "bin", cuda / "bin"]
    if WINDOWS and (cuda / "bin" / "x64").is_dir():
        dependency_dirs.append(cuda / "bin" / "x64")

    test_env = os.environ.copy()
    if WINDOWS:
        test_env["PATH"] = (
            os.pathsep.join(map(str, dependency_dirs)) + os.pathsep + test_env["PATH"]
        )
    expression = "^rwkv_(" + "|".join(CPU_TESTS) + ")_test$"
    run(
        "ctest", "--test-dir", BUILD, "-C", "Release",
        "--output-on-failure", "--no-tests=error", "-R", expression,
        env=test_env,
    )

    # Windows loads DLLs beside the executables; Linux shares a lib/ directory via $ORIGIN/lib.
    lib_dir = bundle if WINDOWS else bundle / "lib"
    for binary in BINARIES:
        run(
            "cmake",
            f"-DINPUT_FILE={BUILD / (binary + SUFFIX)}",
            f"-DOUTPUT_DIR={bundle}",
            f"-DLIB_OUTPUT_DIR={lib_dir}",
            "-DCOPY_BINARY=ON",
            "-DSTRICT_RUNTIME_DEPS=ON",
            "-DDEPENDENCY_DIRS=" + ";".join(map(str, dependency_dirs)),
            "-P", ROOT / "cmake/packaging/CopyRuntimeDependencies.cmake",
            env=test_env,
        )

    if WINDOWS:
        # Ship MSVC redistributable CRT DLLs so machines without VS Build Tools can run.
        redist = Path(os.environ["VCToolsRedistDir"]) / "x64"
        crt_files = list(redist.glob("Microsoft.VC*.CRT/*.dll"))
        if not crt_files:
            raise RuntimeError(f"MSVC runtime not found under {redist}")
        for dll in crt_files:
            shutil.copy2(dll, lib_dir / dll.name)
        for sub in dependency_dirs[1:]:
            for pattern in ("cudart*.dll", "cublas*.dll"):
                for dll in sorted(sub.glob(pattern)):
                    shutil.copy2(dll, lib_dir / dll.name)

    shutil.copy2(ROOT / "assets/rwkv_vocab_v20230424.txt", bundle)
    shutil.copy2(ROOT / "LICENSE", bundle)

    # Smoke-test relocated binaries with a clean library search path (no GPU required).
    smoke_env = os.environ.copy()
    smoke_env.pop("LD_LIBRARY_PATH", None)
    if WINDOWS:
        smoke_env["PATH"] = str(Path(os.environ["SystemRoot"]) / "System32")

    file_version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    for binary in BINARIES:
        exe = bundle / (binary + SUFFIX)
        run(exe, "--help", cwd=bundle, env=smoke_env)
        expected = f"{binary} {file_version}"
        for flag in ("--version", "-v"):
            check_version(exe, flag, expected, bundle, smoke_env)

    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    archive = Path(
        shutil.make_archive(
            str(dist / name),
            "zip" if WINDOWS else "gztar",
            root_dir=bundle.parent,
            base_dir=bundle.name,
        )
    )
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    # Always write LF so GNU sha256sum on Linux verifies Windows-generated checksums.
    archive.with_name(archive.name + ".sha256").write_bytes(
        f"{digest}  {archive.name}\n".encode("ascii")
    )
    print(f"Package: {archive}", flush=True)


if __name__ == "__main__":
    main()
