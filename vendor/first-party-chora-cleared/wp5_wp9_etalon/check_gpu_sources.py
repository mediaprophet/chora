# Copyright (c) 2026 Timothy Charles Holborn
# SPDX-License-Identifier: CC-BY-NC-ND-4.0

"""Reject unreviewed GPU source identities in a Cargo-generated lockfile.

This is a conservative inventory gate, not a substitute for target/feature
resolution or GPU/CTS tests. Run after Cargo regenerates the lockfile.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tomllib

ETALON_REV = "8e8ab6c8349bcc6ab1d81138f2c9f2a0c90f0952"
HYPERMEDIA_REV = "af57e82120b30b47fca238edb21a839d2cdb4278"
ETALON_URL = "https://github.com/mediaprophet/etalon.git"
HYPERMEDIA_URL = "https://github.com/mediaprophet/hypermedia-production.git"
REQUIRED = {"etalon", "etalon-core", "etalon-core-remote", "etalon-core-remote-types", "etalon-types", "etalon-hal", "prism", "prism-types", "vector-compute-renderer", "vector-compute-shaders"}
OVERLAYS = {"vector-compute-renderer": "0.11.0", "vector-compute-shaders": "0.11.0", "gpu-command-profiler": "0.28.0"}


def overlay_sources(repository):
    """Verify the complete attributed overlay and its actual Cargo patch bindings."""
    repository = repository.resolve()
    directory = repository / "vendor/hypermedia"
    receipt_file = directory / "SOURCE.json"
    receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
    if receipt.get("repository") != HYPERMEDIA_URL or receipt.get("revision") != HYPERMEDIA_REV:
        raise ValueError("Overlay provenance does not identify the reviewed Hypermedia revision")
    if set(receipt.get("packages", {})) != set(OVERLAYS):
        raise ValueError("Overlay must contain exactly the three reviewed package identities")
    hashes = receipt.get("files", {})
    baseline = receipt.get("baseline_files", {})
    if not hashes or not baseline:
        raise ValueError("Overlay receipt must record both baseline and final source hashes")

    def contained(relative):
        item = Path(relative)
        if item.is_absolute() or ".." in item.parts or "\\" in relative or ":" in relative or item.as_posix() != relative:
            raise ValueError(f"Noncanonical overlay path: {relative}")
        candidate = repository
        for part in ("vendor", "hypermedia", *item.parts):
            candidate = candidate / part
            if candidate.is_symlink() or (hasattr(candidate, "is_junction") and candidate.is_junction()):
                raise ValueError(f"Linked overlay input: {relative}")
        resolved = candidate.resolve()
        if not resolved.is_relative_to(directory):
            raise ValueError(f"Overlay path escapes its directory: {relative}")
        return resolved

    expected_files = set()
    for relative, digest in hashes.items():
        if relative == "SOURCE.json" or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid overlay hash entry: {relative}")
        path = contained(relative)
        if not path.is_file() or path in expected_files:
            raise ValueError(f"Missing or duplicate overlay input: {relative}")
        expected_files.add(path)
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"Overlay source hash changed: {relative}")
    for relative, digest in baseline.items():
        contained(relative)
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid baseline digest: {relative}")
    actual_files = set()
    for parent, directories, filenames in os.walk(directory, followlinks=False):
        for name in directories + filenames:
            contained((Path(parent) / name).relative_to(directory).as_posix())
        actual_files.update((Path(parent) / name).resolve() for name in filenames)
    if actual_files != expected_files | {receipt_file.resolve()}:
        raise ValueError("Overlay inventory differs from its final recorded files")

    with (repository / "Cargo.toml").open("rb") as stream:
        bindings = tomllib.load(stream).get("patch", {}).get(HYPERMEDIA_URL, {})
    if set(bindings) != set(OVERLAYS):
        raise ValueError("Cargo must bind exactly the three reviewed Hypermedia overlays")
    result = {}
    for name, version in OVERLAYS.items():
        entry = receipt["packages"][name]
        relative = f"crates/{name}/Cargo.toml"
        original = relative + ".af57"
        if entry.get("version") != version or entry.get("manifest") != relative or entry.get("original_manifest") != original:
            raise ValueError(f"Overlay package paths or version differ: {name}")
        manifest = contained(relative)
        original_manifest = contained(original)
        if manifest not in expected_files or original_manifest not in expected_files:
            raise ValueError(f"Overlay manifests are not fully hashed: {name}")
        original_digest = hashes[original]
        if entry.get("original_manifest_sha256") != original_digest or baseline.get(relative) != original_digest:
            raise ValueError(f"Original manifest is not bound to the archived baseline: {name}")
        for path in (manifest, original_manifest):
            with path.open("rb") as stream:
                identity = tomllib.load(stream).get("package", {})
            if identity.get("name") != name or identity.get("version") != version:
                raise ValueError(f"Overlay manifest identity differs: {name}")
        if bindings[name] != {"path": f"vendor/hypermedia/crates/{name}"}:
            raise ValueError(f"Cargo overlay path differs: {name}")
        result[name] = {"manifest_path": manifest, "version": version}
    return result


def pinned_source(source, url, revision):
    # Both the Git URL and resolved commit matter. An alias or package name
    # supplies no evidence that Cargo selected the reviewed implementation.
    return (
        source.startswith(f"git+{url}?")
        and source.endswith(f"#{revision}")
        and f"rev={revision}" in source.split("#", 1)[0].split("?", 1)[1].split("&")
    )


def violations(packages, overlays=None, require_all=True):
    errors = []
    found = set()
    for package in packages:
        name = package["name"]
        source = package.get("source") or ""
        if name in REQUIRED:
            found.add(name)
        if name.startswith("wgpu"):
            if (
                name == "wgpu"
                and package["version"] == "0.0.2"
                and pinned_source(source, ETALON_URL, ETALON_REV)
            ):
                continue
            errors.append(f"legacy GPU package {name} {package['version']}: {source or 'path source'}")
        elif name.startswith("etalon") or name in {"prism", "prism-types"}:
            if package["version"] != "0.0.2" or not pinned_source(source, ETALON_URL, ETALON_REV):
                errors.append(f"unreviewed Etalon/shader source {name}: {source or 'path source'}")
        elif name in {"vello", "vello_shaders"}:
            errors.append(f"legacy GPU renderer {name}: {source or 'path source'}")
        elif name in {"vector-compute-renderer", "vector-compute-shaders", "gpu-command-profiler"}:
            if overlays is not None:
                approved = overlays.get(name)
                if not approved or package.get("source") is not None or package["version"] != approved["version"]:
                    errors.append(f"renderer is not the verified overlay {name}: {source or 'path source'}")
                elif "manifest_path" in package and Path(package["manifest_path"]).resolve() != approved["manifest_path"]:
                    errors.append(f"renderer manifest path differs {name}: {package['manifest_path']}")
            elif not pinned_source(source, HYPERMEDIA_URL, HYPERMEDIA_REV):
                errors.append(f"unreviewed renderer source {name}: {source or 'path source'}")
    if require_all:
        errors.extend(f"missing mandatory package {name}" for name in sorted(REQUIRED - found))
    return errors


def metadata_violations(documents, overlays):
    errors = []
    found = set()
    local = set()
    reviewed = overlays or {}
    for document in documents:
        if not document.get("resolve"):
            errors.append("Full resolved Cargo metadata is required; omit --no-deps")
            continue
        packages = document.get("packages", [])
        errors.extend(violations(packages, overlays, require_all=False))
        found.update(package["name"] for package in packages)
        for package in packages:
            name = package["name"]
            if name in reviewed and package.get("source") is None and package.get("manifest_path"):
                if Path(package["manifest_path"]).resolve() == reviewed[name]["manifest_path"] and package["version"] == reviewed[name]["version"]:
                    local.add(name)
    errors.extend(f"metadata omits mandatory package {name}" for name in sorted(REQUIRED - found))
    errors.extend(f"metadata does not verify local overlay {name}" for name in sorted(set(reviewed) - local))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lockfile", type=Path, nargs="?", default=Path(__file__).resolve().parents[2] / "Cargo.lock")
    parser.add_argument("--metadata", action="append", type=Path, default=[], help="Full actual Cargo metadata; repeat for an optional profiler consumer")
    args = parser.parse_args()
    with args.lockfile.open("rb") as handle:
        packages = tomllib.load(handle)["package"]
    repository = Path(__file__).resolve().parents[2]
    overlays = None
    errors = []
    if any(package["name"] in OVERLAYS and not package.get("source") for package in packages):
        try:
            overlays = overlay_sources(repository)
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(f"invalid renderer overlay: {error}")
        if not args.metadata:
            errors.append("Local renderer overlays require actual Cargo metadata (--metadata)")
    errors.extend(violations(packages, overlays))
    if args.metadata:
        try:
            documents = [json.loads(path.read_text(encoding="utf-8-sig")) for path in args.metadata]
            errors.extend(metadata_violations(documents, overlays))
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(f"invalid Cargo metadata: {error}")
    if errors:
        print("GPU dependency inventory FAILED:", file=sys.stderr)
        print("\n".join(f"- {error}" for error in errors), file=sys.stderr)
        return 1
    print("GPU source inventory passed; runtime and feature/target qualification remain required.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
