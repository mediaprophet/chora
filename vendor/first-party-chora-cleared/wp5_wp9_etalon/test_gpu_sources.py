# Copyright (c) 2026 Timothy Charles Holborn
# SPDX-License-Identifier: CC-BY-NC-ND-4.0

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from check_gpu_sources import ETALON_REV, ETALON_URL, HYPERMEDIA_REV, HYPERMEDIA_URL, REQUIRED, OVERLAYS, metadata_violations, overlay_sources, violations


def source(revision=ETALON_REV):
    return f"git+{ETALON_URL}?rev={revision}#{revision}"


def packages():
    return [{"name": name, "version": "0.0.2", "source": f"git+{HYPERMEDIA_URL}?rev={HYPERMEDIA_REV}#{HYPERMEDIA_REV}" if name.startswith("vector-") else source()} for name in sorted(REQUIRED)]


class SourceIdentityTests(unittest.TestCase):
    def test_reviewed_family(self):
        self.assertEqual(violations(packages()), [])

    def test_alias_cannot_hide_registry_core(self):
        graph = packages()
        graph[0]["source"] = "registry+https://github.com/rust-lang/crates.io-index"
        self.assertTrue(violations(graph))

    def test_wrong_revision_is_rejected(self):
        graph = packages()
        graph[0]["source"] = source("6ace6cc6413a87ca10a1da58397ddc7c0b2fc41e")
        self.assertTrue(violations(graph))

    def test_optional_legacy_renderer_is_rejected(self):
        graph = packages() + [{"name": "vello", "version": "0.11.0", "source": "registry+https://github.com/rust-lang/crates.io-index"}]
        self.assertTrue(violations(graph))

    def test_only_reviewed_public_shim_is_accepted(self):
        shim = {"name": "wgpu", "version": "0.0.2", "source": source()}
        self.assertEqual(violations(packages() + [shim]), [])
        shim["version"] = "30.0.1"
        self.assertTrue(violations(packages() + [shim]))
        shim["version"] = "0.0.2"
        shim["source"] = "registry+https://github.com/rust-lang/crates.io-index"
        self.assertTrue(violations(packages() + [shim]))


class AttributedOverlayTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="chora-renderer-source-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.overlay = self.root / "vendor/hypermedia"
        self.receipt = {"repository": HYPERMEDIA_URL, "revision": HYPERMEDIA_REV,
                        "packages": {}, "baseline_files": {}, "files": {}}
        bindings = [f'[patch."{HYPERMEDIA_URL}"]']
        for name, version in OVERLAYS.items():
            folder = self.overlay / "crates" / name
            folder.mkdir(parents=True)
            manifest = f"crates/{name}/Cargo.toml"
            original = manifest + ".af57"
            data = f'[package]\nname="{name}"\nversion="{version}"\n'.encode()
            digest = hashlib.sha256(data).hexdigest()
            for relative in (manifest, original):
                (self.overlay / relative).write_bytes(data)
                self.receipt["files"][relative] = digest
            self.receipt["baseline_files"][manifest] = digest
            self.receipt["packages"][name] = {"version": version, "manifest": manifest,
                "original_manifest": original, "original_manifest_sha256": digest}
            bindings.append(f'"{name}" = {{ path = "vendor/hypermedia/crates/{name}" }}')
        (self.root / "Cargo.toml").write_text("\n".join(bindings))
        self.save()

    def save(self):
        (self.overlay / "SOURCE.json").write_text(json.dumps(self.receipt))

    def graph(self):
        graph = packages()
        graph.append({"name": "gpu-command-profiler", "version": "0.28.0"})
        for package in graph:
            if package["name"] in OVERLAYS:
                package.update(source=None, version=OVERLAYS[package["name"]],
                    manifest_path=str(self.overlay / "crates" / package["name"] / "Cargo.toml"))
        return graph

    def document(self, graph):
        return {"packages": graph, "resolve": {"nodes": []}}

    def test_exact_receipt_paths_and_actual_metadata_are_accepted(self):
        approved = overlay_sources(self.root)
        self.assertEqual(violations(self.graph(), approved), [])
        self.assertEqual(metadata_violations([self.document(self.graph())], approved), [])

    def test_partial_final_receipt_is_rejected(self):
        self.receipt["files"] = {}
        self.save()
        with self.assertRaisesRegex(ValueError, "both baseline and final"):
            overlay_sources(self.root)

    def test_changed_bytes_and_extra_files_are_rejected(self):
        relative = next(iter(self.receipt["files"]))
        path = self.overlay / relative
        original = path.read_bytes()
        path.write_bytes(original + b"# unreviewed\n")
        with self.assertRaisesRegex(ValueError, "hash changed"):
            overlay_sources(self.root)
        path.write_bytes(original)
        (self.overlay / "extra.rs").write_text("unreviewed")
        with self.assertRaisesRegex(ValueError, "inventory differs"):
            overlay_sources(self.root)

    def test_original_manifest_cannot_be_rehashed_away_from_baseline(self):
        original = next(iter(self.receipt["packages"].values()))["original_manifest"]
        path = self.overlay / original
        path.write_text(path.read_text() + "# changed original\n")
        self.receipt["files"][original] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.save()
        with self.assertRaisesRegex(ValueError, "archived baseline"):
            overlay_sources(self.root)

    def test_wrong_patch_binding_or_provenance_revision_is_rejected(self):
        manifest = self.root / "Cargo.toml"
        old = manifest.read_text()
        manifest.write_text(old.replace("vendor/hypermedia/crates/", "somewhere-else/", 1))
        with self.assertRaisesRegex(ValueError, "Cargo overlay path differs"):
            overlay_sources(self.root)
        manifest.write_text(old)
        self.receipt["revision"] = "unreviewed"
        self.save()
        with self.assertRaisesRegex(ValueError, "reviewed Hypermedia revision"):
            overlay_sources(self.root)

    def test_metadata_rejects_unknown_local_path_and_git_fallback(self):
        approved = overlay_sources(self.root)
        graph = self.graph()
        renderer = next(p for p in graph if p["name"] == "vector-compute-renderer")
        renderer["manifest_path"] = str(self.root / "other/vector-compute-renderer/Cargo.toml")
        self.assertTrue(metadata_violations([self.document(graph)], approved))
        renderer["manifest_path"] = str(approved[renderer["name"]]["manifest_path"])
        renderer["source"] = f"git+{HYPERMEDIA_URL}?rev={HYPERMEDIA_REV}#{HYPERMEDIA_REV}"
        self.assertTrue(metadata_violations([self.document(graph)], approved))

    def test_metadata_union_covers_optional_profiler_without_weakening_other_graphs(self):
        approved = overlay_sources(self.root)
        graph = self.graph()
        profiler = [p for p in graph if p["name"] == "gpu-command-profiler"]
        engine = [p for p in graph if p["name"] != "gpu-command-profiler"]
        self.assertTrue(metadata_violations([self.document(engine)], approved))
        self.assertEqual(metadata_violations([self.document(engine), self.document(profiler)], approved), [])
        profiler[0]["source"] = "registry+https://github.com/rust-lang/crates.io-index"
        self.assertTrue(metadata_violations([self.document(engine), self.document(profiler)], approved))

    def test_shallow_metadata_and_local_etalon_fallback_are_rejected(self):
        approved = overlay_sources(self.root)
        self.assertTrue(metadata_violations([{"packages": self.graph(), "resolve": None}], approved))
        graph = self.graph()
        next(p for p in graph if p["name"] == "etalon-core")["source"] = None
        self.assertTrue(metadata_violations([self.document(graph)], approved))

    def test_linked_overlay_ancestor_is_rejected(self):
        original = Path.is_symlink
        linked = self.root / "vendor"
        with patch.object(Path, "is_symlink", lambda path: path == linked or original(path)):
            with self.assertRaisesRegex(ValueError, "Linked overlay input"):
                overlay_sources(self.root)

    def test_git_only_metadata_remains_supported_before_overlay_adoption(self):
        self.assertEqual(metadata_violations([self.document(packages())], None), [])


if __name__ == "__main__":
    unittest.main()
