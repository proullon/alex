import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
from unittest.mock import patch


def load(name):
    loader = importlib.machinery.SourceFileLoader(name, str(Path(__file__).parent / name))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


skills = load("alex-skills")
entrypoint = load("agent-entrypoint")


class RuntimeTests(unittest.TestCase):
    def test_lookup_pagination_load_and_refresh(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ["gitea-pr", "gitea-review", "python-test"]:
                path = root / name
                path.mkdir()
                (path / "SKILL.md").write_text(
                    f"---\nname: {name}\ndescription: Workflow for {name}\n---\nInstructions for {name}"
                )
            result = skills.handle({"action": "lookup", "query": "GITEA", "limit": 1}, [root])
            self.assertEqual(result["total"], 2)
            self.assertEqual(result["next_offset"], 1)
            self.assertNotIn("Instructions", json.dumps(result))
            second = skills.handle({"action": "lookup", "query": "gitea", "offset": 1}, [root])
            self.assertEqual(second["skills"][0]["name"], "gitea-review")
            self.assertIsNone(second["next_offset"])
            loaded = skills.handle({"action": "load", "name": "gitea-pr"}, [root])
            self.assertEqual(loaded["content"], "Instructions for gitea-pr")
            self.assertEqual(loaded["tools"], [])
            self.assertEqual(loaded["base_dir"], str(root / "gitea-pr"))
            path = root / "gitea-pr/SKILL.md"
            path.write_text(path.read_text().replace("Instructions", "Updated instructions"))
            refreshed = skills.handle({"action": "load", "name": "gitea-pr"}, [root])
            self.assertNotEqual(loaded["sha256"], refreshed["sha256"])
            self.assertIn("Updated instructions", refreshed["content"])

    def test_declared_tools_are_returned_and_invalid_declarations_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            valid = root / "continuity"
            valid.mkdir()
            (valid / "SKILL.md").write_text(
                "---\nname: continuity\ndescription: Task tracking\ntools:\n  - continuity\n---\nUse it"
            )
            invalid = root / "unsafe"
            invalid.mkdir()
            (invalid / "SKILL.md").write_text(
                "---\nname: unsafe\ndescription: Invalid tools\ntools: [../shell]\n---\nNope"
            )
            loaded = skills.handle({"action": "load", "name": "continuity"}, [root])
            self.assertEqual(loaded["tools"], ["continuity"])
            self.assertEqual(skills.handle({"action": "load", "name": "unsafe"}, [root])["error"],
                             "skill_not_found")

    def test_lookup_and_load_errors_never_read_arbitrary_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # The property is that a name is never a path: it is matched
            # against what `discover` found, so nothing outside the roots can
            # be read however it is spelled. Names are folded rather than
            # refused since 2026-09-30 -- `../secret` becomes `secret` and
            # misses -- so assert the property rather than the error code,
            # which is what this used to pin and what folding moved.
            for name in ["../secret", "/etc/passwd", "foo;echo secret"]:
                result = skills.handle({"action": "load", "name": name}, [root])
                self.assertFalse(result["success"], name)
                self.assertNotIn("content", result, name)
                self.assertNotIn("path", result, name)
            # An empty name is not a spelling, it is a malformed call.
            self.assertEqual(skills.handle({"action": "load", "name": ""}, [root])["error"],
                             "invalid_skill_name")
            self.assertEqual(skills.handle({"action": "load", "name": "missing"}, [root])["error"], "skill_not_found")
            for arguments in [{"offset": -1}, {"limit": 1000}, {"query": []}]:
                self.assertFalse(skills.handle({"action": "lookup", **arguments}, [root])["success"])
            self.assertEqual(skills.handle({"action": "lookup", "query": "unknown"}, [root])["skills"], [])
            path = root / "large"
            path.mkdir()
            (path / "SKILL.md").write_text("---\nname: large\ndescription: Large\n---\n" + "é" * 10000)
            self.assertEqual(skills.handle({"action": "load", "name": "large"}, [root])["error"], "skill_too_large")

    def test_a_miss_says_what_exists(self):
        """A lookup or load that finds nothing still names the catalogue.

        Both used to answer with nothing: an empty `skills` list, or
        `skill_not_found` naming only what was asked for. An agent given that
        has nothing to correct towards and invents another name -- `BM25`,
        `pytest` and `chunker` all returned empty across the week of
        2026-09-23, and `skill_load` then failed on 50 names nobody published,
        against zero failures on the seven that exist.
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, description in [
                ("rust-cargo", "Develop and validate Rust projects with Cargo."),
                ("git", "Git workflow for repositories on Gitea."),
            ]:
                folder = root / name
                folder.mkdir()
                (folder / "SKILL.md").write_text(
                    f"---\nname: {name}\ndescription: {description}\n---\nBody"
                )

            miss = skills.handle({"action": "lookup", "query": "BM25"}, [root])
            self.assertTrue(miss["success"])
            self.assertEqual(miss["matched"], 0)
            self.assertEqual([entry["name"] for entry in miss["skills"]], ["git", "rust-cargo"])
            self.assertIn("whole catalogue", miss["note"])

            hit = skills.handle({"action": "lookup", "query": "rust"}, [root])
            self.assertEqual(hit["matched"], 1)
            self.assertIsNone(hit["note"])

            # The words in an invented name usually reach the right skill:
            # `create-rust-project` shares one with `rust-cargo`.
            load = skills.handle({"action": "load", "name": "create-rust-project"}, [root])
            self.assertEqual(load["error"], "skill_not_found")
            self.assertEqual(load["available"], ["git", "rust-cargo"])
            self.assertEqual(load["closest"][0], "rust-cargo")

    def test_a_name_is_folded_not_refused(self):
        """`WikiPreprocess` and `wiki_extract` are spellings, not requests."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "rust-cargo"
            folder.mkdir()
            (folder / "SKILL.md").write_text(
                "---\nname: rust-cargo\ndescription: Cargo.\n---\nBody"
            )
            for written in ["Rust-Cargo", "rust_cargo", "RUST CARGO", "rust-cargo"]:
                result = skills.handle({"action": "load", "name": written}, [root])
                self.assertTrue(result["success"], written)

    def test_discovery_override_and_lazy_body(self):
        with tempfile.TemporaryDirectory() as directory:
            roots = [Path(directory) / name for name in ("image", "workspace")]
            for root in roots:
                (root / "feature").mkdir(parents=True)
                (root / "feature/SKILL.md").write_text(
                    f"---\nname: feature\ndescription: >-\n  Workflow from {root.name}\n---\nSECRET BODY\n"
                )
            entries = skills.discover(roots)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["description"], "Workflow from workspace")
            self.assertEqual(entries[0]["path"], str(roots[1] / "feature/SKILL.md"))
            self.assertNotIn("SECRET BODY", skills.catalog(roots))

    def test_bad_skills_do_not_hide_valid_ones_and_catalog_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            invalid = ["no frontmatter", "---\n[\n---", "---\nname: 123\n---",
                       "---\nname: invalid\ndescription: [a, b]\n---", "x" * 65537]
            for index, content in enumerate(invalid):
                path = root / f"bad{index}"
                path.mkdir()
                (path / "SKILL.md").write_text(content)
            for index in range(100):
                path = root / f"good{index}"
                path.mkdir()
                (path / "SKILL.md").write_text(
                    f"---\nname: good{index}\ndescription: {'a' * 300}\n---\nBody"
                )
            self.assertEqual(len(skills.discover([root])), 100)
            catalog = skills.catalog([root])
            self.assertLess(len(catalog.encode()), 8192)
            self.assertIn("alex-skills --list", catalog)

    def test_tea_configuration_permissions_escaping_and_rotation(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"XDG_CONFIG_HOME": directory, "GITEA_TOKEN": 'test"secret',
                                         "GITEA_URL": "https://git.example.test"}):
                entrypoint.configure_tea()
                self.assertNotIn("GITEA_TOKEN", os.environ)
                path = Path(directory) / "tea/config.yml"
                config = json.loads(path.read_text())["logins"][0]
                self.assertEqual(config["token"], 'test"secret')
                self.assertEqual(config["user"], "Alex")
                self.assertTrue(config["default"])
                self.assertEqual(config["url"], "https://git.example.test")
                self.assertEqual(config["ssh_host"], "git.example.test")
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                os.environ["GITEA_TOKEN"] = "rotated"
                entrypoint.configure_tea()
                self.assertEqual(json.loads(path.read_text())["logins"][0]["token"], "rotated")

    def test_a_token_without_a_forge_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"XDG_CONFIG_HOME": directory, "GITEA_TOKEN": "t",
                                         "GITEA_URL": ""}):
                with self.assertRaises(SystemExit):
                    entrypoint.configure_tea()
                self.assertFalse((Path(directory) / "tea/config.yml").exists())

    def test_no_token_leaves_existing_config_alone(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"XDG_CONFIG_HOME": directory, "GITEA_TOKEN": ""}):
                entrypoint.configure_tea()
                self.assertFalse((Path(directory) / "tea/config.yml").exists())
                path = Path(directory) / "tea/config.yml"
                path.parent.mkdir()
                path.write_text('{"logins": []}')
                entrypoint.configure_tea()
                self.assertEqual(path.read_text(), '{"logins": []}')

    def test_build_secret_configures_image_without_printing_token(self):
        with tempfile.TemporaryDirectory() as directory:
            secret = Path(directory) / "secret"
            secret.write_text("fake-build-secret\n")
            result = subprocess.run(
                [sys.executable, str(Path(__file__).parent / "agent-entrypoint"),
                 "--configure-from", str(secret)],
                env=dict(os.environ, XDG_CONFIG_HOME=directory, GITEA_URL="http://forge.lan:3000"),
                capture_output=True, text=True, check=True,
            )
            self.assertNotIn("fake-build-secret", result.stdout + result.stderr)
            config = json.loads((Path(directory) / "tea/config.yml").read_text())
            self.assertEqual(config["logins"][0]["token"], "fake-build-secret")


if __name__ == "__main__":
    unittest.main()
