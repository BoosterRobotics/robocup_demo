#!/usr/bin/env python3
"""Check the shipped behavior trees without starting ROS or the motion backend."""

from graphlib import TopologicalSorter
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET


TREE_DIR = Path(__file__).resolve().parents[1] / "behavior_trees"


class BehaviorTreeTest(unittest.TestCase):
    def test_entry_points(self):
        entries = sorted(TREE_DIR.glob("*.xml"))
        self.assertIn(TREE_DIR / "game.xml", entries, "Missing default behavior tree")
        for entry in entries:
            with self.subTest(entry=entry.name):
                self.check_entry(entry)

    def check_entry(self, entry):
        # Each launch loads one entry point. Definitions in another entry must
        # never hide a missing include in this one.
        pending = [entry]
        includes = {}
        definitions = {}
        calls = {}
        while pending:
            path = pending.pop()
            if path in includes:
                continue
            try:
                root = ET.parse(path).getroot()
            except (ET.ParseError, OSError) as error:
                self.fail(f"Cannot load {path}: {error}")
            self.assertEqual(root.tag, "root", path)
            self.assertEqual(root.get("BTCPP_format"), "4", path)
            includes[path] = []
            for include in root.findall("include"):
                self.assertTrue(include.get("path"), f"Empty include in {path}")
                target = (path.parent / include.get("path")).resolve()
                includes[path].append(target)
                pending.append(target)

            for tree in root.findall("BehaviorTree"):
                name = tree.get("ID")
                self.assertTrue(name, f"Missing BehaviorTree ID in {path}")
                self.assertNotIn(name, definitions, f"Duplicate tree {name} in {path}")
                self.assertEqual(len(tree), 1, f"{name} needs exactly one root node in {path}")
                definitions[name] = path
                calls[name] = [node.get("ID") for node in tree.iter("SubTree")]

        # BrainTree::init always creates MainTree, including for demo trees.
        self.assertIn("MainTree", definitions)
        for caller, targets in calls.items():
            for target in targets:
                self.assertIn(target, definitions, f"Unresolved call from {caller} in {definitions[caller]}")

        # Shared includes are valid, but cycles can recurse indefinitely.
        TopologicalSorter(includes).prepare()
        TopologicalSorter(calls).prepare()


if __name__ == "__main__":
    unittest.main()
