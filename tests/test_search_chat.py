"""Tests for full-CSV lookup, multi-match averaging, diet filters, dedupe, and edge cases.

Run with:
    python -m unittest tests/test_search_chat.py -v
Set INDEX_DIR (and optionally LOOKUP_DB) to test against the larger search index.
"""

import unittest

from server.app import ChatRequest, Message, chat
from server.retrieval import canonical_name, load_all


class TestSearchChat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_all()

    def _ask(self, text: str, k: int = 5) -> dict:
        req = ChatRequest(messages=[Message(role="user", content=text)], k=k)
        return chat(req)

    def _assert_distinct_and_excluded(self, resp: dict, expected_k: int = 5) -> None:
        matched = resp["matched_recipes"]
        recs = resp["results"]
        self.assertEqual(len(recs), expected_k)
        matched_ids = {m["id"] for m in matched if m.get("id") is not None}
        matched_canon = {canonical_name(m["name"]) for m in matched}
        seen_rec_canon = set()
        for r in recs:
            self.assertNotIn(r.get("id"), matched_ids, f"Matched recipe leaked: {r['name']}")
            cn = canonical_name(r["name"])
            self.assertNotIn(cn, matched_canon, f"Near-dup of matched leaked: {r['name']}")
            self.assertNotIn(cn, seen_rec_canon, f"Duplicate rec name: {r['name']}")
            seen_rec_canon.add(cn)

    def _print_output(self, label: str, resp: dict) -> None:
        print(f"\n--- {label} ---")
        print(f"query: {resp['query']}")
        print(resp["reply"])

    def test_dosa(self):
        resp = self._ask("dosa")
        self._print_output("dosa", resp)
        self.assertGreater(len(resp["matched_recipes"]), 0)
        self._assert_distinct_and_excluded(resp)

    def test_recipes_similar_to_dosa(self):
        resp_short = self._ask("dosa")
        resp = self._ask("recipes similar to dosa")
        self._print_output("recipes similar to dosa", resp)
        self.assertEqual(resp["query"]["name"].lower(), "dosa")
        self.assertEqual(
            [m["id"] for m in resp["matched_recipes"]],
            [m["id"] for m in resp_short["matched_recipes"]],
        )
        self.assertEqual(
            [r["id"] for r in resp["results"]],
            [r["id"] for r in resp_short["results"]],
        )

    def test_burger(self):
        resp = self._ask("burger")
        self._print_output("burger", resp)
        self.assertGreater(len(resp["matched_recipes"]), 0)
        self._assert_distinct_and_excluded(resp)

    def test_vegetarian_burger(self):
        resp = self._ask("vegetarian burger")
        self._print_output("vegetarian burger", resp)
        self.assertEqual(resp["query"]["filters"], ["vegetarian"])
        self.assertGreater(len(resp["matched_recipes"]), 0)
        self._assert_distinct_and_excluded(resp)
        for recipe in resp["results"]:
            self.assertIn("vegetarian", recipe["search_terms"])

    def test_solo_low_ingredient_match(self):
        resp = self._ask("'Instant' Mini Lemon Tarts")
        self._print_output("solo low-ingredient", resp)
        self.assertEqual(resp["results"], [])
        self.assertEqual(len(resp["matched_recipes"]), 1)
        self.assertTrue(resp["query"].get("low_ingredients"))
        self.assertIn("more ingredients", resp["reply"].lower())

    def test_unknown_dish_asks_for_ingredients(self):
        resp = self._ask("zxqplorb")
        self._print_output("unknown dish (zxqplorb)", resp)
        self.assertEqual(resp["results"], [])
        self.assertEqual(resp["matched_recipes"], [])
        self.assertTrue(resp["query"].get("not_found"))
        self.assertIn("ingredients", resp["reply"].lower())


if __name__ == "__main__":
    unittest.main()
