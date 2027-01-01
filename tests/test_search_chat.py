"""Tests for generic dish lookup, diet filters, and unknown-dish handling.

Run with:
    python -m unittest tests/test_search_chat.py -v
Set INDEX_DIR to test against the larger search index (otherwise falls back to 10k).
"""

import unittest

from server.app import ChatRequest, Message, chat
from server.retrieval import load_all


class TestSearchChat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_all()

    def _ask(self, text: str, k: int = 5) -> dict:
        req = ChatRequest(messages=[Message(role="user", content=text)], k=k)
        return chat(req)

    def _print_output(self, label: str, resp: dict) -> None:
        print(f"\n--- {label} ---")
        print(f"query: {resp['query']}")
        print(resp["reply"])

    def test_dosa(self):
        resp = self._ask("dosa")
        self._print_output("dosa", resp)
        self.assertEqual(len(resp["results"]), 5)
        self.assertIn("matched_recipe", resp["query"])
        self.assertIn("dosa", resp["query"]["matched_recipe"].lower())
        self.assertEqual(resp["results"][0]["name"], resp["query"]["matched_recipe"])
        self.assertEqual(resp["results"][0]["score"], 1.0)

    def test_recipes_similar_to_dosa(self):
        resp_short = self._ask("dosa")
        resp = self._ask("recipes similar to dosa")
        self._print_output("recipes similar to dosa", resp)
        self.assertEqual(resp["query"]["name"].lower(), "dosa")
        self.assertEqual(resp["results"][0]["name"], resp_short["results"][0]["name"])
        self.assertEqual(
            [r["id"] for r in resp["results"]],
            [r["id"] for r in resp_short["results"]],
        )

    def test_burger(self):
        resp = self._ask("burger")
        self._print_output("burger", resp)
        self.assertEqual(len(resp["results"]), 5)
        self.assertIn("matched_recipe", resp["query"])
        self.assertIn("burger", resp["query"]["matched_recipe"].lower())
        self.assertEqual(resp["results"][0]["name"], resp["query"]["matched_recipe"])
        self.assertEqual(resp["results"][0]["score"], 1.0)

    def test_vegetarian_burger(self):
        resp = self._ask("vegetarian burger")
        self._print_output("vegetarian burger", resp)
        self.assertEqual(resp["query"]["filters"], ["vegetarian"])
        self.assertEqual(len(resp["results"]), 5)
        self.assertIn("matched_recipe", resp["query"])
        self.assertEqual(resp["results"][0]["name"], resp["query"]["matched_recipe"])
        for recipe in resp["results"]:
            self.assertIn("vegetarian", recipe["search_terms"])

    def test_unknown_dish_asks_for_ingredients(self):
        resp = self._ask("zxqplorb")
        self._print_output("unknown dish (zxqplorb)", resp)
        self.assertEqual(resp["results"], [])
        self.assertTrue(resp["query"].get("not_found"))
        self.assertIn("ingredients", resp["reply"].lower())


if __name__ == "__main__":
    unittest.main()
