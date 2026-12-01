"""Static checks on the console page (the dynamic checks live in test_console_server).

The page is served from the same origin the vault UI runs on, so a markup sink
is a credential-theft primitive, not a cosmetic bug. These tests read the
template directly: they fail if someone reintroduces `innerHTML`, or pulls a
script/style/frame from another host.
"""
import re
import unittest

from kislap.console.server import INDEX_HTML


class TestConsolePage(unittest.TestCase):
    def test_the_page_has_no_markup_sink(self):
        # Assignments only: the comment that explains why textContent is used
        # may mention the word.
        self.assertNotIn(".innerHTML", INDEX_HTML)
        self.assertNotIn(".outerHTML", INDEX_HTML)
        self.assertNotIn("insertAdjacentHTML", INDEX_HTML)
        self.assertNotIn("document.write", INDEX_HTML)
        self.assertIn("textContent", INDEX_HTML)

    def test_no_external_script_style_or_frame(self):
        for match in re.finditer(r"<(script|style|iframe|link)\b([^>]*)>", INDEX_HTML):
            tag, attrs = match.group(1), match.group(2)
            self.assertNotIn("src=", attrs, tag)
            self.assertNotIn("href=", attrs, tag)

    def test_the_token_comes_from_the_fragment_not_the_query(self):
        # A query string is sent to the server and can land in a Referer; the
        # fragment is not. The page must read location.hash.
        self.assertIn("location.hash", INDEX_HTML)
        self.assertNotIn("location.search", INDEX_HTML)
        self.assertIn("sessionStorage", INDEX_HTML)

    def test_every_api_call_sends_the_token_header(self):
        self.assertIn("X-Kislap-Token", INDEX_HTML)
        # One api() helper, so no call can bypass the header.
        self.assertEqual(INDEX_HTML.count("async function api("), 1)
        self.assertNotIn("fetch('/api", INDEX_HTML)


if __name__ == "__main__":
    unittest.main()
