"""Offline regression tests for bounded timeout handling."""
import ast
import pathlib
import types
import unittest
from unittest.mock import Mock
import requests
import urllib.error

class TestTimeoutRecovery(unittest.TestCase):
    def setUp(self):
        source = pathlib.Path(__file__).with_name('import_historical_odds.py').read_text()
        tree = ast.parse(source)
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'fetch')
        self.once = Mock()
        self.sleep = Mock()
        ns = {'requests': requests, 'time': types.SimpleNamespace(sleep=self.sleep), 'fetch_once': self.once}
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<fetch>', 'exec'), ns)
        self.fetch = ns['fetch']

    def test_recovers_timeout(self):
        self.once.side_effect = [requests.exceptions.ReadTimeout(), b'ok']
        self.assertEqual(self.fetch('https://example.invalid'), b'ok')
        self.assertEqual(self.once.call_count, 2)
        self.sleep.assert_called_once_with(30)

    def test_bounded_retry(self):
        self.once.side_effect = requests.exceptions.ConnectTimeout()
        with self.assertRaises(requests.exceptions.ConnectTimeout):
            self.fetch('https://example.invalid')
        self.assertEqual(self.once.call_count, 3)
        self.assertEqual([x.args[0] for x in self.sleep.call_args_list], [30, 60])

    def test_no_retry_http_denial(self):
        for status in (403, 429, 503):
            self.once.reset_mock()
            self.sleep.reset_mock()
            self.once.side_effect = urllib.error.HTTPError('https://example.invalid', status, 'error', {}, None)
            with self.assertRaises(urllib.error.HTTPError):
                self.fetch('https://example.invalid')
            self.assertEqual(self.once.call_count, 1)
            self.sleep.assert_not_called()

if __name__ == '__main__':
    unittest.main()
