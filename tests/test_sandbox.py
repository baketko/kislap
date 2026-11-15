"""Tests for the T0 sandbox: rlimits, timeout, env scrub, truncation, cwd."""
import os
import sys
import unittest

from kislap.sandbox.t0 import run, scrub_env
from kislap.testkit import clean_tmp, make_tmp


class TestSandboxT0(unittest.TestCase):
    def test_echo(self):
        r = run(["echo", "hello"])
        self.assertEqual(r.returncode, 0)
        self.assertEqual(r.stdout.strip(), "hello")
        self.assertFalse(r.truncated)

    def test_rejects_shell_string(self):
        with self.assertRaises(TypeError):
            run("echo hi")  # type: ignore[arg-type]

    def test_timeout(self):
        r = run(["sleep", "5"], timeout=1.0, cpu_seconds=10)
        self.assertTrue(r.timed_out)
        self.assertLess(r.duration_s, 4.0)

    def test_cpu_limit(self):
        r = run([sys.executable, "-c", "while True: pass"], timeout=10.0, cpu_seconds=1)
        self.assertNotEqual(r.returncode, 0)
        self.assertLess(r.duration_s, 8.0)

    def test_env_scrub(self):
        env = dict(os.environ)
        env["KAGGLE_KEY"] = "should-be-scrubbed"
        r = run(
            [
                sys.executable,
                "-c",
                "import os; print(os.environ.get('KAGGLE_KEY', 'MISSING'))",
            ],
            env=env,
            timeout=30,
        )
        self.assertEqual(r.stdout.strip(), "MISSING")

    def test_scrub_env_function(self):
        out = scrub_env({"KAGGLE_KEY": "x", "HF_TOKEN": "y", "SAFE_VAR": "z"})
        self.assertNotIn("KAGGLE_KEY", out)
        self.assertNotIn("HF_TOKEN", out)
        self.assertEqual(out.get("SAFE_VAR"), "z")
        self.assertIn("PATH", out)

    def test_scrub_env_suffix_secrets(self):
        # Names that only *look* secret-ish must be dropped too.
        out = scrub_env(
            {
                "MY_API_KEY": "a",
                "SOME_TOKEN": "b",
                "DB_PASSWORD": "c",
                "SERVICE_CREDENTIALS": "d",
                "KEYBOARD_LAYOUT": "e",  # must survive (prefix, not suffix)
            }
        )
        self.assertNotIn("MY_API_KEY", out)
        self.assertNotIn("SOME_TOKEN", out)
        self.assertNotIn("DB_PASSWORD", out)
        self.assertNotIn("SERVICE_CREDENTIALS", out)
        self.assertEqual(out.get("KEYBOARD_LAYOUT"), "e")

    def test_output_truncation(self):
        r = run([sys.executable, "-c", "print('x' * 50000)"], max_output=1000, timeout=30)
        self.assertTrue(r.truncated)
        self.assertLessEqual(len(r.stdout), 1200)

    def test_cwd(self):
        # Compare identity (dev+inode), not path strings: on this device /tmp and
        # the cache dir are the same mount reachable via two paths.
        tmp = make_tmp()
        try:
            code = "import os; s = os.stat('.'); print(s.st_dev, s.st_ino)"
            r = run([sys.executable, "-c", code], cwd=tmp)
            dev, ino = r.stdout.strip().split()
            st = os.stat(tmp)
            self.assertEqual((int(dev), int(ino)), (st.st_dev, st.st_ino))
        finally:
            clean_tmp(tmp)

    def test_file_size_limit(self):
        tmp = make_tmp()
        try:
            code = "open('big.bin','wb').write(b'0'*5_000_000); print('WROTE')"
            r = run(
                [sys.executable, "-c", code],
                cwd=tmp,
                timeout=30,
                fsize_bytes=1_000_000,
            )
            self.assertNotEqual(r.returncode, 0)
        finally:
            clean_tmp(tmp)


if __name__ == "__main__":
    unittest.main()
