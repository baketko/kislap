"""Contract tests for the sandbox tiers (kislap.sandbox.tiers).

The tier model is a **policy**, so the tests are about the policy: what a
tier allows, what it refuses, and that the refusal happens *before* the
command runs.
"""
import os
import shutil
import sys
import tempfile
import unittest

from kislap.sandbox.tiers import (
    DEAD_PROXY,
    MIN_ADDRESS_SPACE,
    NETWORK_BINARIES,
    T0,
    T1,
    T2,
    TIERS,
    PolicyError,
    apply_network_policy,
    binary_name,
    check_command,
    check_path,
    check_url,
    describe_all,
    resolve_tier,
    run_in_tier,
    run_with_tier,
    tier_prompt,
    with_limits,
    with_workspace,
)


class TestResolve(unittest.TestCase):
    def test_every_tier_resolves(self):
        for name in TIERS:
            self.assertEqual(resolve_tier(name).name, name)

    def test_an_unknown_tier_is_an_error(self):
        with self.assertRaises(PolicyError):
            resolve_tier("t9")

    def test_the_tier_table_matches_the_contract(self):
        self.assertEqual(resolve_tier(T0).filesystem, "read_only")
        self.assertEqual(resolve_tier(T0).network, "none")
        self.assertEqual(resolve_tier(T1).filesystem, "workspace_rw")
        self.assertEqual(resolve_tier(T1).network, "allowlist")
        self.assertEqual(resolve_tier(T2).network, "full")

    def test_t2_is_not_more_restrictive_than_t1(self):
        self.assertGreater(resolve_tier(T2).timeout_s, resolve_tier(T1).timeout_s)
        self.assertGreater(resolve_tier(T2).max_output, resolve_tier(T1).max_output)

    def test_the_address_space_cap_is_at_least_the_measured_floor(self):
        # Measured on this device: an RLIMIT_AS below 4 GiB makes the
        # Python interpreter hang instead of run, so a smaller "cap" is
        # not a tighter sandbox — it is a broken one.
        for name in TIERS:
            policy = resolve_tier(name)
            self.assertGreaterEqual(policy.mem_bytes, MIN_ADDRESS_SPACE)
        self.assertEqual(MIN_ADDRESS_SPACE, 4 * 1024 * 1024 * 1024)


class TestPathPolicy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.workspace = os.path.join(self.tmp, "workspace")
        os.makedirs(self.workspace, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_t0_refuses_every_write(self):
        policy = resolve_tier(T0)
        ok, reason = check_path(os.path.join(self.workspace, "a.txt"), policy)
        self.assertFalse(ok)
        self.assertIn("read-only", reason)

    def test_t1_writes_inside_the_workspace(self):
        policy = with_workspace(resolve_tier(T1), self.workspace)
        ok, _ = check_path(os.path.join(self.workspace, "a.txt"), policy)
        self.assertTrue(ok)

    def test_t1_refuses_writes_outside_the_workspace(self):
        policy = with_workspace(resolve_tier(T1), self.workspace)
        ok, reason = check_path(os.path.join(self.tmp, "outside.txt"), policy)
        self.assertFalse(ok)
        self.assertIn("outside the allowed write roots", reason)

    def test_a_write_root_cannot_be_escaped_with_dot_dot(self):
        policy = with_workspace(resolve_tier(T1), self.workspace)
        ok, _ = check_path(os.path.join(self.workspace, "..", "escape.txt"), policy)
        self.assertFalse(ok)

    def test_t2_has_no_write_root_restriction_by_default(self):
        # T2 is trusted: no root means "the working directory", like T1.
        policy = resolve_tier(T2)
        ok, reason = check_path("/tmp/whatever.txt", policy, base=self.workspace)
        self.assertFalse(ok)
        self.assertIn("outside the workspace", reason)

    def test_a_symlink_cannot_smuggle_a_write_out_of_the_root(self):
        """`abspath` does not resolve links, so `ws/link` passed the check.

        The escape is a write through a symlink inside the workspace that
        points outside it (audit S3). ``realpath`` on both sides is what
        closes it.
        """
        outside = os.path.join(self.tmp, "outside")
        os.mkdir(outside)
        link = os.path.join(self.workspace, "link")
        os.symlink(outside, link)
        policy = with_workspace(resolve_tier(T1), self.workspace)
        ok, reason = check_path(os.path.join(link, "escape.txt"), policy)
        self.assertFalse(ok)
        self.assertIn("outside the allowed write roots", reason)


class TestUrlPolicy(unittest.TestCase):
    def test_t0_has_no_network(self):
        ok, reason = check_url("https://example.com", resolve_tier(T0))
        self.assertFalse(ok)
        self.assertIn("no network access", reason)

    def test_t1_needs_an_allowlisted_host(self):
        policy = with_workspace(resolve_tier(T1), "/tmp", hosts=["example.com"])
        ok, _ = check_url("https://example.com/data", policy)
        self.assertTrue(ok)
        ok, reason = check_url("https://evil.test/data", policy)
        self.assertFalse(ok)
        self.assertIn("allowlist", reason)

    def test_a_subdomain_of_an_allowed_host_is_allowed(self):
        policy = with_workspace(resolve_tier(T1), "/tmp", hosts=["example.com"])
        ok, _ = check_url("https://api.example.com/data", policy)
        self.assertTrue(ok)

    def test_t2_can_reach_anything(self):
        ok, _ = check_url("https://example.com", resolve_tier(T2))
        self.assertTrue(ok)

    def test_a_url_without_a_host_is_refused(self):
        policy = with_workspace(resolve_tier(T1), "/tmp", hosts=["example.com"])
        ok, reason = check_url("not-a-url", policy)
        self.assertFalse(ok)
        self.assertIn("no host", reason)

    def test_only_http_urls_pass_the_allowlist(self):
        """`file://example.com/etc/passwd` had an allowlisted *host*."""
        policy = with_workspace(resolve_tier(T1), "/tmp", hosts=["example.com"])
        ok, reason = check_url("file://example.com/etc/passwd", policy)
        self.assertFalse(ok)
        self.assertIn("http", reason)
        ok, _ = check_url("https://example.com/data", policy)
        self.assertTrue(ok)


class TestEnvironment(unittest.TestCase):
    def test_t0_points_the_proxy_at_a_dead_port(self):
        env = apply_network_policy({"http_proxy": "http://live:8080"}, resolve_tier(T0))
        self.assertEqual(env["http_proxy"], DEAD_PROXY)
        self.assertEqual(env["no_proxy"], "")

    def test_t0_points_the_uppercase_proxy_at_a_dead_port_too(self):
        env = apply_network_policy({"HTTP_PROXY": "http://live:8080"}, resolve_tier(T0))
        self.assertEqual(env["HTTP_PROXY"], DEAD_PROXY)

    def test_t1_keeps_the_environment_proxy(self):
        env = apply_network_policy({"http_proxy": "http://live:8080"}, resolve_tier(T1))
        self.assertEqual(env["http_proxy"], "http://live:8080")

    def test_secrets_are_scrubbed_at_every_tier(self):
        for name in TIERS:
            env = apply_network_policy({"OPENAI_API_KEY": "x", "SAFE": "y"},
                                       resolve_tier(name))
            self.assertNotIn("OPENAI_API_KEY", env)
            self.assertEqual(env["SAFE"], "y")


class TestCommandPolicy(unittest.TestCase):
    def test_t0_refuses_network_binaries(self):
        ok, reason = check_command(["curl", "https://example.com"], resolve_tier(T0))
        self.assertFalse(ok)
        self.assertIn("no network access", reason)

    def test_t1_allows_network_binaries(self):
        ok, _ = check_command(["curl", "https://example.com"], resolve_tier(T1))
        self.assertTrue(ok)

    def test_a_shell_string_is_refused(self):
        with self.assertRaises(TypeError):
            check_command("ls; rm -rf /", resolve_tier(T1))

    def test_an_empty_command_is_refused(self):
        ok, reason = check_command([], resolve_tier(T1))
        self.assertFalse(ok)

    def test_binary_name(self):
        self.assertEqual(binary_name(["/usr/bin/python3", "-c", "x"]), "python3")

    def test_the_denylist_is_not_empty(self):
        self.assertIn("curl", NETWORK_BINARIES)


class TestRunning(unittest.TestCase):
    def test_a_denied_command_never_runs(self):
        run = run_in_tier(["curl", "https://example.com"], resolve_tier(T0))
        self.assertTrue(run.denied)
        self.assertEqual(run.returncode, -1)
        self.assertIn("no network access", run.stderr)

    def test_a_t0_command_runs(self):
        run = run_in_tier([sys.executable, "-c", "print('hello')"], resolve_tier(T0))
        self.assertFalse(run.denied)
        self.assertEqual(run.returncode, 0)
        self.assertIn("hello", run.stdout)

    def test_t0_denies_a_write_binary(self):
        """T0's "untrusted inspection" claim needs the write denylist on.

        It was off, so `rm -rf` was allowed at the tier that claims to be the
        read-only one (audit S2). The denylist is not a filesystem jail — an
        interpreter can still write — but it should stop the accident.
        """
        run = run_in_tier(["rm", "-rf", "/tmp/kislap-nope"], resolve_tier(T0))
        self.assertTrue(run.denied)
        self.assertIn("does not allow writes", run.stderr)

    def test_t0_still_runs_an_interpreter(self):
        run = run_in_tier([sys.executable, "-c", "print('ok')"], resolve_tier(T0))
        self.assertFalse(run.denied)
        self.assertEqual(run.returncode, 0)

    def test_the_tier_limits_the_runtime(self):
        policy = with_limits(resolve_tier(T1), timeout_s=0.5)
        run = run_in_tier([sys.executable, "-c", "import time; time.sleep(5)"], policy)
        self.assertTrue(run.result.timed_out)

    def test_run_with_tier(self):
        run = run_with_tier([sys.executable, "-c", "print(1)"], T2)
        self.assertEqual(run.returncode, 0)

    def test_to_json(self):
        blob = run_with_tier([sys.executable, "-c", "print(1)"], T1).to_json()
        self.assertEqual(blob["tier"], "t1")
        self.assertIn("stdout", blob)


class TestDescription(unittest.TestCase):
    def test_every_tier_is_described(self):
        described = describe_all()
        self.assertEqual(len(described), 3)
        self.assertEqual({d["tier"] for d in described}, set(TIERS))

    def test_the_prompt_states_the_tier(self):
        prompt = tier_prompt(resolve_tier(T0))
        self.assertIn("tier t0", prompt)
        self.assertIn("no network access", prompt)

    def test_the_prompt_names_the_allowed_hosts(self):
        policy = with_workspace(resolve_tier(T1), "/tmp", hosts=["example.com"])
        prompt = tier_prompt(policy)
        self.assertIn("example.com", prompt)

    def test_the_prompt_does_not_claim_a_child_is_contained(self):
        """T1's allowlist is not enforced on a command (audit S4).

        Telling the model "network limited to example.com" is a lie it can
        check by running ``curl``: the environment is inherited untouched.
        """
        policy = with_workspace(resolve_tier(T1), "/tmp", hosts=["example.com"])
        prompt = tier_prompt(policy)
        self.assertIn("harness", prompt)
        self.assertNotIn("network limited to", prompt)


if __name__ == "__main__":
    unittest.main()
