"""Unit tests for the stdlib-only local dev/dashboard/worker CLI launcher."""

from __future__ import annotations

import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from worker import dev


class DevCliTests(unittest.TestCase):
    def test_detect_host_profile_handles_mac_wsl_and_pc(self):
        self.assertEqual(dev.detect_host_profile(platform_name="darwin", env={}), "mac")
        self.assertEqual(
            dev.detect_host_profile(platform_name="linux", env={"WSL_DISTRO_NAME": "Ubuntu"}),
            "wsl",
        )
        self.assertEqual(
            dev.detect_host_profile(
                platform_name="linux",
                env={},
                proc_version="Linux version 5.15.153.1-microsoft-standard-WSL2",
            ),
            "wsl",
        )
        self.assertEqual(
            dev.detect_host_profile(platform_name="linux", env={}, proc_version="Linux version 6.8.0-generic"),
            "pc",
        )
        self.assertEqual(dev.detect_host_profile(platform_name="win32", env={}), "pc")

    def test_parse_dotenv_file_handles_quotes_exports_and_comments(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "\n".join([
                    "# comment line",
                    "STORAGE_MODE=local",
                    'WORKER_TOKEN="secret-token" # trailing comment ignored inside quotes',
                    "export PUBLIC_BASE_URL='http://192.168.0.10:8000'",
                    "LOCAL_WORKER_DEVICE=mps  # inline comment",
                    "INVALID_LINE_WITHOUT_EQUALS",
                ]),
                encoding="utf-8",
            )
            parsed = dev.parse_dotenv_file(env_path)
            self.assertEqual(parsed["STORAGE_MODE"], "local")
            self.assertEqual(parsed["WORKER_TOKEN"], "secret-token")
            self.assertEqual(parsed["PUBLIC_BASE_URL"], "http://192.168.0.10:8000")
            self.assertEqual(parsed["LOCAL_WORKER_DEVICE"], "mps")
            self.assertNotIn("INVALID_LINE_WITHOUT_EQUALS", parsed)

            # Quoted values without trailing text strip quotes cleanly.
            env_path.write_text('WORKER_TOKEN="quoted-token"\n', encoding="utf-8")
            self.assertEqual(dev.parse_dotenv_file(env_path)["WORKER_TOKEN"], "quoted-token")

    def test_build_dashboard_env_local_and_precedence(self):
        env, bind_host = dev.build_dashboard_env(
            profile="local",
            host="127.0.0.1",
            port=8000,
            dotenv={"WORKER_TOKEN": "from-dotenv", "AUTH_MODE": "local"},
            base_env={"WORKER_TOKEN": "from-shell"},
        )
        self.assertEqual(bind_host, "127.0.0.1")
        self.assertEqual(env["WORKER_TOKEN"], "from-shell")
        self.assertEqual(env["PUBLIC_BASE_URL"], "http://127.0.0.1:8000")
        self.assertEqual(env["STORAGE_MODE"], "local")
        self.assertEqual(env["WORKER_DEFAULT_TARGET"], "windows")
        self.assertIn(str(dev.REPO_ROOT), env["PYTHONPATH"].split(os.pathsep))

    def test_build_dashboard_env_lan_binds_all_interfaces_and_sets_lan_public_url(self):
        env, bind_host = dev.build_dashboard_env(
            profile="lan",
            host="127.0.0.1",
            port=8080,
            dotenv={},
            base_env={},
            lan_ip="192.168.1.42",
        )
        self.assertEqual(bind_host, "0.0.0.0")
        self.assertEqual(env["PUBLIC_BASE_URL"], "http://192.168.1.42:8080")
        self.assertEqual(env["WORKER_TOKEN"], dev.DEFAULT_WORKER_TOKEN)

    def test_build_dashboard_env_spot_sets_oci_config_file_and_cloud_target(self):
        dotenv = {
            "STORAGE_MODE": "local",
            "WORKER_DEFAULT_TARGET": "local",
            "OCI_NAMESPACE": "ns",
            "OCI_BUCKET_NAME": "bucket",
            "GCP_PROJECT_ID": "proj",
            "GCP_BATCH_IMAGE_URI": "asia-northeast3-docker.pkg.dev/proj/repo/worker:v1",
            "GCP_WORKER_SA_EMAIL": "worker@proj.iam.gserviceaccount.com",
            "GCP_SA_JSON_B64": "e30=",
        }
        env, bind_host = dev.build_dashboard_env(
            profile="spot",
            host="127.0.0.1",
            port=8000,
            dotenv=dotenv,
            base_env={},
        )
        self.assertEqual(bind_host, "127.0.0.1")
        self.assertEqual(env["STORAGE_MODE"], "oci")
        self.assertEqual(env["OCI_AUTH_MODE"], "config_file")
        self.assertEqual(env["WORKER_DEFAULT_TARGET"], "gcp")
        self.assertEqual(dev.validate_spot_environment(env), [])

    def test_validate_spot_environment_reports_missing_settings(self):
        missing = dev.validate_spot_environment({"STORAGE_MODE": "local"})
        self.assertTrue(any("STORAGE_MODE=oci" in item for item in missing))
        self.assertTrue(any("OCI_NAMESPACE" in item for item in missing))
        self.assertTrue(any("GCP Spot" in item for item in missing))

        valid_tencent = {
            "STORAGE_MODE": "oci",
            "OCI_NAMESPACE": "ns",
            "OCI_BUCKET_NAME": "bkt",
            "TENCENT_IMAGE_ID": "img-1",
            "TENCENT_CONTAINER_IMAGE": "ccr.ccs.tencentyun.com/ns/worker:v1",
            "TENCENT_VPC_ID": "vpc-1",
            "TENCENT_SUBNET_ID": "subnet-1",
            "TENCENT_SECRET_ID": "id",
            "TENCENT_SECRET_KEY": "key",
        }
        self.assertEqual(dev.validate_spot_environment(valid_tencent), [])

    def test_build_worker_argv_presets_for_mac_pc_and_wsl(self):
        mac_argv, mac_profile = dev.build_worker_argv(
            profile="mac",
            dotenv={"WORKER_TOKEN": "tok-1"},
            base_env={},
            hostname="mbp",
        )
        self.assertEqual(mac_profile, "mac")
        self.assertIn("mps", mac_argv)
        self.assertIn("mac-mbp", mac_argv)
        self.assertIn("tok-1", mac_argv)
        self.assertNotIn("--gpu-name", mac_argv)

        pc_argv, pc_profile = dev.build_worker_argv(
            profile="pc",
            backend_url="http://192.168.0.5:8000/",
            allow_http=True,
            dotenv={},
            base_env={},
            detected_gpu_name="NVIDIA GeForce RTX 4060 Ti",
            hostname="desktop",
        )
        self.assertEqual(pc_profile, "pc")
        self.assertIn("http://192.168.0.5:8000", pc_argv)
        self.assertIn("cuda:0", pc_argv)
        self.assertIn("pc-desktop", pc_argv)
        self.assertIn("NVIDIA GeForce RTX 4060 Ti", pc_argv)
        self.assertIn("--allow-http", pc_argv)

        wsl_argv, wsl_profile = dev.build_worker_argv(
            profile="auto",
            dotenv={},
            base_env={},
            detected_profile="wsl",
            detected_gpu_name="NVIDIA GeForce RTX 4070",
            hostname="winbox",
        )
        self.assertEqual(wsl_profile, "wsl")
        self.assertIn("cuda:0", wsl_argv)
        self.assertIn("wsl-winbox", wsl_argv)

    def test_build_uvicorn_command_adds_oci_extra_only_for_oci_storage(self):
        local_cmd = dev.build_uvicorn_command(
            bind_host="127.0.0.1",
            port=8000,
            reload=True,
            storage_mode="local",
            uv_bin="/usr/local/bin/uv",
        )
        self.assertNotIn("--extra", local_cmd)
        self.assertIn("--reload", local_cmd)

        oci_cmd = dev.build_uvicorn_command(
            bind_host="127.0.0.1",
            port=8000,
            reload=False,
            storage_mode="oci",
            uv_bin="/usr/local/bin/uv",
        )
        extra_idx = oci_cmd.index("--extra")
        self.assertEqual(oci_cmd[extra_idx + 1], "oci")
        self.assertNotIn("--reload", oci_cmd)

    def test_main_worker_rejects_non_loopback_http_without_allow_http(self):
        stderr = io.StringIO()
        with mock.patch("sys.stderr", stderr):
            rc = dev.main_worker(["--option", "pc", "--backend-url", "http://192.168.0.20:8000"])
        self.assertEqual(rc, 1)
        self.assertIn("--allow-http", stderr.getvalue())

    def test_main_worker_accepts_option_alias_and_calls_poll_agent(self):
        captured: dict[str, object] = {}

        def _fake_poll_agent(argv):
            captured["argv"] = list(argv)
            return 0

        with (
            mock.patch.object(dev, "poll_agent_main", side_effect=_fake_poll_agent),
            mock.patch.object(dev, "detect_nvidia_gpu_name", return_value="RTX 4060"),
            mock.patch.object(dev, "_resolve_env_file", return_value=None),
        ):
            rc = dev.main_worker(["--option", "pc", "--once"])
        self.assertEqual(rc, 0)
        argv = captured["argv"]
        assert isinstance(argv, list)
        self.assertIn("cuda:0", argv)
        self.assertIn("--once", argv)
        self.assertIn("RTX 4060", argv)

    def test_main_dashboard_spot_fails_fast_when_credentials_missing(self):
        stderr = io.StringIO()
        with (
            mock.patch.object(dev, "_resolve_env_file", return_value=None),
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch("sys.stderr", stderr),
        ):
            rc = dev.main_dashboard(["--option", "spot", "--no-db"])
        self.assertEqual(rc, 2)
        self.assertIn("OCI_NAMESPACE", stderr.getvalue())

    def test_main_dev_launches_api_and_worker_for_local_and_skips_worker_for_spot(self):
        launched: list[list[dev.ManagedCommand]] = []

        def _fake_run(commands, *, wait_after_first_url=None):
            launched.append(list(commands))
            return 0

        with (
            mock.patch.object(dev, "_resolve_env_file", return_value=None),
            mock.patch.object(dev, "ensure_local_postgres"),
            mock.patch.object(dev, "ensure_frontend_dist"),
            mock.patch.object(dev, "run_managed_commands", side_effect=_fake_run),
        ):
            rc_local = dev.main_dev(["--option", "mac"])
        self.assertEqual(rc_local, 0)
        self.assertEqual([cmd.name for cmd in launched[-1]], ["api", "worker"])
        self.assertIn("mps", launched[-1][1].argv)

        spot_env = {
            "OCI_NAMESPACE": "ns",
            "OCI_BUCKET_NAME": "bkt",
            "GCP_PROJECT_ID": "proj",
            "GCP_BATCH_IMAGE_URI": "img",
            "GCP_WORKER_SA_EMAIL": "sa@proj.iam.gserviceaccount.com",
            "GCP_SA_JSON_B64": "e30=",
        }
        with (
            mock.patch.object(dev, "_resolve_env_file", return_value=None),
            mock.patch.object(dev, "ensure_local_postgres"),
            mock.patch.object(dev, "ensure_frontend_dist"),
            mock.patch.object(dev, "run_managed_commands", side_effect=_fake_run),
            mock.patch.dict(os.environ, spot_env, clear=False),
        ):
            rc_spot = dev.main_dev(["--option", "spot"])
            rc_spot_hybrid = dev.main_dev(["--option", "spot", "--with-worker"])
        self.assertEqual(rc_spot, 0)
        self.assertEqual([cmd.name for cmd in launched[-2]], ["api"])
        self.assertEqual(rc_spot_hybrid, 0)
        self.assertEqual([cmd.name for cmd in launched[-1]], ["api", "worker"])


if __name__ == "__main__":
    unittest.main()
