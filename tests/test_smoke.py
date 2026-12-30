import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from smoke.halo_split_step import Settings, gaussian, norm2, operators, run_smoke, step

ROOT = Path(__file__).resolve().parent.parent


class SmokeTests(unittest.TestCase):
    def test_reference_conservation_and_free_mode(self):
        report = run_smoke()
        self.assertTrue(report["passed"], report)
        self.assertFalse(report["historical_notebook_validated"])
        self.assertEqual(report["grid_shape"], [12] * 4)
        self.assertEqual(len(report["checks"]), 5)
        for check in report["checks"].values():
            self.assertLessEqual(check["error"], check["tolerance"])

    def test_compact_contact_and_normalised_packet(self):
        s = Settings()
        contact, kinetic = operators(s)
        self.assertEqual(contact.shape, (s.n,) * 4)
        self.assertAlmostEqual(contact[0, 0, 0, 0], s.strength)
        self.assertEqual(contact[0, 0, s.n // 2, 0], 0)
        self.assertAlmostEqual(contact[0, 0, s.n - 1, 0],
                               contact[s.n - 1, 0, 0, 0])
        self.assertTrue(np.all(kinetic >= 0))
        self.assertAlmostEqual(norm2(gaussian(s), s), 1.0)

    def test_potential_only_step_matches_exact_diagonal_phase(self):
        s = Settings()
        contact, _ = operators(s)
        psi = gaussian(s)
        expected = psi * np.exp(-1j * s.dt * contact / s.hbar)
        actual = step(psi, contact, 0.0, s.dt, s.hbar)
        self.assertLess(np.sqrt(norm2(actual - expected, s)), s.tolerance)

    def test_cli_report_has_settings_and_no_external_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "report.json"
            result = subprocess.run([sys.executable, "-m", "smoke.halo_split_step",
                                     "--output", str(report)], cwd=ROOT,
                                    check=True, capture_output=True, text=True)
            data = json.loads(report.read_text())
            self.assertEqual(data, json.loads(result.stdout))
            self.assertTrue(data["passed"])
            self.assertEqual(data["settings"]["mass3"], 3.0)

    def test_exact_notebook_ffmpeg_block_respects_override(self):
        # Execute ONLY the delimited discovery block with simulated PATH and
        # environment; importing the entire historical notebook would run
        # heavyweight research cells and intentional assert-False guards.
        text = (ROOT / "twoParticle_v.a.6.py").read_text()
        block = text.split("# BEGIN portable FFmpeg discovery\n", 1)[1].split(
            "# END portable FFmpeg discovery", 1)[0]
        # Replace just the import with a controlled module-like stub.
        self.assertTrue(block.startswith("import shutil\n"))
        code = block.removeprefix("import shutil\n")
        for initial, found, expected in [
            ({"IMAGEIO_FFMPEG_EXE": "/explicit/ffmpeg"}, "/path/ffmpeg", "/explicit/ffmpeg"),
            ({}, "/path/ffmpeg", "/path/ffmpeg"),
            ({}, None, None),
        ]:
            with self.subTest(initial=initial, found=found):
                env = dict(initial)
                calls = []
                stub = SimpleNamespace(which=lambda name: (calls.append(name), found)[1])
                exec(compile(code, "<ffmpeg discovery>", "exec"),
                     {"os": SimpleNamespace(environ=env), "shutil": stub})
                self.assertEqual(env.get("IMAGEIO_FFMPEG_EXE"), expected)
                self.assertEqual(calls, [] if initial else ["ffmpeg"])


if __name__ == "__main__":
    unittest.main()
