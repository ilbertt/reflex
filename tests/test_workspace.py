import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from reflex import workspace
from experiments.native_modality_v16 import desktop
from experiments.native_modality_v16.storage import disk


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name) / "personal.raw"
        self.terminal = SimpleNamespace(command=["qemu", "-machine", "q35", "-nic", "none"])

    def test_existing_entry_points_share_the_implementation(self):
        self.assertIs(desktop.main, workspace.main)
        self.assertIs(disk.create, workspace.create)
        self.assertIs(disk.attach, workspace.attach)

    def test_new_and_existing(self):
        disk.create(self.path)
        self.assertEqual(self.path.stat().st_size, 4194304)
        with self.assertRaises(FileExistsError):
            workspace.create(self.path)
        disk.attach(self.terminal, self.path)
        self.assertEqual(self.terminal.command[2:5], ["pc", "-nic", "none"])
        self.assertIn("ide-hd,drive=rxdata,bus=ide.0,unit=0", self.terminal.command)

    def test_reject_other_files_before_attachment(self):
        initial = self.terminal.command.copy()
        self.path.write_bytes(b"other")
        for size in (5, workspace.SIZE):
            with self.path.open("r+b") as f:
                f.truncate(size)
            with self.assertRaises(ValueError):
                workspace.attach(self.terminal, self.path)
        self.assertEqual(self.terminal.command, initial)

    def test_reject_links_and_drive_option_separators(self):
        workspace.create(self.path)
        link = self.path.with_name("link")
        link.symlink_to(self.path)
        with self.assertRaises(ValueError):
            workspace.attach(self.terminal, link)
        os.link(self.path, self.path.with_name("alias"))
        with self.assertRaises(ValueError):
            workspace.attach(self.terminal, self.path)
        bad = self.path.with_name("file,option")
        with self.assertRaises(ValueError):
            workspace.create(bad)
        self.assertFalse(bad.exists())

    @unittest.skipUnless(os.environ.get("REFLEX_TEST_ELF"), "set REFLEX_TEST_ELF for QEMU")
    def test_cold_restart(self):
        image = Path(os.environ["REFLEX_TEST_ELF"])
        workspace.create(self.path)
        with workspace.boot(image, self.path, display="none") as guest:
            for line in ("/table 0 1 1 4", "/row 0 9 20 1", "/row 0 23 17 1",
                         "/program 0 0 Find my largest measurement or zero for no data.",
                         "/admit 4", "/persist"):
                result = guest.request(line)
                self.assertTrue(result[-1].startswith("DONE 0 "), result)
            self.assertIn("DISK16 1 1 0 57416 0", result)
        with workspace.boot(image, self.path, display="none") as guest:
            rows = guest.request("/jobs")
            job = next(line for line in rows if line.startswith("JOB16 0 "))
            self.assertEqual(job.split()[7:9], ["23", "0"])
            scheduler = next(line for line in rows if line.startswith("SCHED16 "))
            self.assertEqual(scheduler.split()[3:5], ["0", "0"])


if __name__ == "__main__":
    unittest.main()
