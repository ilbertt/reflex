"""Reversible public delta against the unchanged v11 tensor region."""
import sys
from pathlib import Path
from unittest.mock import patch

from ...native_modality_v17 import assets
from ...native_modality_v25.guest.assets import BASE

TAG = "native-modality-v26-cpu-evidence"
RELEASE = f"https://github.com/ilbertt/reflex/releases/download/{TAG}"
ELF, UEFI, BUNDLE = "reflex-v26.elf", "reflex-v26-uefi.img", "reflex-v26-images.tar.gz"
META = Path(__file__).resolve().parents[1] / "results/images.json"


def main(action: str, dest: Path) -> None:
    with patch.multiple(assets, RELEASE=RELEASE, DIRECT=ELF, DISK=UEFI, BUNDLE=BUNDLE):
        if action == "pack":
            assets.pack(BASE, dest/ELF, dest/UEFI, dest/BUNDLE, dest/"images.json")
        elif action == "restore":
            assets.restore(BASE, dest, None, META)
        else:
            raise ValueError(action)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
