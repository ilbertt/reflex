"""Use the v17 delta media format with v23 release metadata."""
from pathlib import Path
import sys
from unittest.mock import patch
from ...native_modality_v17 import assets

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent/'native_modality_v11/.runs/release/reflex-v11.elf'
TAG = 'native-modality-v23-evidence'
URL = 'https://github.com/ilbertt/reflex/releases/download/'+TAG
ELF, UEFI, BUNDLE = 'reflex-v23.elf', 'reflex-v23-uefi.img', 'reflex-v23-images.tar.gz'


def main(action, dest):
    with patch.multiple(assets, RELEASE=URL, DIRECT=ELF, DISK=UEFI, BUNDLE=BUNDLE):
        if action == 'pack':
            assets.pack(BASE, dest/ELF, dest/UEFI, dest/BUNDLE, dest/'images.json')
        elif action == 'restore':
            assets.restore(BASE, dest, None, ROOT/'results/images.json')
        else:
            raise ValueError(action)


if __name__ == '__main__':
    main(sys.argv[1], Path(sys.argv[2]))
