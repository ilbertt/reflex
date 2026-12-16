"""Keep the v24 prompts, driver, review and scoring. Swap controller and machine."""
from unittest.mock import patch
from ..native_modality_v24 import evaluate as old, replay
from .session import Session
from .wire import Machine


if __name__=='__main__':
    import sys
    with patch.multiple(old,Machine=Machine,Session=Session),patch.multiple(replay,Machine=Machine,Session=Session):
        if sys.argv[1]=='replay':
            from pathlib import Path
            replay.replay(*(Path(x) for x in sys.argv[2:]))
        else:
            old.main()
