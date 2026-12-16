# Live guest platform

The v24 builder extends v23 through generated includes. COM1 remains the existing console. COM2 carries private numeric requests from one client. Use an AF_UNIX socket in a private temporary directory and keep QEMU networking disabled. Possession of this socket conveys access to the guest. The frame header does not authenticate a peer.

The v14 terminal runs in the kernel on the existing privileged event loop. The guest polls COM2 between ordinary desk input and its next idle wait, draining at most 256 bytes per direction per pass. It configures 115200 baud, 8N1 with FIFOs. A request comprises two little-endian u32 words (0x34325852 and a scalar word count from 1 to 4096), then that many little-endian i32 words. The response has the same framing. Send only one outstanding request. Await COM1 readiness first. Partial bodies expire after 1500 ms of guest inactivity. Errors at the serial layer discard the partial frame. Invalid frame lengths never enter the transaction engine. On lost acknowledgments, re-read state before issuing further changes.

The checked VM operates on typed data inside the guest. The standard 800 by 600 framebuffer displays up to six columns and the latest nine rows, including text cells. Headers show field types, handles and selection. The result card reflects the generated size, location and color. The client can expose the rest of the table via the numerical view. The resident timer advances once per elapsed guest second without catching up missed time after a pause.

## Storage

Use only a dedicated new virtual disk through reflex.workspace.create and attach. The trusted v16 ATA path requires the exact 4 MiB marker and refuses uncertain writes. Live reuses the v18 three-generation CRC protocol under a separate header magic and three 129-sector slots beginning at LBA 1024, 1153 and 1282. Each Live payload has a maximum of 32 KiB. No successful Live write overlaps the old snapshot region. An interrupted write leaves the last two committed slots intact. An incompatible schema, uncertain read or corrupt nonempty volume without a viable header fences writes. CRC protects integrity against accidental damage and does not provide authenticity.

A recognized header triggers a full checked load before READY, even without COM2. Restoring a saved graph and firing future events requires neither the AI provider nor a connected client. A clean disk waits for the first Live packet. Legacy reset, rollback and power-cut commands retain their existing scope. They do not erase or revert Live generations. Keep the two workflows on separate images for interactive use.

## Boat checks

Set REFLEX_V20_STUDENT through REFLEX_V23_STUDENT to the verified student files from their live archives, TORCH_PYTHON to the CPU interpreter, and QEMU_ROM as in v23. Restore the v19 baseline and old v10/v11 .runs inputs first. From the repository root, use a fresh absolute output directory and set BASE to the verified v19 replay directory. In tmux run

    for stage in build smoke test live legacy pack; do
      bash experiments/native_modality_v24/guest/system.sh "$stage" "$OUT" "$BASE" || exit 1
    done

Smoke boots twice, fragments a binary request, sends invalid headers, expires a truncated begin, rejects a duplicate mutation, aborts a preview, commits a new title, rejects an old revision and kills an interrupted transaction. Recovery must preserve the title and legacy disk region. The test phase exercises injected interrupted writes, CRC fallback, ABI incompatibility and storage fencing in memory, then previous student tests and interruption cases. The live phase is a compatibility check for the original v23 resident model, separate from v24 external inference. The legacy phase runs retained storage, protection and concurrency checks against these new images.
