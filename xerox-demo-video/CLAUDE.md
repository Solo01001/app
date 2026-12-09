# Context for Claude sessions in this folder

The user is preparing demo videos for a client about office workflows on Xerox multifunction printers (MFPs). They speak Ukrainian, so answer in Ukrainian. Read README.md for the pipeline and commands.

## State

- Three draft videos exist: `copy2`, `scan2`, `multi`. They differ only in the device segment, which is still a placeholder.
- The user approved the faster voice for `copy2`: Piper speaker 1 (mykyta), length 0.72, NS=0.45, NW=0.6, tag `fast`. Apply the same settings to `scan2` and `multi` when you redo them.
- The first video to finish is `copy2` (two-sided copying).

## Next task: real recording from the device

The printer is at `https://10.11.12.27` on the user's local network. This machine is on that network.

1. Ask the user for the printer model, firmware version and panel language. The narration and the step labels in `script.json` must match the button names on the panel exactly.
2. Never put the admin password in chat, code or commits. Read it from environment variables (`XEROX_ADMIN_USER`, `XEROX_ADMIN_PASS`), or let the user log in themselves in a visible (headed) browser.
3. Remote Control Panel needs HTTPS and must be enabled by an administrator. In the device's web server, the usual path is Support or Home → Remote Control Panel → Configuration → Enable. Check the exact menu for the model. Only one session can be active at a time, and a person standing at the device may have to accept the request.
4. Explore the panel with Playwright (`ignoreHTTPSErrors: true`) and screenshots first. Then write `record_rcp.js`, which runs the `copy2` steps deterministically:
   - d2: open the Copy app;
   - d3: set 2-sided copying to 1→2;
   - d4: set the quantity and press Start.
   Press Start only if the user confirms that paper and originals are in place. Otherwise stop before Start and let the edit show the tap.
5. Capture the panel area as JPEG frames into `copy2/rcp/<segment>/f_00001.jpg…`, write `copy2/rcp/screens.json` (format in README.md), and put the real tap coordinates in 1024×600 screen space into `TAPS` in `render.js`. If a step takes longer than its narration, set `minDur` for that segment in `script.json`.
6. Regenerate the voiceover if the labels changed, render with `node render.js copy2 fast`, and check stills before sending the video.

Segment d1 (loading originals into the document feeder) is a physical action and stays an animation, unless the user films it on a phone.
Do not commit recordings, audio, voice models or videos; `.gitignore` already excludes them.
