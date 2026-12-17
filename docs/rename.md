# Pantheon is now Moltra

This engine was called Pantheon until December 2026. The old repository,
https://github.com/dcherrera/Pantheon, is archived (read-only); this repository has its full
history (same commits, same authors).

## Why the rename
"Pantheon" turned out to be a registered trademark of an unrelated software company. We renamed
the engine to Moltra to avoid confusion. Nothing else changed: same code, same licence, same people.

## If you use Pantheon
- Clone: `git remote set-url origin https://github.com/dcherrera/Moltra.git`
- The code still uses the old names in places (the `pantheon` command, `~/.pantheon`, `PANTHEON_*`).
  The rename lands in steps, and the old names keep working through the transition.
- Installs keep working: the catalog, state directory and LAN discovery stay compatible.
- Open pull requests: please reopen them against Moltra.
