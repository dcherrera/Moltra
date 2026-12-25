# Moltra Local

`moltra local` turns a machine with accelerator cards (K80s, a Tenstorrent p150)
into a home inference appliance. It starts with no model, shows up on the LAN as
`pantheon-<hostname>.local` (`_moltra._tcp`, and `_pantheon._tcp` for clients from
before the rename), pairs with your apps, and installs models from a signed catalog
with settings tuned for your cards.

## Install

Build for your cards (`make USE_CUDA=1` for K80s, `make USE_TT=1` for a p150, plain
`make` for CPU) and run `./moltra local`, or install it as a service:
[deploy/local/README.md](../../deploy/local/README.md). `curl` must be installed.

```
./moltra local [--port 8400] [--catalog-url <url>] [--store <dir>] [--state-dir <dir>]
```

State and models go to `~/.moltra/local` and `~/.moltra/models`. A box set up before
the rename keeps using `~/.pantheon` in place (nothing is copied or moved) as long as
`~/.moltra` does not exist; it says so once on stderr. `--state-dir` and `--store`
override both.

With no `--catalog-url` the box uses our signed catalog at
`https://huggingface.co/TeamIDE/moltra-catalog/resolve/main/catalog.json` (signature
at `.minisig` beside it). If that fails it tries the same files at the old
`https://huggingface.co/TeamIDE/pantheon-catalog/resolve/main/catalog.json`, which
builds from before the rename read. `--catalog-url <url>` points it at a mirror (no
fallback); `--catalog-url ''` turns catalog fetches off.

## Pair

The box prints a pairing code when it starts (and in `journalctl -u moltra-local`, or
`pantheon-local` on a box still on the old unit).
On the box, `moltra local pair-code` prints the current one. It changes after use,
after 10 minutes, and after 5 wrong tries. Nothing on the network shows it.

```sh
BOX=http://pantheon-mybox.local:8400
curl -s -X POST $BOX/local/pair -d '{"code":"12345678","label":"laptop"}'
# → {"key":"pnk_…","id":"k…","role":"admin",…}   keep the key; it is shown once
KEY=pnk_…
```

Every route needs `Authorization: Bearer <key>`. Mint inference-only keys for other
clients (editors, scripts); revoke any key by id:

```sh
curl -s -H "Authorization: Bearer $KEY" -X POST $BOX/local/keys -d '{"label":"editor"}'
curl -s -H "Authorization: Bearer $KEY" $BOX/local/keys
curl -s -H "Authorization: Bearer $KEY" -X POST $BOX/local/keys/revoke -d '{"id":"k…"}'
```

## Box identity

The box makes an Ed25519 identity key once (`box_identity.key` in the state dir, 0600,
never sent). Pairing returns its public key as `box_pub`; the mDNS TXT carries
`id=<first 16 hex of SHA-512 of the public key>`. A client that pinned `box_pub` can
check, with no key, that an address is the same box:

```sh
curl -s "$BOX/local/identity?nonce=<32 hex>&addr=<host:port you dialled>"
# → {"pub":"…","sig":"…"}  sig = Ed25519 over "pantheon-local-identity-v1\n" nonce "\n" addr
```

A nonce is answered once; the route is rate limited.

## Load a model

```sh
curl -s -H "Authorization: Bearer $KEY" $BOX/local/hardware   # cards → units
curl -s -H "Authorization: Bearer $KEY" $BOX/local/catalog    # fitting profiles first
curl -s -H "Authorization: Bearer $KEY" -X POST $BOX/local/models/install \
     -d '{"catalog_id":"<model id>"}'                          # download + sha256 (optional "profile_id")
curl -s -H "Authorization: Bearer $KEY" $BOX/local/models/install/<model id>
curl -s -H "Authorization: Bearer $KEY" -X POST $BOX/local/models/load \
     -d '{"catalog_id":"<model id>","profile_id":"<profile id>"}'
```

An install fetches only the files this box's hardware needs (a K80 box skips
p150-only files, `files[].unit_types` in the catalog); with `"profile_id"` it
fetches the files of that profile's unit type.

Optionally pick the units yourself with `"units":[6,7]` (unit ids from
`/local/hardware`). Unload or swap with
`POST /admin/models/unload {"name":"<model id>"}`; the box forgets it. It
remembers what is loaded and reloads it after a restart, after checking each
profile against the hardware it finds then. A `cpu` profile always runs on the
CPU, even on a box with cards.

`GET /local/models/loaded` lists the remembered models (and a load running now)
with `state` (`loaded`, `loading`, `unloading`, `not_loaded`), the `units` and
`placement` each really holds, a `reason` when one was not loaded (e.g. its
profile no longer fits), on a loaded replica `sessions_used` (sessions bound to it
now, out of its `max_sessions`; see `GET /admin/models`), and while a load or
unload runs its live `progress`:
`{"phase","bytes","total","layer","n_layers","units":[{"id","bytes","total"}]}`.

`GET /local/hardware` answers from a device memory snapshot the box refreshes in
the background (every 3 s, and right after a load or unload); `mem_age_ms` is its
age. Loads and the catalog's fit wait for a fresh one.

## Remove a model

```sh
curl -s -H "Authorization: Bearer $KEY" -X POST $BOX/local/models/uninstall \
     -d '{"catalog_id":"<model id>"}'      # → {"catalog_id","removed_files","freed"}
```

Removes the model's files from the store (weights, extras, card caches). Refused
(409) while the model is loaded or set to load at start (unload it first), or still
installing. `GET /local/catalog` lists models whose files are in the store but that
the catalog no longer offers under `"store_only":[{"catalog_id","bytes","files"}]`;
remove them the same way.

## Peer-to-peer installs (TensorSwarm)

Off by default. With `moltra local --p2p` and `tswarm` (TensorSwarm,
github.com/dcherrera/tensorswarm) on PATH or given by `--tswarm <path>`, a catalog file
that carries a `root` is installed by a `tswarm get` child: from other boxes on the LAN
(BEP 14 local discovery) plus the HF URL as a web seed, or from LAN boxes only when its
`.ingot` moves fewer bytes. The box checks the sha256 itself before the file enters the
store; any P2P failure falls back to the HF path. The box seeds its installed catalog files
to other boxes (a `tswarm seed` child at low CPU priority; log in
`<state>/tensorswarm/seed.log`).

| Flag | Default |
|---|---|
| `--p2p` | off |
| `--p2p-public` | LAN only; adds the public Mainline DHT (anyone looking a file up sees this box's IP) |
| `--no-p2p-seed` | seeding on |
| `--p2p-port <n>` | 6881 (TCP + UDP) |
| `--p2p-max-upload-rate`, `--p2p-max-download-rate`, `--p2p-monthly-upload`, `--p2p-seed-hours` | unlimited |

## Chat

The box is OpenAI-compatible at `$BOX/v1` with any key:

```sh
curl -s -H "Authorization: Bearer $INFERENCE_KEY" $BOX/v1/chat/completions \
     -d '{"model":"<model id>","messages":[{"role":"user","content":"Hello"}]}'
```

Models outside the catalog can still be run by hand with `moltra serve --model …`.
Catalog format and signing: [catalog.md](catalog.md).

## Desktop mode

A program on the same machine can run Moltra Local itself, on a unix socket instead of the network
(`pn_local_desktop_run` in `include/moltra.h`, or `moltra serve --local --unix <path>`):

- Access is the socket's mode (0600; keep its folder 0700). No pairing, keys, people, relay, hosts or LAN
  discovery: those routes answer 404.
- Routes: `/local/hardware`, `/local/catalog`, `/local/models/install` (+ status), `/local/models/load`,
  `/local/models/loaded`, `/local/models/uninstall`, `/admin/models/unload` and the `/v1/` API, plus:
  - `GET /local/models/serving`: `{"serving":{"chat":id|null,"embeddings":id|null,"transcription":id|null,
    "speech":id|null}}`,
    which loaded model answers each kind (unchosen: the first loaded model that can);
  - `POST /local/models/serving` `{"capability","catalog_id"}`: that loaded model answers it from now on;
  - `POST /local/models/load/cancel` `{"catalog_id"}`: stop the running load (it ends unloaded when the
    loaders return; the load answers 409).
- Hardware is one unit of type `mac-cpu` (the option `unit_type`) holding the budget (`mem_budget_bytes`); its
  free memory is the budget left after loaded models (each one's `mem_bytes`), never more than the machine has
  free. Several models load on it while they fit; catalog profiles for it use `"unit_type": "mac-cpu"`. A load
  whose need (the profile's load options, never less than its weights file) does not fit is refused before it
  starts: `507 "needs 6.1 GB, the Mac has 3.2 GB free"`.
- Loaded rows add `capabilities`, `mem_bytes`, `decode_tok_s`, `rtf_p50`, `rtf_last` and `serving`.

Example: `curl --unix-socket /path/to/moltra.sock http://localhost/local/models/serving`.

## Updating a remote box

A box you build from source runs from one checkout pair: `~/box/Pantheon` + `~/box/foundry`
on the box (`BOX_ROOT` to change it). Nothing else on the box is the box. Move it to
`origin/main` from your workstation (`<host>` is any ssh destination):

```sh
tools/box/update_box.sh <host> --backend tt   --test-catalog   # Tenstorrent: make USE_TT=1
tools/box/update_box.sh <host> --backend cuda --test-catalog   # CUDA (K80): make USE_CUDA=1
```

It fetches origin, refuses a box checkout with uncommitted changes, pushes `origin/main`
of both repos, rebuilds detached (`make clean` + `make <flags> FOUNDRY=<box foundry>
pantheon`), restarts the box like `tests/local/lib.sh` (port 8411, state and store in
`build/local_hw`) and prints the built commit. `--test-catalog` builds with
`LOCAL_TEST_CATALOG_KEY=1` and starts on the fixture catalog; pass it until the real
catalog is signed. `--no-restart` only rebuilds. With `--backend tt` the box runs with
`FT_TT_DRIVER=udrv`, which refuses to start while another serve holds the card;
`BOX_RUN_ENV= tools/box/update_box.sh <host> --backend tt …` runs it CPU-resident instead. On a multi-GPU CUDA box,
`BOX_RUN_ENV='CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3'` keeps the box on
dies 0-3 while another job holds 4-7. `BOX_ENGINE_REF=origin/<branch>` builds an
unmerged branch instead of `origin/main` (the old name `BOX_PANTHEON_REF` still works). Status: `build/box_update.status`,
log: `build/box_update_build.log`.

Smoke it with a paired key (`lt_pair` in `tests/local/lib.sh`):
`PANTHEON_API_KEY=pnk_… tests/serve_long_prompt_smoke.py http://127.0.0.1:8411 <model> 19 1900`.
