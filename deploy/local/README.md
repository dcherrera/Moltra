# Moltra Local as a service (systemd)

```sh
make USE_CUDA=1 moltra              # K80 box (USE_TT=1 for a Tenstorrent box)
sudo install -m 0755 moltra-cuda /usr/local/bin/moltra
sudo useradd --system --create-home --home-dir /var/lib/pantheon pantheon
sudo usermod -aG video pantheon     # GPU device access (K80); TT: the card's udev group
sudo install -m 0644 deploy/local/moltra-local.service /etc/systemd/system/
echo 'MOLTRA_LOCAL_ARGS=""' | sudo tee /etc/default/moltra-local   # our catalog by default
sudo systemctl daemon-reload
sudo systemctl enable --now moltra-local
journalctl -u moltra-local | grep "pairing code"
```

- State (keys, pairing code, accepted catalog, loaded set) is in
  `/var/lib/pantheon/.pantheon/local/`, models in `/var/lib/pantheon/.pantheon/models/`
  (`--state-dir` / `--store` to move them). The user and the paths keep the old name, so
  a box moved from the old unit reads its state in place.
- `curl` must be installed (downloads). No Python, no avahi.
- Port 8400 (`--port`). Open it to the LAN only.
- On restart the box reloads the models it had, one at a time, on the same units.

## A box on the old unit

`pantheon-local.service` (binary `/usr/local/bin/pantheon`, flags `PANTHEON_LOCAL_ARGS` in
`/etc/default/pantheon-local`) keeps working. To move a box to the new unit:

```sh
sudo install -m 0755 moltra-cuda /usr/local/bin/moltra
sudo install -m 0644 deploy/local/moltra-local.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl disable pantheon-local
sudo systemctl enable --now moltra-local   # stops pantheon-local (Conflicts=)
```

The new unit reads `/etc/default/pantheon-local` too: with no `MOLTRA_LOCAL_ARGS` set it
passes `PANTHEON_LOCAL_ARGS`, so `--state-dir` / `--store` stay the same. Leave the old
unit installed to roll back:

```sh
sudo systemctl disable --now moltra-local
sudo systemctl enable --now pantheon-local
```
