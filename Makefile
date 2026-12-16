

# This deployment's own targets -- its push-to-deploy, its backup, its site --
# live in deploy.mk, which the public tree does not carry.
-include deploy.mk

all:
	cargo build

android:
	make -C clients/android build install

# The palette's derived files, from alex.yaml. tessera >= 0.12.5: it writes the
# Rust the TUI includes and the package line Kotlin needs, so nothing here
# derives a colour. Android compiles from its own tree, hence the one copy;
# palette-check says whether a derived file or that copy has drifted.
TESSERA ?= tessera
ANDROID_UI := clients/android/app/src/main/java/com/example/alexk/ui
PALETTE_ARGS := alex.yaml --kotlin-package com.example.alexk.ui

palette:
	$(TESSERA) palette build $(PALETTE_ARGS) --out docs/palette
	cp docs/palette/TesseraColors.kt $(ANDROID_UI)/TesseraColors.kt

palette-check:
	@tmp=$$(mktemp -d) && trap 'rm -rf "$$tmp"' EXIT && \
	$(TESSERA) palette build $(PALETTE_ARGS) --out "$$tmp" >/dev/null && \
	diff -r "$$tmp" docs/palette && \
	diff "$$tmp/TesseraColors.kt" $(ANDROID_UI)/TesseraColors.kt && \
	echo "palette: derived files are up to date"

# Cargo writes to ~/.cargo/config.toml's target-dir, not ./target. Ask cargo
# rather than assuming: hardcoding ./target made `make upgrade` a silent no-op
# once the target dir moved, because the mv below failed into `|| true` and
# systemctl happily restarted the old binary.
TARGET_DIR := $(shell cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')

su:
	sudo date

# Deliberately NOT depending on command-agent-image. The daemon binary and the
# agent container are independent artifacts, and rebuilding the image on every
# daemon deploy cost minutes for nothing -- worse, the Dockerfile builds
# continuity from source, and that layer is invalidated by any change to
# command-agent/src, so an unrelated edit recompiled a dependency that had not
# moved. Run `make command-agent-image` when the image actually changes.
# `upgrade` installe l'unit, pas seulement les binaires. Elle porte
# TimeoutStopSec et les variables d'environnement, et ne la copier qu'au
# `install` initial veut dire qu'une valeur changée dans le dépôt reste à
# l'ancienne sur la machine : TimeoutStopSec est passé à 90 s le 2026-09-29 et
# la machine est restée à 330 s, ce que personne n'aurait vu sans lire
# `systemctl cat alexd`.
upgrade-local: su
	cargo build --release
	@test -x "$(TARGET_DIR)/release/alexd" || { echo "no alexd binary at $(TARGET_DIR)/release"; exit 1; }
	@echo "arrêt propre : alexd demande aux tours en cours de s'arrêter (jusqu'à 60 s)"
	sudo systemctl stop alexd
	sudo install -m 755 "$(TARGET_DIR)/release/alex" /usr/local/bin/alex
	sudo install -m 755 "$(TARGET_DIR)/release/alexd" /usr/local/bin/alexd
	sudo install -m 644 alexd/systemd/alexd.service /etc/systemd/system/alexd.service
	sudo systemctl daemon-reload
	sudo systemctl start alexd
	sudo systemctl status alexd --no-pager | head -5
	@echo "installed: $$(stat -c '%y' /usr/local/bin/alexd)"
	journalctl -fu alexd --since "2 minutes ago"

# Without a deployment of its own (deploy.mk), upgrading is building here and
# installing here.
ifndef DEPLOY_MK
upgrade: upgrade-local
endif

install:
	sudo mkdir /var/lib/alex
	sudo useradd --system --no-create-home alex
	sudo cp alexd/systemd/alexd.service /etc/systemd/system/
	sudo systemctl daemon-reload
	sudo systemctl enable --now alexd

CONTINUITY_SRC ?= ../continuity

# Install the continuity credential agents act under (the 'alex' account
# token, minted with `continuityd --token-add alex`).
#
#   make install-continuity-token TOKEN_FILE=/path/to/token
#
# Taken as a file path, not a variable: `make ... TOKEN=abc` would put the
# secret in shell history and in the process table for the length of the run.
#
# Deliberately NOT a systemd `Environment=CONTINUITY_TOKEN=...` drop-in:
# `systemctl show alexd -p Environment` prints those to any user on the host,
# with no sudo. A 600 file owned by alex is readable by the daemon and nobody
# else.
#
# `install -o alex -g alex` rather than `tee` + `chmod`: a root-owned 600 token
# is unreadable by `User=alex`, which is how alexd's own auth was silently
# disabled on 2026-08-26. alexd logs an error and carries on without the
# credential rather than refusing to boot, so getting the ownership wrong costs
# the agents their task tracker -- getting it right costs nothing.
install-continuity-token: TOKEN_PATH = $(call TILDE,$(TOKEN_FILE))
install-continuity-token:
	@test -n "$(TOKEN_FILE)" || { echo "usage: make install-continuity-token TOKEN_FILE=<path>"; exit 1; }
	@test -s "$(TOKEN_PATH)" || { echo "$(TOKEN_PATH) does not exist or is empty"; exit 1; }
	sudo install -o alex -g alex -m 600 "$(TOKEN_PATH)" /var/lib/alex/continuity-token
	@sudo ls -l /var/lib/alex/continuity-token
	@echo "no restart needed: the token is read from disk on each continuity call"

# Give moulinette a readable copy of the `alex` continuity token.
#
# The daemon's token is 0600 alex:alex on purpose: it is what every agent
# container acts under. moulinette runs as YOUR user, so it cannot read it, and
# the cleanup of moulinette-test-* tasks silently does nothing.
#
# A copy under your own config, 0600 and owned by you, is the smaller of the two
# risks: the alternative is loosening the daemon's file for every process
# running as you.
install-moulinette-token:
	sudo install -o $(USER) -g $(USER) -m 600 -D /var/lib/alex/continuity-token \
	  "$$HOME/.config/alex/continuity-token"
	@ls -l "$$HOME/.config/alex/continuity-token"
	@echo "moulinette le trouvera tout seul au prochain run"

# Let the daemon read other units' journals.
#
# `User=alex` is not in `systemd-journal`, and without it `journalctl -u
# <unit>` run by the daemon exits 0 having printed nothing but the daemon's
# own messages -- no error, just a hint on stderr. The `logs` tool recognises
# that hint and points here, because a tool answering "no entries" when it
# means "not allowed to look" is worse than no tool.
#
# Read-only by construction: the group grants reading the journal and nothing
# else. It does not let the daemon write to it, start a unit, or see anything
# systemd does not already expose to `adm`.
#
# alexd re-reads nothing here, but the group is resolved at process start, so
# the restart is required and not a precaution.
install-journal-access:
	sudo usermod -aG systemd-journal alex
	sudo systemctl restart alexd
	@echo "groupes du user alex :"
	@id alex
	@echo "vérification : la ligne suivante doit montrer des entrées d'un AUTRE unit"
	@sudo -u alex journalctl -u alexd -n 3 --no-pager

# The units the `logs` tool may read, and where Prometheus lives.
#
# A whitelist, not a blacklist: this journal also holds `sudo`, `sshd` and
# every user session on the box, and an agent that can grep all of it can read
# secrets that only ever passed through a terminal. Editing the file is enough
# -- it is re-read on every tool call, so no restart.
install-logs-config:
	sudo install -o alex -g alex -m 644 -D config/logs.toml /var/lib/alex/logs.toml
	@sudo cat /var/lib/alex/logs.toml

# Un `~` passé en variable de make arrive littéralement, et le `test -s "$(X)"`
# qui suit est entre guillemets doubles : le shell n'étend PAS un tilde quoté,
# donc `make ... FILE=~/f` cherchait un fichier dont le nom commence par `~`.
# L'échec dit « does not exist or is empty », ce qui ressemble exactement à un
# fichier manquant -- c'est arrivé le 2026-10-10 sur un fichier bien présent.
# Déquoter serait pire : un chemin avec une espace casserait à la place. Make
# résout donc le `~/` en tête lui-même, et seulement celui-là.
TILDE = $(patsubst ~/%,$(HOME)/%,$(1))

# The databases the `sql_query` tool may read.
#
# The config names connections; the credentials are separate and are NOT in
# this repository. See the header of config/sql.toml for the read-only role to
# create and why `ALTER DEFAULT PRIVILEGES` is the line that gets forgotten.
install-sql-config:
	sudo install -o alex -g alex -m 644 -D config/sql.toml /var/lib/alex/sql.toml
	@sudo test -s /var/lib/alex/pgpass \
	  || echo "⚠️  /var/lib/alex/pgpass absent : les connexions avec mot de passe échoueront (make install-pgpass)"

# The password file the daemon reads, 0600 and owned by alex.
#
#   make install-pgpass PGPASS_FILE=/path/to/pgpass
#
# One line per connection, `host:port:database:alex_ro:password`, for the
# read-only role whose GRANTs are in the header of config/sql.toml.
#
# Taken as a file path and not a variable, like install-continuity-token: a
# `make ... PGPASS=secret` would put the password in the shell history and in
# the process table for the length of the run.
#
# NOT ~/.pgpass, and not a systemd `Environment=`: the account is
# --no-create-home and the unit sets ProtectHome=true, so libpq's default path
# is unreachable, and `systemctl show alexd -p Environment` prints environment
# variables to any user on the host with no sudo. alexd passes
# PGPASSFILE=/var/lib/alex/pgpass explicitly.
#
# libpq ignores a pgpass file that is group- or world-readable WITHOUT
# reporting it -- the failure surfaces as "no password supplied", which reads
# like a missing file rather than a wrong mode. Hence 600 here, not 644.
install-pgpass: PGPASS_PATH = $(call TILDE,$(PGPASS_FILE))
install-pgpass:
	@test -n "$(PGPASS_FILE)" || { echo "usage: make install-pgpass PGPASS_FILE=<path>"; exit 1; }
	@test -s "$(PGPASS_PATH)" || { echo "$(PGPASS_PATH) does not exist or is empty"; exit 1; }
	sudo install -o alex -g alex -m 600 "$(PGPASS_PATH)" /var/lib/alex/pgpass
	@sudo ls -l /var/lib/alex/pgpass
	@echo "no restart needed: psql reads it on each call"

# The machines `ssh_exec` may reach, and the commands each exposes.
#
# ⚠️ config/ssh.toml IS the security boundary for that tool: the code keeps the
# model from passing a command line, but only this file decides which commands
# exist. The shipped one declares readers only. Read its header before adding
# anything.
install-ssh-config:
	sudo install -o alex -g alex -m 644 -D config/ssh.toml /var/lib/alex/ssh.toml
	@sudo test -s /var/lib/alex/ssh-exec/id_alex \
	  || echo "⚠️  clé absente : make install-ssh-key KEY_FILE=<chemin>"

# The key `ssh_exec` connects with, 0600 and owned by alex.
#
#   make install-ssh-key KEY_FILE=~/.ssh/id_alex_remote
#
# ⚠️ IT DOES NOT GO IN /var/lib/alex/ssh, AND THAT IS THE WHOLE POINT.
#
# `crates/container/src/docker.rs` runs `docker cp /var/lib/alex/ssh/. <container>:
# /home/agent/.ssh` for every conversation container -- the entire directory,
# into every agent container. That is intended: it is how an agent
# authenticates to the forge to clone.
#
# It also means a key placed there belongs to every agent that gets a shell. One
# `ssh alex@server.lan <anything>` from a `run_command` agent and `ssh_exec`'s
# whitelist stops being the only way to those machines -- it becomes the polite
# way. So this key lives in a sibling directory that is NOT copied, and
# `vet_key_path` in alexd/src/ssh.rs refuses a config pointing back into the
# shared one, on every call, because the config is re-read every call.
#
# A key of its own, and a DEDICATED `alex` account on each far side -- not
# the user's key and not their account. What the tool allows is bounded here; what
# the key can do is bounded over there, and that second bound is the one that
# still holds if this file is edited badly.
#
# ssh silently refuses a key that is group- or world-readable, so the mode is
# not cosmetic. The path is explicit in config/ssh.toml because the daemon's
# account has no usable home: --no-create-home plus ProtectHome=true means
# ~/.ssh does not exist for it.
#
# The public half goes in ~alex/.ssh/authorized_keys on each host in
# config/ssh.toml, prefixed `restrict,from="<desktop>"`, and nowhere else.
install-ssh-key: KEY_PATH = $(call TILDE,$(KEY_FILE))
install-ssh-key:
	@test -n "$(KEY_FILE)" || { echo "usage: make install-ssh-key KEY_FILE=<path to private key>"; exit 1; }
	@test -s "$(KEY_PATH)" || { echo "$(KEY_PATH) does not exist or is empty"; exit 1; }
	sudo install -o alex -g alex -m 700 -d /var/lib/alex/ssh-exec
	sudo install -o alex -g alex -m 600 "$(KEY_PATH)" /var/lib/alex/ssh-exec/id_alex
	@sudo ls -l /var/lib/alex/ssh-exec/id_alex
	@echo "la moitié publique va dans ~alex/.ssh/authorized_keys sur chaque host de config/ssh.toml"
	@echo "PAS dans /var/lib/alex/ssh : ce dossier est copié dans tous les containers d'agent"

# Build the agent container. Slow on purpose: it compiles continuity from
# source inside the image.
#
# The obvious improvement is to copy /usr/local/bin/continuity straight in
# rather than rebuild it, which would also stop the container's continuity
# drifting from desktop's. It does not work today: the production binary needs
# GLIBC_2.39 and debian:bookworm-slim ships 2.36, so it would fail at the first
# call. The fix is a musl build of continuity -- which needs musl-gcc, because
# sqlx/sqlite compiles SQLite from C source, and rustls-tls to get reqwest off
# OpenSSL.
GITEA_TOKEN_FILE ?= $(HOME)/.alex.tea
# The forge tea logs into, e.g. http://forge.lan:3000. Read from the
# environment: it is this deployment's, not the image's.
GITEA_URL ?=
GITEA_SSH_HOST ?=

command-agent-image:
	@test -s "$(GITEA_TOKEN_FILE)" || { echo "missing Gitea token file: $(GITEA_TOKEN_FILE)"; exit 1; }
	@test -n "$(GITEA_URL)" || { echo "GITEA_URL is not set: the forge tea logs into, e.g. http://forge.lan:3000"; exit 1; }
	rm -rf command-agent/.continuity-src
	mkdir -p command-agent/.continuity-src
	cp -r $(CONTINUITY_SRC)/Cargo.toml $(CONTINUITY_SRC)/Cargo.lock $(CONTINUITY_SRC)/crates command-agent/.continuity-src/
	docker build --secret id=gitea_token,src="$(GITEA_TOKEN_FILE)" --build-arg TEA_CONFIG_REVISION=$$(date +%s) --build-arg GITEA_URL="$(GITEA_URL)" --build-arg GITEA_SSH_HOST="$(GITEA_SSH_HOST)" -t command-agent:latest command-agent/
	rm -rf command-agent/.continuity-src

# Le relais de notifications tourne en service UTILISATEUR, pas système : c'est
# la seule façon d'atteindre /run/user/1000/bus, que le daemon ne peut pas voir
# sous ProtectHome=true. Pas de sudo ici, et c'est le but.
install-notify:
	install -D -m 755 scripts/alex-notify "$$HOME/.local/bin/alex-notify"
	install -D -m 644 alexd/systemd/user/alex-notify.service "$$HOME/.config/systemd/user/alex-notify.service"
	systemctl --user daemon-reload
	systemctl --user enable --now alex-notify.service
	@systemctl --user status alex-notify.service --no-pager | head -5

run-moulinette:
	cargo run -p moulinette

comp:
	cargo run -p moulinette --bin compare

uninstall:
	sudo systemctl disable --now alexd || true
	sudo rm -f /etc/systemd/system/alexd.service
	sudo rm -f /usr/local/bin/alex /usr/local/bin/alexd
	sudo rm -rf /var/lib/alex
	@if id alex >/dev/null 2>&1; then sudo userdel alex; fi
	sudo systemctl daemon-reload
