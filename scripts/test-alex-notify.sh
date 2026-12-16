#!/bin/bash
# Vérifie que le relais découpe exactement ce qu'alexd émet.
#
# Les deux côtés sont dans deux langages et deux dépôts de responsabilité : le
# format n'est écrit nulle part ailleurs que dans un format!() Rust et un
# `IFS=$TAB read` shell. Rien ne casse bruyamment s'ils divergent — les
# notifications s'arrêtent, simplement.
set -euo pipefail
cd "$(dirname "$0")/.."
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
# notify-send factice : on veut ses arguments, pas une notification.
cat > "$TMP/notify-send" <<'STUB'
#!/bin/sh
printf '%s\n' "$*"
STUB
chmod +x "$TMP/notify-send"; export PATH="$TMP:$PATH"
TAB=$(printf '\t')

# La boucle du relais, à l'identique, mais alimentée à la main.
relay() {
  while IFS="$TAB" read -r kind urgency title body; do
    [ "$kind" = "NOTIFY" ] || continue
    notify-send -a alex -u "$urgency" "$title" "$body" || true
  done
}

fail=0
got=$(printf 'NOTIFY\tnormal\tcoder — pando\tC'\''est fait.\n' | relay)
[ "$got" = "-a alex -u normal coder — pando C'est fait." ] \
  && echo "  PASS une ligne NOTIFY devient un appel notify-send" \
  || { echo "  FAIL got: $got"; fail=1; }

# Tout ce qu'alexd logue par ailleurs doit être ignoré sans bruit.
got=$(printf '2026-09-19T20:00:00Z INFO alexd: listening on 0.0.0.0:8080\n' | relay)
[ -z "$got" ] && echo "  PASS une ligne de log ordinaire est ignorée" \
  || { echo "  FAIL une ligne de log a produit: $got"; fail=1; }

# Urgence transmise telle quelle : c'est le seul levier de persistance.
got=$(printf 'NOTIFY\tcritical\tt\tb\n' | relay)
case "$got" in *"-u critical"*) echo "  PASS l'urgence est transmise" ;;
  *) echo "  FAIL urgence perdue: $got"; fail=1 ;; esac
exit $fail
