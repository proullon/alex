# ====== Variables ======
GRADLEW := ./gradlew
APP_DIR := app
APK_PATH := $(APP_DIR)/build/outputs/apk/debug/app-debug.apk

# ====== Cibles ======
.PHONY: all build clean install run

# Compilation par défaut (debug)
all: build

# Nettoyer le projet
clean:
	$(GRADLEW) clean

# Compiler l'application (debug)
#
# Nettoyage systematique : la compilation incrementale de Kotlin echoue de
# facon reproductible sur ce projet des qu'un fichier reference une classe d'un
# package ajoute par un autre build ("Unresolved reference 'AlexBenchScheme'"
# alors que le fichier existe, precede de "Incremental compilation failed:
# Failed to close caches"). Un build propre prend 8 secondes ; un diagnostic
# d'erreur fantome en coute davantage.
build:
	$(GRADLEW) clean
	$(GRADLEW) assembleDebug

# Compiler et installer sur un appareil/emulateur connecté.
#
# REFUSE sans ALEX_TOKEN. Le build, lui, se contente d'avertir : compiler sans
# token est légitime quand on vérifie que le Kotlin passe. Installer sans token
# ne l'est jamais — l'APK part sur le téléphone, envoie un Authorization vide,
# et chaque appel revient en 401 qui ressemble à une panne du serveur.
#
# C'est arrivé le 2026-09-20 : plusieurs `make -C alexk build` sans la variable,
# l'avertissement noyé dans la sortie de Gradle, et l'app installée par-dessus.
install:
	@test -n "$$ALEX_TOKEN" || { \
	  echo "ALEX_TOKEN absent : l'APK n'aurait aucun token et alexd répondrait 401."; \
	  echo "  with-env {ALEX_TOKEN: (open --raw ~/.config/alex/token | str trim), ALEX_URL: \"https://alex.example.org\"} { make android }"; \
	  exit 1; }
	$(GRADLEW) installDebug

# Lancer automatiquement l'app sur un émulateur ou un device connecté
run: install
	adb shell am start -n com.example.alexk/.MainActivity

# Supprimer les fichiers temporaires de build
purge:
	rm -rf $(APP_DIR)/build

# Afficher le chemin de l'APK généré
apk:
	@echo "APK généré : $(APK_PATH)"

