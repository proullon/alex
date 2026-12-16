# Un agent qui tourne en rond

<!--
Notes écrites par Claude le 2026-09-27 pendant l'enquête, pas du texte à publier.
Les chiffres viennent des journaux du daemon et des rapports de moulinette de
septembre 2026. Ce document enregistre ce qu'on a mesuré et ce que dit l'état
de l'art ; il ne décide de rien.
-->

## Le symptôme

Un agent lit le même fichier douze fois de suite, sans rien faire entre les
lectures. Sur `50_skill_load`, `etat.txt` — **une ligne**, `compteur = 0` — a
été lu 37 fois, réparties sur six conversations. Sur l'exercice de spec,
`spec-arrosage.md` 28 fois.

Ce n'est pas anecdotique et ce n'est pas nouveau :

> **À lire avant le tableau** : les runs 0.24.83 et suivants portent un bug de
> rendu qui doublait le numéro de chaque ligne dans le contexte, corrigé en
> 0.26.2. Voir « Toutes ces mesures portent un bug de rendu » plus bas.


| run | lectures | dont répétition immédiate |
|---|---|---|
| 0.24.70 | 1800 | 980 — 54 % |
| 0.24.72 | 1499 | 874 — 58 % |
| 0.24.83 | 911 | 587 — 64 % |
| 0.24.90 | 346 | 239 — 69 % |
| 0.24.99 | 318 | 202 — 64 % |

Plus de la moitié des lectures sont une redemande immédiate de la précédente,
et c'était déjà vrai avant tout le travail sur le contexte de cette semaine.

## Quatre explications, toutes réfutées

Dans l'ordre où elles ont été testées, avec ce qui les a tuées.

**Les pointeurs orphelins.** L'élision remplaçait le contenu par un renvoi vers
`## Files read`, et 21 % de ces renvois pointaient vers une vue que `reconcile`
avait jetée. Corrigé en 0.24.90 : orphelins 21 % → 0 %, et
`redundant_reads` **exactement inchangé**, 107 contre 107.

**La position dans le contexte.** Le contenu vivait dans le bloc système, vers
2000–3000 tokens sur des prompts de 8000 à 16000, soit le creux du biais en U.
Réfuté par la forme des répétitions : elles sont **dos à dos**. À cette
distance, la position n'explique rien.

**La formulation du pointeur.** Remplacée par un en-tête en forme d'appel
(`### read_file path=…`), la plage manquante nommée, et un pointeur sans
condition à évaluer. Appliqué 752 fois dans le run. Ratio inchangé.

**L'absence de contenu.** `dedup_file_tool_results` remplaçait les lectures
répétées par `[superseded] read_file …`, ce qui se lit comme un échec et
n'invite qu'à recommencer. Retiré en 0.24.92 — et surtout : sur un run
**antérieur** à tout ce travail, le contexte au moment d'une relecture
contenait ceci.

```
[assistant] tool_calls: read_file .../Cargo.toml
[tool     ] 1→[package]
            2→name = "myapp_parser"
            3→version.workspace = true …
[user     ] pwd: /workspace
[assistant] tool_calls: read_file .../Cargo.toml   ← il redemande
[tool     ] 1→[package]
            2→name = "myapp_parser" …
```

**Le contenu était là, entier, un message au-dessus.** Le modèle a réémis le
même appel.

## Ce qui reste

Le format n'est pas en cause : `{numéro}\t{ligne}\n` est la convention de
`cat -n`, et la recherche montre que les numéros de ligne *aident* quand
l'édition est par plages, ce qui est notre cas. Sur le fichier vérifié, aucune
ligne ne contient elle-même de tabulation.

On n'envoie aucun paramètre d'échantillonnage : `ChatOptions` ne porte que
`num_ctx`, `num_gpu` et `num_predict`. Ni `temperature`, ni `repeat_penalty`,
ni `seed`.

J'en avais conclu le 2026-09-27 que la boucle était **un point fixe** : contexte
quasi identique, donc sortie identique. **C'est faux, vérifié le 2026-09-28.**
`/api/show` donne les paramètres que le modelfile de `qwen3.5:4b` impose déjà :

```
temperature       1
top_k            20
top_p          0.95
presence_penalty 1.5
```

À température 1 avec `top_p 0.95`, l'échantillonnage est largement aléatoire —
et le modèle réémet quand même le même appel. Ce n'est donc pas un défaut de
diversité, c'est **une préférence réelle de la distribution**. Monter au-dessus
de 1 dégraderait la génération sans raison de croire que ça aide.

L'option « escalader la température » est donc morte avant d'être écrite, et
l'état de l'art ne s'applique pas ici : il vise des boucles de décodage, pas un
modèle qui choisit délibérément la même action.

## Ce que fait l'état de l'art

La littérature parle de boucles **auto-renforçantes**, propres aux modèles
autorégressifs : l'attention se replie sur son propre motif, et le modèle
préfère l'action qu'il vient de faire à l'action correcte plus coûteuse.

| approche | principe | ce qu'on a déjà |
|---|---|---|
| détection par fenêtre glissante | même outil, mêmes paramètres, N fois dans une fenêtre | `detect_command_loop`, mais il exige un motif long ; et le `nudge` à 2 répétitions **sert quand même le contenu** |
| retirer l'outil | l'action devient impossible, l'espace des actions change | `shed_unused_tools` existe pour la passe 3 de compaction |
| injecter une réflexion | après k échecs, demander explicitement une approche *différente* | rien |
| escalader la température | casser la convergence de l'échantillonnage | **sans objet** : le modelfile impose déjà `temperature 1`, `top_p 0.95` |
| mémoire de stratégie | consigner les approches échouées, pas les actions | la section `## Work` s'en approche (`{goal, action, result}`) |

Deux remarques sur notre propre code au passage. Le `nudge` actuel ajoute une
note *et* renvoie le contenu : il commente la boucle sans la gêner. Et
`detect_command_loop` avorte le tour en `AGENT_FAILED` — 25 fois par run — ce
qui est la réponse la plus brutale possible, appliquée trop tard.

## Ce qu'on essaie, et dans quel ordre

1. **Retirer `read_file` du jeu d'outils pour un tour** après des lectures
   identiques répétées. Change l'espace des actions plutôt que de punir un
   choix. Fait en 0.24.98 le 2026-09-27. **Résultat ci-dessous : insuffisant.**
2. ~~**Exposer la température** et l'escalader à la répétition.~~ Abandonné le
   2026-09-28 : le modelfile échantillonne déjà à `temperature 1`, `top_p 0.95`.
   Il n'y a pas de diversité à ajouter.

Ce qui a été explicitement écarté : refuser la relecture identique, et abaisser
le seuil du détecteur. Les deux punissent une sortie sans changer ce qui la
produit.

## Cinquième hypothèse, réfutée elle aussi

**2026-09-28, run `analysis/moulinette-2026-09-28-04h41.json`** — 0.24.99,
`qwen3.5:4b`, concurrency 3. Mesuré contre la référence 0.24.90
(`moulinette-2026-09-27-15h42.json`, concurrency 4).

Le mécanisme marche : 35 retraits déclenchés, et le journal montre bien
`tool_count=11` sur le tour amputé contre 12 autour — `read_file` est
effectivement absent du schéma envoyé.

| | 0.24.90 | 0.24.99 |
|---|---|---|
| `redundant_reads / read_file_calls` | 56 % | 53 % |
| plus longue série identique | 12 | **17** |

Trois points d'écart sur le ratio, dans le bruit, et les séries s'allongent.
**L'agent attend son tour, récupère l'outil, et repart.** La littérature disait
« retirer l'outil quand la boucle *persiste* » : un seul tour n'est pas de la
persistance, et c'est la lecture qu'on en a faite qui était trop douce.

Mais le run est le meilleur de la série par ailleurs, et l'effet est réel —
simplement pas celui qu'on mesurait :

| | 0.24.90 | 0.24.99 |
|---|---|---|
| score | 30/55 | 33/55 |
| timeouts | 13 | 7 |
| éditions tentées | 24 | **67** |
| éditions réussies | 16 | **45** |

Les éditions triplent, à taux constant de 67 %. Le retrait ne supprime pas la
relecture ; il force une action différente à ce tour-là, et cette action est
souvent une édition. Ce qui suggère que le problème n'est pas que l'agent veut
relire, mais qu'il ne sait pas quoi faire d'autre tant qu'on ne l'y oblige pas.

## Où ça mène

Les cinq réfutations et la vérification de la température convergent vers une
seule lecture : **le modèle relit parce que relire est l'action la plus
attirante de son jeu d'outils**, pas parce qu'il a oublié, ni parce qu'il ne
voit pas, ni parce qu'il échantillonne mal.

Le run du 2026-09-28 le montre par la bande : retirer `read_file` un tour fait
**tripler les éditions** — 67 tentées contre 24, 45 réussies contre 16, à taux
constant. L'agent n'est pas attaché à la lecture ; il ne trouve rien d'autre à
faire tant qu'on ne l'y oblige pas.

Ce qui déplace la question. Plutôt que d'empêcher la lecture, rendre l'action
suivante évidente :

- **prolonger le retrait** tant que la répétition persiste, au lieu d'un tour
  fixe — la seule suite de cette note qui reste ouverte ;
- **rendre l'édition plus facile à choisir**, ce qui est l'objet de la tâche
  Continuity `139b9fda` sur les blocs search/replace : une étude de 2026 sur
  onze harnais donne 5 à 14 points de mieux en changeant le seul outil
  d'édition, et jusqu'à ×10 pour les modèles les plus faibles.

## Toutes ces mesures portent un bug de rendu

**Trouvé le 2026-09-28, corrigé en 0.26.2.** Il faut le savoir avant de relire
quoi que ce soit ci-dessus.

`read_file` renvoie `{n}\t{ligne}` — la convention `cat -n`, dont l'agent a
besoin pour désigner des plages à `edit_file`. `FilesContext::record` stockait
la chaîne **entière** comme contenu de la ligne, puis `FileView::render` la
renumérotait par-dessus. Chaque ligne portait donc deux numéros :

```
### read_file path=/workspace/noteapi/src/lib.rs  (lines 1-14, sha …)
1	1	pub fn add(left: u64, right: u64) -> u64 {
2	2	    left + right
```

Et un diff contre un argument d'`edit_file`, qui n'a pas ce préfixe, ne
partageait plus une seule ligne avec la version détenue — un changement de deux
lignes sortait en quatorze suppressions et une insertion.

**Depuis quand.** 0.24.83, c'est-à-dire depuis que `FilesContext` existe. Donc
**tous les runs du tableau ci-dessus à partir de 0.24.83** ont envoyé ce texte
doublement numéroté dans le prompt système, à chaque tour, à chaque agent.

| run | concerné |
|---|---|
| 0.24.70, 0.24.72 | non — `FilesContext` n'existait pas |
| 0.24.83, 0.24.90, 0.24.99 | **oui** |

### Ce que ça change, et ce que ça ne change pas

Ça **ne change pas** le constat de départ : les relectures immédiates étaient
déjà à 54 % en 0.24.70 et 58 % en 0.24.72, avant que le bug puisse exister. La
boucle n'est pas causée par lui.

Ça **ne change pas** la réfutation la plus solide, celle du 2026-09-28 : le
contexte montrant le contenu complet un message au-dessus d'une relecture vient
d'un run **antérieur** à `FilesContext`.

Ça **fragilise** en revanche tout ce qui a été conclu à partir des runs 0.24.83
et suivants, notamment les trois hypothèses testées sur la section
`## Files read` — position, formulation du pointeur, orphelins. On les a
mesurées sur une section dont chaque ligne était malformée. Qu'aucune n'ait eu
d'effet reste vrai ; que ce soit pour la raison qu'on a retenue est moins sûr.

La honnêteté demande de le dire ainsi : **on a testé la mise en forme d'un texte
qui était par ailleurs cassé.** Les conclusions valent d'être rejouées sur une
base saine avant d'être tenues pour acquises.

## Comment on saura

À configuration identique — `qwen3.5:4b`, même concurrency. Référence 0.24.99 :
`redundant_reads / read_file_calls` = **53 %**, plus longue série **17**,
45 éditions réussies sur 67. La concurrency a changé entre les deux runs
comparés ci-dessus (4 puis 3), ce qui est une raison de plus de ne lire que des
ratios : les compteurs bruts ont induit en erreur trois fois dans cette
enquête.

## Sources

- [When Agents Do Not Stop: Uncovering Infinite Agentic Loops](https://arxiv.org/html/2607.01641v1)
- [Agent Reliability Engineering Design Guide](https://hidekazu-konishi.com/entry/agent_reliability_engineering_design_guide.html)
- [HolmesGPT — detect and break repetition loops](https://github.com/HolmesGPT/holmesgpt/pull/2433)
- [The Hitchhiker's Guide to Agentic AI](https://arxiv.org/pdf/2606.24937)
- [Lost in the Middle (TACL)](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00638/119630/)
