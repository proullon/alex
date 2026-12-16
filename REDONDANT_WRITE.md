# La réécriture redondante

Notes de travail — 2026-10-04. Ceci est une note d'enquête, pas un document à
publier : mesures datées, sources, et ce qu'on en a tiré. Rien ici n'est
rédigé pour être lu comme de la prose finie.

## Le constat

Run `analysis/moulinette-2026-10-04-02h14.json` (38/57, 11 timeouts).

Sur tous les `write_file` portant sur un chemin **déjà écrit** dans la même
conversation :

```
rewrites (write_file sur un fichier déjà écrit) : 34
dont >= 90 % identiques au précédent            : 20  (59 %)
                                        coût    : ~13 000 tokens de contexte
```

Répartition :

| exercice | statut | quasi-copies | octets | ~tokens |
|---|---|---|---|---|
| `37_train_simple_bpe` | timeout | 5 | 17 437 | 4 359 |
| `27_integration_tests` | timeout | 4 | 15 119 | 3 779 |
| `55_spec_agent` | timeout | 6 | 10 286 | 2 571 |
| `30_wiki_stats_vocab` | timeout | 1 | 3 691 | 922 |
| `18_unit_tests` | pass | 1 | 2 386 | 596 |
| `26_wiki_extract_plaintext` | pass | 1 | 2 123 | 530 |
| `33_wiki_manifest_repro` | timeout | 1 | 1 310 | 327 |
| `45_direct_file_task` | fail | 1 | 327 | 81 |

Similarités entre réécritures consécutives du même fichier :

```
27_integration_tests  cli_test.rs        0.22, 0.31, 0.90, 0.92, 0.85, 1.00, 0.98, 0.97, 0.75
37_train_simple_bpe   core.py            0.30, 1.00, 0.74, 0.84, 0.98, 0.98, 0.99
55_spec_agent         spec-arrosage.md   0.71, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00
```

`55_spec_agent` réécrit les mêmes 1714 octets six fois, dont quatre fois au
byte près. Les deux premières réécritures de 27 et 37 sont du vrai travail
(0.22, 0.30) ; tout ce qui suit est de la marche sur place.

## Le seuil

| réécritures max sur un seul fichier | exercices | timeouts |
|---|---|---|
| >= 4 | 5 | **4** (80 %) |
| <= 3 | 33 | 4 (12 %) |

Au-delà de trois passes sur le même fichier, l'exercice meurt. Ce seuil de
trois est celui que `code-shadow` a retenu indépendamment (voir sources).

`27_integration_tests` : `max_prompt_tokens` = 31 632 pour une fenêtre de
16 384, 627 s d'inférence sur 720 s de budget. Dix versions de `cli_test.rs`
vivent simultanément dans le contexte alors qu'une seule est sur le disque.

## L'état de l'art

Trois positions, et notre mesure tombe entre les deux premières.

**Le no-op, trois verbes.** Une mutation dont le résultat est byte-pour-byte
le contenu actuel ne doit *ni écrire, ni compter comme un progrès, ni réarmer
le détecteur de stagnation*. Le troisième verbe est celui qu'on oublie.

**Le hash ne suffit pas.** `openclaw#122577` décrit notre trace exactement :
chaque réécriture a un hash d'arguments unique et renvoie `changed: true`,
donc une détection de boucle par empreinte la lit comme un progrès. Un garde
byte-identique n'aurait attrapé que `55_spec_agent` — 4 copies exactes sur 20
quasi-copies, soit 20 % du gisement.

**La pression de contexte est la contrainte centrale.** OpenDev réserve
`write_file` à la création et `edit_file` à la modification, et remplace les
résultats d'outils anciens par des pointeurs compacts. Une réécriture
*remplace* la précédente : l'argument `content` d'un `write_file` dépassé par
un `write_file` ultérieur sur le même chemin est strictement redondant avec
l'état du disque.

## Ce qu'on fait

**(b) Périmer l'argument des écritures dépassées.** À chaque `write_file`
réussi sur un chemin, le `content` des `write_file` antérieurs sur ce même
chemin est remplacé dans le contexte par un marqueur. Ne refuse rien à
l'agent, ne peut pas se retourner contre lui.

**(c) Nudge à 3, blocage à 4.** Compté par chemin canonique, sur les
écritures réussies. Le troisième dit à l'agent que réécrire ne marche pas et
nomme l'alternative ; le quatrième est refusé.

Ordre délibéré : (b) avant (c). Un refus peut se retourner contre l'agent —
on vient de voir un `finish_task` plus strict transformer des faux succès en
timeouts (42/55 -> 38/57). Desserrer la pression de contexte ne le peut pas.

Non fait pour l'instant : le même garde dans `coding_agent_loop_with_check_inner`,
la seconde boucle, qui n'a ni `declare_task` ni liste de tâches. Les exercices
qui meurent ici passent tous par la première.

## Sources

- <https://github.com/openclaw/openclaw/issues/122577> — réécritures successives échappant à la détection
- <https://github.com/YuriiSokolenko/social-mcp/issues/259> — no-op mutation turns, les trois verbes
- <https://github.com/crustyrustacean/rho-coding-agent/issues/81> — motifs check/fix alternés
- <https://github.com/xuviga/code-shadow-ai-agent-observability/releases/tag/v0.5.1> — avertir à 3, bloquer ensuite
- <https://github.com/joeyism/opencode-anti-loop> — empreintes, fenêtre glissante
- <https://arxiv.org/html/2603.05344v1> — Building AI Coding Agents for the Terminal
- <https://arxiv.org/html/2606.06324> — From Failed Trajectories to Reliable LLM Agents
- <https://arxiv.org/pdf/2606.10209> — Less Context, Better Agents
