# LinkedIn post drafts

Attach `docs/demo.mp4` (or `docs/figures/demo.gif`) and `docs/figures/linkedin.png`. Every measured number below
is in `docs/RESULTS.md`, written by `python scripts/results.py`.

## Français (format habituel)

Ce week-end, j'ai fait deux choses : apprendre à un réseau de neurones à jouer à un jeu de type Zip, et le
laisser jouer tout seul, à la souris. 👇
.
.
.
.
.
Tu savais qu'entre 30 et 40% des gens cliquent sur « voir plus » ?!

Bon. Maintenant que tu es là, laisse-moi te montrer.

J'ai construit ZipNet : un bot qui regarde l'écran, lit la grille en pixels et trace la solution à la souris.
Sur ma propre version du jeu, jamais sur LinkedIn.

Le jeu.
Un seul trait qui passe par toutes les cases, les numéros dans l'ordre. Ça a l'air simple. En vrai, c'est un
problème NP-difficile (un chemin hamiltonien).

Le modèle.
Un réseau convolutif regarde la grille une seule fois et devine par où passe le chemin. Une recherche en
profondeur vérifie et garantit la réponse : si le réseau se trompe, on perd du temps, jamais la solution.

Les chiffres (6 000 grilles de test).
• En 10×10, une taille jamais vue à l'entraînement : 43 686 coups essayés → 491, et 47,6 ms → 2,8 ms.
• En 5×5, le réseau ne sert à rien : la recherche seule prend 0,034 ms, l'appel au réseau 0,7 ms.
• BFS, Dijkstra et Bellman-Ford ne résolvent plus aucune grille dès le 9×9.

Le duel.
Le bot a gagné 100 parties d'affilée. Je l'ai affronté : 0 sur 5. Mon meilleur 5×5 : 5,1 s. Le sien : 0,56 s.

Essaie-le et fais la course aux algorithmes dans ton navigateur : https://rawcooked.github.io/zipnet/arena.html
Code, papier et chiffres : https://github.com/RawCooked/zipnet

## English

I was tired of everybody beating me at Zip, so I built a neural network that plays it.

ZipNet looks at the screen, reads the grid from pixels and draws the answer with the mouse, on my own copy
of the game (never on LinkedIn).

What I measured on 6,000 test grids:

• On 10×10 grids, a size the network never saw in training, it cuts the median search from 43,686 moves
  tried to 491, and the time from 47.6 ms to 2.8 ms.
• On small grids it is useless: on 5×5 a well-pruned search takes 0.034 ms, the network call alone 0.7 ms.
• The bot won 100 games in a row, reading every grid exactly. I played it too: 0 wins out of 5. My best 5×5
  took 5.1 s, the bot 0.56 s.

The network only decides which branch to try first. The search still guarantees the answer.

Race the algorithms in your browser: https://rawcooked.github.io/zipnet/arena.html
Code, paper and numbers: https://github.com/RawCooked/zipnet
