# LinkedIn post drafts

Attach `docs/figures/demo.gif` (or `docs/demo.mp4`) and `docs/figures/linkedin.png`. Every number below is
in `docs/RESULTS.md`, written by `python scripts/results.py`. Replace `[link]` with the repository URL.

## English (the brief asked for English)

I was tired of everybody beating me at Zip, so I built a neural network that plays it.

ZipNet looks at the screen, reads the grid from pixels and draws the answer with the mouse, on my own copy
of the game (never on LinkedIn).

What I measured on 6,000 test grids:

• On 10×10 grids, a size the network never saw in training, it cuts the median search from 43,686 moves
  tried to 491, and the time from 47.6 ms to 2.8 ms.
• On small grids it is useless: on 5×5 a well-pruned search takes 0.034 ms, the network call alone 0.7 ms.
• The bot won 100 games in a row, reading every grid exactly. Its first 100-game run lost 9: the blurry edge
  of a wall looked like one more grid line.

The network only decides which branch to try first. The search still guarantees the answer.

Code, numbers and the scripts that produce them: [link]

## Français (format habituel)

Ce week-end, j'ai fait un réseau de neurones qui joue à ma place à un jeu de type Zip : il lit la grille à
l'écran et trace la solution à la souris, sur ma propre version du jeu (jamais sur LinkedIn).

• Sur des grilles 10×10 jamais vues à l'entraînement, la recherche médiane passe de 43 686 coups essayés à
  491, et de 47,6 ms à 2,8 ms.
• Sur les petites grilles, le réseau ne sert à rien : en 5×5, une recherche bien élaguée prend 0,034 ms,
  l'appel au réseau seul 0,7 ms.
• Le bot a gagné 100 parties d'affilée en ne lisant que des pixels. Le premier essai en avait perdu 9 : le
  bord flou d'un mur ressemblait à une ligne de la grille.

Le réseau choisit seulement quelle piste essayer d'abord ; la recherche garantit la réponse.
Code et chiffres : [lien]
