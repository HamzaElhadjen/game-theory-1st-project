# Données TSPLIB

Les fichiers `.tsp` de ce dossier sont des instances TSPLIB95 de type `TSP`,
avec coordonnées `EUC_2D`. Les quatre fichiers utilisés dans v2 sont
`eil51.tsp`, `berlin52.tsp`, `st70.tsp` et `kroA100.tsp`. Le chargeur applique
la distance TSPLIB EUC_2D (arrondi à l'entier le plus proche) et conserve les
coordonnées dans l'ordre croissant des identifiants de ville.

Source de référence de la bibliothèque : Reinelt, G. (1991), “TSPLIB—A
Traveling Salesman Problem Library”, *ORSA Journal on Computing*, 3(4),
376–384, https://doi.org/10.1287/ijoc.3.4.376. L'index et les valeurs
optimales publiées sont disponibles sur les pages du projet TSPLIB95 de
l'Université de Heidelberg :

- Index des instances : https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/tspindex.html
- Valeurs optimales : https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/TSP-BEST.html

Valeurs optimales déclarées : eil51 = 426, berlin52 = 7542, st70 = 675 et
kroA100 = 21282. Les coordonnées locales proviennent de copies publiques des
fichiers TSPLIB95 :

- eil51 : https://raw.githubusercontent.com/xyjigsaw/Dataset/master/TSPLIB/eil51.tsp
- berlin52 : fichier TSPLIB95 conservé dans cette copie du projet v1
- st70 : https://raw.githubusercontent.com/pdrozdowski/TSPLib.Net/master/TSPLIB95/tsp/st70.tsp
- kroA100 : https://raw.githubusercontent.com/coin-or/jorlib/master/jorlib-core/src/test/resources/tspLib/tsp/kroA100.tsp

Ces copies sont incluses pour rendre les expériences autonomes hors ligne.
