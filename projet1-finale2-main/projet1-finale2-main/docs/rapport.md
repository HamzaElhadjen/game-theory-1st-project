# Théorie des jeux dans une métaheuristique

## Résumé

Ce travail étudie si une règle inspirée de la théorie des jeux évolutionnaire
peut améliorer le choix des mutations dans un algorithme génétique (AG). Une
interface de sélection commune permet de comparer une distribution fixe, une
roulette adaptative, la mise à jour du réplicateur, Regret Matching et des
opérateurs statiques pris séparément. La version 2 corrige l'attribution du crédit, augmente le
nombre d'opérateurs et sépare la validation du test. Les résultats négatifs,
les coûts de calcul et les limites du modèle sont rapportés avec les résultats
favorables.

## A. État de l'art

### A.1 Algorithmes génétiques et sélection adaptative des opérateurs

Un algorithme génétique fait évoluer une population de solutions. Il choisit
des parents, les recombine, applique une mutation puis conserve les solutions
les plus prometteuses. Cette trame est commune à plusieurs problèmes, mais
les opérateurs qui produisent les enfants dépendent de leur représentation.
Pour des vecteurs réels, une mutation peut ajouter un bruit gaussien ou
réinitialiser certaines coordonnées. Pour une tournée de voyageur de commerce
(TSP), elle peut échanger deux villes, inverser un segment ou déplacer un
groupe de villes. Un choix unique d'opérateur ne convient donc pas
nécessairement à toutes les phases de la recherche ni à tous les problèmes.

La sélection adaptative d'opérateurs, ou AOS, tente d'exploiter cette
variation. Elle comprend deux décisions distinctes : mesurer le mérite d'un
opérateur à partir des résultats qu'il a produits, puis convertir ce crédit
en probabilités de sélection. Le crédit peut être une amélioration immédiate,
un progrès relatif, une contribution à la diversité ou un résultat attribué à
plusieurs descendants. Ces choix sont substantiels : un opérateur peut
sembler bon parce qu'il a reçu des parents de meilleure qualité, et une
récompense très petite peut rendre une règle d'apprentissage presque
immobile.

Consoli et ses coauteurs combinent apprentissage en ligne et analyse du
paysage de fitness pour choisir des opérateurs de croisement dans un problème
d'arc routing capacitaire. Leur étude montre que la qualité relative d'un
opérateur dépend du contexte de recherche et qu'une sélection adaptative
constitue une décision algorithmiquement distincte de la simple disponibilité
de plusieurs opérateurs (Consoli et al., 2016). Le présent travail reprend
cette séparation entre attribution du crédit et choix de l'opérateur, tout en
utilisant des mutations dans un AG.

Une comparaison utile doit inclure une référence adaptative simple. Une
roulette proportionnelle aux récompenses répond à cette exigence : elle
augmente le poids des opérateurs qui viennent d'obtenir de meilleurs crédits,
avec un plancher qui évite leur disparition. La comparaison avec cette
roulette permet de distinguer l'intérêt éventuel de la dynamique du
réplicateur de l'effet plus général de l'adaptation en ligne. Des contrôles à
opérateur unique apportent une autre référence : ils indiquent si une
méthode adaptative fait mieux que la meilleure mutation statique de la
famille testée.

L'attribution pose un problème de comparaison entre descendants. Si un
opérateur reçoit souvent des parents déjà performants, il peut obtenir de
bons enfants sans avoir causé l'amélioration. À l'inverse, une référence
médiocre peut rendre un gain relatif artificiellement grand. Les travaux
d'AOS utilisent donc des signaux différents, et une étude ne peut pas
interpréter une fréquence d'opérateur sans décrire comment le crédit a été
calculé. Ici, la comparaison au meilleur parent répond à une question
pratique : l'enfant est-il meilleur que les deux solutions qui l'ont créé ?

La littérature distingue aussi l'adaptation des paramètres de l'adaptation
des opérateurs. Dans la première, l'algorithme ajuste par exemple une amplitude
de mutation; dans la seconde, il choisit entre des règles de variation qui
peuvent produire des effets qualitativement différents. Le pool K=5 de cette
étude rassemble plusieurs échelles de perturbation et des mouvements
combinatoires. Il rend la question plus informative que la compétition entre
deux variantes seulement, mais il rend aussi le contrôle par meilleur
opérateur statique essentiel : une grande diversité n'est utile que si elle
contient une règle adaptée au problème.

### A.2 Théorie des jeux évolutionnaire et optimisation

La théorie des jeux évolutionnaire décrit comment la fréquence de stratégies
évolue selon leurs gains. Dans la dynamique du réplicateur, une stratégie
dont l'utilité dépasse l'utilité moyenne augmente en fréquence; une stratégie
moins performante diminue. Cette idée a été intégrée à plusieurs
métaheuristiques, mais les « joueurs » et les « stratégies » ne désignent pas
toujours les mêmes objets.

Yang présente GameEA, un algorithme évolutionnaire inspiré de la théorie des
jeux, avec estimation de gains, imitation et apprentissage par croyance. Les
joueurs y sont liés à la population de solutions et aux interactions
évolutionnaires de l'algorithme complet (Yang, 2017). Leboucher et ses
coauteurs utilisent un modèle de jeu dans une variante d'optimisation par
essaim particulaire : les stratégies influencent les directions de recherche
des particules et l'étude vise notamment l'équilibre entre intensification et
diversification (Leboucher et al., 2018). Liu et Nishi contrôlent de même
plusieurs stratégies de recherche dans un PSO, puis évaluent leur approche
sur les fonctions CEC 2014 (Liu et Nishi, 2022). Ces travaux inspirent le
choix d'un mécanisme de fréquence, mais leurs interactions et leurs
représentations ne sont pas identiques à celles retenues ici.

Cuevas, Luque, Aguirre, Navarro et Rodríguez combinent stratégies
d'évolution et théorie des jeux évolutionnaire pour adapter la stratégie de
recherche à partir des performances observées dans la population (Cuevas et
al., 2024). La comparaison souligne une différence de portée : un jeu peut
être un composant d'adaptation au sein d'une métaheuristique ou faire partie
d'une méthode évolutionnaire complète. Dans ce projet, le réplicateur ne
remplace ni la sélection des parents, ni le croisement, ni le remplacement.
Il ne choisit que la mutation à appliquer à chaque enfant.

La dynamique du réplicateur est apparentée à des règles d'apprentissage
multiplicatif. Sans terme de congestion, l'exponentielle favorise les
stratégies qui reçoivent une utilité plus élevée que la moyenne, puis la
normalisation maintient une distribution. La forme de jeu ajoute ici une
externalité : l'utilité d'un opérateur dépend de sa fréquence, même si les
récompenses viennent de mesures empiriques. Cette dépendance peut préserver
plusieurs opérateurs, mais elle peut également freiner une stratégie qui
fonctionne mieux seule. C'est une hypothèse à évaluer, et non un avantage
théorique garanti.

Les références de la théorie des jeux couvrent des mécanismes plus riches que
celui du projet, notamment imitation, croyance ou interaction entre membres
d'une population. Ces différences empêchent de comparer uniquement les noms
des algorithmes. Il faut comparer les mécanismes réellement implantés et
expliquer ce que représente chaque joueur. Le présent modèle traite un
descendant comme une occasion d'observer un opérateur; la stratégie est une
mutation; le gain est un progrès sur une référence de fitness. Il n'y a ni
choix stratégique délibéré, ni adversaire, ni joueur persistant entre
générations.

### A.3 Positionnement et question étudiée

Les exemples précédents n'établissent pas qu'une formulation en jeu améliore
par elle-même un optimiseur. Le résultat dépend du crédit, du pool
d'opérateurs, de l'intervalle de mise à jour, de l'échelle des gains et du
budget d'évaluations. Une adaptation peut aussi profiter d'un pool de
mutations de meilleure qualité sans que le réplicateur ait un rôle propre.
Il faut donc maintenir la même représentation, le même budget et la même
politique de sélection pour comparer la règle de mise à jour elle-même.

La question est la suivante : **sur quelles instances, le choix de mutation
par un réplicateur stylisé apporte-t-il un gain mesurable par rapport à une
roulette, à une distribution fixe et au meilleur opérateur statique ?** Le
protocole garde les négatifs visibles, appaire les graines et rapporte les
médianes et les intervalles interquartiles en plus des moyennes. Les TSP
TSPLIB sont chargés depuis des fichiers locaux pour rendre les résultats
reproductibles (Reinelt, 1991). Les synthétiques permettent d'ajouter des
tailles sans dépendre de données externes.

## B. Modélisation du jeu

### B.1 Crédit et matrice de gains

Les objectifs sont minimisés. Pour l'enfant issu des parents $p_1,p_2$, la
mutation produit un descendant après le croisement. Le crédit n'est donc pas
attribué automatiquement à la seule mutation : le point de comparaison doit
être explicite. Trois options sont implémentées : `parent1` compare l'enfant
au premier parent et reproduit la règle historique; `best_parent` compare
l'enfant au meilleur des deux parents et constitue le choix par défaut; et
`pre_mutation` compare l'enfant à la solution issue du croisement avant la
mutation. Cette dernière option évalue une fois de plus le descendant avant
mutation et cette évaluation est comptée dans le budget.

Pour une référence de fitness $f_{ref}$ et un enfant de fitness $f_{enf}$,
le crédit brut est

\[
r=\min\!\left(1,\frac{\max(0,f_{ref}-f_{enf})}{|f_{ref}|+10^{-12}}\right).
\]

Les opérateurs sont regroupés en $K$ stratégies. Pour chaque intervalle de
mise à jour, $R_i$ est la moyenne des crédits bruts observés pour
l'opérateur $i$, et $R'_i=R_i/\max_j R_j$ si ce maximum est positif
(sinon $R'_i=0$). La matrice utilisée est

\[
A_{ij}=\frac{R'_i+\rho(1-\mathbf{1}_{i=j})}{1+\rho},\qquad
u_i=(Ax)_i=\frac{R'_i+\rho(1-x_i)}{1+\rho}.
\]

Ici $x_i$ est la probabilité courante de choisir l'opérateur $i$, et
\(\rho\) règle la pénalité stylisée de congestion. Le jeu applique une
mise à jour multiplicative de type réplicateur :

\[
\tilde{x}_i=x_i\exp\!\left(\eta(u_i-x^\top Ax)\right),\qquad
x'_i=(1-\mu)\frac{\tilde{x}_i}{\sum_j\tilde{x}_j}+\frac{\mu}{K}.
\]

Le plancher garantit $x'_i\geq\mu/K$. Les méthodes adaptatives reçoivent
le même crédit brut et se mettent à jour après le même nombre d'enfants; seule
la règle de mise à jour diffère.

### B.2 Regret Matching avec récompenses partielles

Regret Matching conserve le regret cumulé positif de chaque opérateur. Les
procédures adaptatives fondées sur le regret sont notamment discutées par
Hart et Mas-Colell (2000). Comme un run n'observe que la récompense de
l'opérateur tiré, on utilise un estimateur pondéré par la probabilité de
sélection courante $x_i$ :

\[
\widehat r_i=\frac{u_i R_i}{x_i},\qquad
\widehat{\bar r}=\sum_j x_j\widehat r_j,\qquad
Q_i\leftarrow Q_i+\widehat r_i-\widehat{\bar r},
\]

où $u_i$ est la fraction du lot attribuée à l'opérateur $i$ et $R_i$ sa
récompense moyenne observée. La probabilité suivante est proportionnelle à
$\max(Q_i,0)$; si aucun regret positif n'existe, elle est uniforme. Le même
plancher $\mu/K$ que les autres sélecteurs est ensuite appliqué. C'est une
variante bandit de Regret Matching à feedback partiel; l'inverse de probabilité
peut accroître la variance, que le plancher borne indirectement.

### B.3 Équilibre et interprétation

À un point fixe intérieur du réplicateur sans plancher, les utilités actives
sont égales. Pour rho positif et un support complet, la solution est

\[
x_i^*=\frac{R'_i-\operatorname{moyenne}(R')}{\rho}+\frac{1}{K}.
\]

Si cette formule donne des composantes négatives, une projection sur le
simplexe détermine le support actif : $x_i^*=\max((R'_i-c)/\rho,0)$, où
\(c\) est choisi pour que les composantes somment à un. Quand rho vaut zéro,
les stratégies ayant le gain maximal reçoivent la masse de probabilité
(répartie également en cas d'égalité). Le code calcule aussi la distance
entre $x_t$ et $x^*$. Comme le plancher mu modifie le point fixe exact,
cette distance est un diagnostic par rapport à l'équilibre du jeu sans
plancher, pas une preuve de convergence vers ce point.

Cette règle doit être décrite honnêtement. La matrice (A) est une matrice
stylisée construite à partir de récompenses empiriques et d'un terme de
congestion supposé. Les opérateurs ne participent pas à une interaction
stratégique observée. Lorsque rho vaut zéro, la mise à jour est une forme
d'exponential weights sur des gains mesurés. L'expérience teste donc si cette
mise à jour et sa pénalité de congestion aident dans un AG, et non si un jeu
réaliste entre opérateurs a été établi.

## C. Implémentation

Le noyau `GeneticAlgorithm` demande au sélecteur une probabilité, choisit un
opérateur puis lui transmet le résultat du lot pour mise à jour. Les formules
de roulette, de réplicateur et de Regret Matching sont isolées dans `src/operator_selectors.py` et
`src/game_component.py`; `src/hybrid.py` et `src/baselines.py` construisent
les sélecteurs réellement utilisés par les campagnes. `SingleOperatorSelector(k)`
fournit les cinq références statiques.

Le pool continu K=5 contient des mutations gaussiennes avec sigma égal à
0.01, 0.1 ou 0.3 fois l'étendue du domaine, une mutation de Cauchy et la
réinitialisation uniforme d'un gène. Le pool TSP contient swap, inversion,
insertion, scramble et Or-opt. Le pool K=2 historique reste disponible pour
l'ablation v1.

Le cœur ne dépend que de NumPy. Matplotlib produit les figures dans
`experiments/`; SciPy calcule les rangs, les tests de Wilcoxon et les tests
exacts de succès. Cette séparation permet de lancer l'AG sans ces deux
dépendances d'analyse. Le code et ses annotations restent compatibles avec
Python 3.8 ou plus récent.

## D. Protocole expérimental

### D.1 Instances, graines et budget

Le jeu de validation est disjoint du test : Schwefel-10D, Sphere-20D,
TSP-30 et TSP-40 synthétiques. Les graines de validation sont 5001 à 5010.
Il n'y a pas d'autre fichier TSPLIB local en dehors des instances du test; le
choix optionnel d'une instance TSPLIB de validation n'a donc pas été ajouté.
Les paramètres sont choisis sur les rangs moyens des médianes par instance,
puis enregistrés dans `results/chosen_params.json` avant le test.

Le test comprend Rastrigin-10D et -30D, Rosenbrock-10D et -30D, Ackley-10D,
Griewank-10D, TSP-20 et TSP-50 synthétiques, ainsi que eil51, berlin52, st70
et kroA100. Les instances synthétiques sont générées avec des graines fixes.
Les expériences utilisent 30 graines indépendantes, 1001 à 1030, appariées
entre méthodes. Les distances des quatre instances TSPLIB suivent la
convention EUC_2D arrondie.

Deux budgets sont utilisés. Le budget de comparaison est 2400 évaluations.
Le budget supérieur est 24000 évaluations pour 10 dimensions continues ou 20
villes, puis il augmente linéairement avec la dimension ou le nombre de villes.
Toutes les évaluations sont comptées, y compris celles du crédit
`pre_mutation`. Les traces par génération sont livrées en `.csv.gz`.

Les seuils de succès continus sont $f\leq10$ pour Rastrigin-10D,
$f\leq30$ pour Rastrigin-30D, $f\leq50$ et $f\leq150$ pour
Rosenbrock-10D et -30D, $f\leq1$ pour Ackley-10D et $f\leq0.1$ pour
Griewank-10D. Pour les TSP, le seuil principal est un écart d'au plus 10 % à
l'optimum TSPLIB; les taux à 5 % et 20 % sont aussi donnés. Pour TSP-20 et
TSP-50, la référence est le meilleur résultat de 30 runs de GA fixe à budget
long, avec des graines 9001 à 9030 indépendantes des graines de test.

### D.2 Validation et analyses statistiques

La grille de validation couvre les tailles de population 10, 20, 30 et 60;
les intervalles de mise à jour 5, 10 ou la population; et, pour le jeu,
eta égal à 0.35, 2 ou 5, rho égal à 0, 0.25 ou 0.5, et mu égal à 0.05, 0.10
ou 0.20. La roulette varie mu dans les mêmes valeurs. Les méthodes adaptatives
partagent ensuite, dans chaque famille, une population, un intervalle de mise
à jour et un plancher choisis conjointement sur la validation; le jeu choisit
en plus ses eta et rho. Les cinq opérateurs seuls sont aussi testés sur la
validation pour désigner le meilleur contrôle statique. Les sensibilités
ultérieures varient eta, rho, mu, l'intervalle, la population et K, sans
modifier les paramètres nominaux déjà gelés.

Pour chaque configuration et instance, les tableaux rapportent la moyenne,
l'écart-type, la médiane, l'IQR, le taux de succès, l'ERT
(évaluations totales divisées par le nombre de succès), la moyenne des
évaluations avant succès parmi les runs réussis et le temps mural. Les
comparaisons appariées confrontent le réplicateur et Regret Matching aux
références sur les mêmes graines. Elles utilisent Wilcoxon bilatéral et une
correction de Holm sur l'ensemble des instances, budgets et contrastes.
L'effet est donné par A12 orienté vers la première méthode du contraste, et
par l'intervalle bootstrap à 95 % de la différence médiane appariée. Les taux
de succès sont comparés par un test exact apparié. Une vue agrégée donne aussi
les victoires, égalités, défaites et le rang moyen.

## E. Résultats

Les nombres qui suivent sont rendus automatiquement depuis les CSV sauvegardés
par `experiments/report_tables.py`. Les résultats négatifs et les données
manquantes restent visibles.

### E.1 Paramètres gelés sur validation

<!-- AUTO_TUNED_CONFIG_START -->
| Famille | Méthode | Population | update_every | eta | rho | mu | K | Rang moyen validation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Continu | GA fixe | 10 | 10 | 0.35 | 0.25 | 0.2 | 5 | 1.5 |
| Continu | Roulette | 10 | 10 | 0.35 | 0.25 | 0.2 | 5 | 2.5 |
| Continu | Jeu | 10 | 10 | 5 | 0.25 | 0.2 | 5 | 4 |
| Continu | Meilleur opérateur statique k=3 | 10 | 10 | 0.35 | 0.25 | 0.1 | 5 | 6.5 |
| TSP | GA fixe | 10 | 5 | 0.35 | 0.25 | 0.1 | 5 | 1 |
| TSP | Roulette | 10 | 5 | 0.35 | 0.25 | 0.1 | 5 | 1.5 |
| TSP | Jeu | 10 | 5 | 0.35 | 0.5 | 0.1 | 5 | 5 |
| TSP | Meilleur opérateur statique k=2 | 10 | 5 | 0.35 | 0.25 | 0.1 | 5 | 2.5 |
<!-- AUTO_TUNED_CONFIG_END -->

### E.2 Version 1 vers version 2

La version 1 est conservée dans `results_v1/` et n'est pas modifiée. Une garde
de régression vérifie exactement les meilleurs résultats du jeu pour les
graines 1001 à 1010 sur Rastrigin-10D, TSP-20 et Berlin52. La série d'ablation
utilise les mêmes graines pour suivre successivement la correction du crédit,
la mise à jour toutes les 10 créations, le pool K=5 puis le seeding TSP. Pour
chaque étape, les différences appariées jeu-fixe et jeu-roulette sont
calculées.

<!-- AUTO_ABLATION_START -->
| Étape | Comparaison | Instances | Moyenne des différences médianes | Médiane des différences médianes | Gains / égalités / pertes |
| --- | --- | --- | --- | --- | --- |
| v1 (K=2, crédit parent1, par population) | Jeu − GA fixe | 12/12 | -1.273 | -0.763 | 8 / 0 / 4 |
| v1 (K=2, crédit parent1, par population) | Jeu − roulette | 12/12 | -61.569 | -0.032 | 8 / 0 / 4 |
| + crédit meilleur parent | Jeu − GA fixe | 12/12 | -31.542 | -3.136 | 9 / 0 / 3 |
| + crédit meilleur parent | Jeu − roulette | 12/12 | 39.536 | 0.016 | 5 / 0 / 7 |
| + mise à jour toutes les 10 créations | Jeu − GA fixe | 12/12 | -78.201 | -6.51 | 10 / 0 / 2 |
| + mise à jour toutes les 10 créations | Jeu − roulette | 12/12 | -103.15 | 0.028 | 5 / 0 / 7 |
| + pool K=5 | Jeu − GA fixe | 12/12 | 79.128 | -0.007 | 6 / 0 / 6 |
| + pool K=5 | Jeu − roulette | 12/12 | 109.873 | 2.481 | 3 / 0 / 9 |
| + seeding plus proche voisin (TSP) | Jeu − GA fixe | 12/12 | -1.79 | 0 | 5 / 5 / 2 |
| + seeding plus proche voisin (TSP) | Jeu − roulette | 12/12 | 0.471 | 0 | 2 / 5 / 5 |
<!-- AUTO_ABLATION_END -->

### E.3 Comparaison à 2400 évaluations

Le meilleur opérateur statique est désigné exclusivement sur les instances de
validation. La comparaison principale présente les médianes et IQR à côté des
moyennes et écarts-types. Pour les TSP, les succès à 5 %, 10 % et 20 % de
l'optimum sont distincts du simple fait de battre une tournée gloutonne.
Dans la colonne « Succès », le taux à 10 % est indiqué en premier, puis les
taux à 5 % et à 20 %.

<!-- AUTO_RESULTS_2400_START -->
| Instance | Méthode | Médiane | IQR | Moyenne ± écart-type | Succès | ERT | Évals. parmi succès | Temps moyen (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Rastrigin-10D | Fixe | 1.175 | 1.005 | 1.419 ± 0.846 | 30/30 au seuil | 711.2 | 711.2 | 0.059 |
| Rastrigin-10D | Roulette | 2.034 | 2.063 | 2.236 ± 1.402 | 30/30 au seuil | 764.5 | 764.5 | 0.071 |
| Rastrigin-10D | Réplicateur | 2.342 | 0.985 | 2.577 ± 1.312 | 30/30 au seuil | 796.9 | 796.9 | 0.087 |
| Rastrigin-10D | Regret Matching | 2.034 | 1.999 | 2.151 ± 1.242 | 30/30 au seuil | 753.6 | 753.6 | 0.07 |
| Rastrigin-10D | Meilleur opérateur statique (validation) | 4.423 | 3.659 | 5.675 ± 3.549 | 26/30 au seuil | 1578.3 | 1209.1 | 0.059 |
| Rastrigin-30D | Fixe | 47.647 | 13.494 | 48.664 ± 9.34 | 0/30 au seuil | — | — | 0.064 |
| Rastrigin-30D | Roulette | 49.103 | 15.289 | 49.967 ± 9.574 | 0/30 au seuil | — | — | 0.076 |
| Rastrigin-30D | Réplicateur | 56.298 | 15.356 | 56.391 ± 12.286 | 0/30 au seuil | — | — | 0.084 |
| Rastrigin-30D | Regret Matching | 54.556 | 15.171 | 54.243 ± 13.465 | 0/30 au seuil | — | — | 0.07 |
| Rastrigin-30D | Meilleur opérateur statique (validation) | 64.56 | 22.873 | 64.151 ± 16.069 | 0/30 au seuil | — | — | 0.058 |
| Rosenbrock-10D | Fixe | 7.614 | 2.697 | 6.357 ± 2.367 | 30/30 au seuil | 309.2 | 309.2 | 0.065 |
| Rosenbrock-10D | Roulette | 7.613 | 3.141 | 6.252 ± 2.196 | 30/30 au seuil | 315 | 315 | 0.077 |
| Rosenbrock-10D | Réplicateur | 6.975 | 2.008 | 8.195 ± 10.965 | 29/30 au seuil | 383.8 | 301 | 0.092 |
| Rosenbrock-10D | Regret Matching | 7.423 | 2.229 | 6.425 ± 2.378 | 30/30 au seuil | 338 | 338 | 0.071 |
| Rosenbrock-10D | Meilleur opérateur statique (validation) | 7.48 | 1.208 | 6.395 ± 2.332 | 30/30 au seuil | 349.6 | 349.6 | 0.065 |
| Rosenbrock-30D | Fixe | 63.7 | 48.175 | 71.673 ± 40.979 | 12/30 au seuil | 5475.1 | 1875.1 | 0.068 |
| Rosenbrock-30D | Roulette | 45.161 | 44.947 | 56.783 ± 29.783 | 16/30 au seuil | 4010.4 | 1910.4 | 0.081 |
| Rosenbrock-30D | Réplicateur | 36.233 | 40.924 | 51.569 ± 31.077 | 18/30 au seuil | 3234 | 1634 | 0.097 |
| Rosenbrock-30D | Regret Matching | 54.511 | 47.462 | 55.793 ± 26.25 | 14/30 au seuil | 4427.7 | 1684.9 | 0.075 |
| Rosenbrock-30D | Meilleur opérateur statique (validation) | 29.686 | 50.277 | 50.568 ± 32.649 | 19/30 au seuil | 3013.1 | 1623.6 | 0.071 |
| Ackley-10D | Fixe | 0.167 | 0.08 | 0.183 ± 0.065 | 30/30 au seuil | 1067.3 | 1067.3 | 0.074 |
| Ackley-10D | Roulette | 0.125 | 0.046 | 0.128 ± 0.032 | 30/30 au seuil | 886.8 | 886.8 | 0.082 |
| Ackley-10D | Réplicateur | 0.124 | 0.062 | 0.128 ± 0.044 | 30/30 au seuil | 932.9 | 932.9 | 0.098 |
| Ackley-10D | Regret Matching | 0.08 | 0.031 | 0.088 ± 0.054 | 30/30 au seuil | 869 | 869 | 0.076 |
| Ackley-10D | Meilleur opérateur statique (validation) | 0.075 | 0.042 | 0.076 ± 0.03 | 30/30 au seuil | 903.5 | 903.5 | 0.069 |
| Griewank-10D | Fixe | 0.301 | 0.138 | 0.297 ± 0.091 | 0/30 au seuil | — | — | 0.069 |
| Griewank-10D | Roulette | 0.268 | 0.08 | 0.279 ± 0.09 | 0/30 au seuil | — | — | 0.08 |
| Griewank-10D | Réplicateur | 0.205 | 0.072 | 0.233 ± 0.083 | 0/30 au seuil | — | — | 0.094 |
| Griewank-10D | Regret Matching | 0.198 | 0.087 | 0.201 ± 0.091 | 1/30 au seuil | 71766 | 2166 | 0.078 |
| Griewank-10D | Meilleur opérateur statique (validation) | 0.161 | 0.059 | 0.172 ± 0.053 | 2/30 au seuil | 35662.5 | 2062.5 | 0.067 |
| TSP-20 | Fixe | 442.314 | 60.988 | 451.379 ± 42.868 | 9/30 (10%); 4/30 / 19/30 | 7332.8 | 1732.8 | 0.085 |
| TSP-20 | Roulette | 453.31 | 55.413 | 453.521 ± 37.211 | 7/30 (10%); 4/30 / 16/30 | 9743.1 | 1857.4 | 0.102 |
| TSP-20 | Réplicateur | 450.775 | 62.607 | 457.069 ± 36.301 | 6/30 (10%); 1/30 / 17/30 | 11519 | 1919 | 0.123 |
| TSP-20 | Regret Matching | 435.14 | 47.854 | 442.824 ± 32.066 | 12/30 (10%); 4/30 / 20/30 | 5234.5 | 1634.5 | 0.103 |
| TSP-20 | Meilleur opérateur statique (validation) | 461.524 | 71.892 | 463.355 ± 42.118 | 9/30 (10%); 1/30 / 15/30 | 7376.2 | 1776.2 | 0.088 |
| TSP-50 | Fixe | 1122.028 | 78.245 | 1119.602 ± 52.864 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.104 |
| TSP-50 | Roulette | 1107.845 | 89.077 | 1110.93 ± 65.819 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.123 |
| TSP-50 | Réplicateur | 1122.98 | 98.306 | 1123.437 ± 78.133 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.153 |
| TSP-50 | Regret Matching | 1098.864 | 96.937 | 1100.13 ± 81.125 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.109 |
| TSP-50 | Meilleur opérateur statique (validation) | 1086.067 | 111.504 | 1087.799 ± 63.653 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.107 |
| eil51 | Fixe | 746 | 46.75 | 743.333 ± 34.933 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.099 |
| eil51 | Roulette | 752 | 48.75 | 752.867 ± 36.808 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.125 |
| eil51 | Réplicateur | 746 | 53 | 750.767 ± 41.846 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.149 |
| eil51 | Regret Matching | 751 | 27.75 | 744.233 ± 30.208 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.113 |
| eil51 | Meilleur opérateur statique (validation) | 722 | 66.75 | 729.433 ± 45.191 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.114 |
| Berlin52 | Fixe | 12978.5 | 498.25 | 13149 ± 586.771 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.108 |
| Berlin52 | Roulette | 12836 | 574.75 | 12783.9 ± 522.296 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.13 |
| Berlin52 | Réplicateur | 13097 | 777 | 13027.7 ± 608.746 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.15 |
| Berlin52 | Regret Matching | 12618 | 820.75 | 12680.067 ± 519.422 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.113 |
| Berlin52 | Meilleur opérateur statique (validation) | 12695 | 707.25 | 12671.467 ± 639.979 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.115 |
| st70 | Fixe | 1627 | 77 | 1614.167 ± 70.081 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.108 |
| st70 | Roulette | 1633 | 83 | 1631.267 ± 73.252 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.122 |
| st70 | Réplicateur | 1626 | 71.5 | 1619.467 ± 67.209 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.149 |
| st70 | Regret Matching | 1592 | 92.25 | 1604.467 ± 94.934 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.118 |
| st70 | Meilleur opérateur statique (validation) | 1578.5 | 91 | 1583.6 ± 75.299 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.11 |
| kroA100 | Fixe | 75146 | 4672 | 75372.467 ± 2886.161 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.106 |
| kroA100 | Roulette | 73577 | 5139.75 | 74369.933 ± 3839.934 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.146 |
| kroA100 | Réplicateur | 73850 | 4874.5 | 74755.667 ± 3457.658 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.173 |
| kroA100 | Regret Matching | 72467 | 5253 | 72533.867 ± 3733.695 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.135 |
| kroA100 | Meilleur opérateur statique (validation) | 71553.5 | 4066.25 | 71982.933 ± 3784.389 | 0/30 (10%); 0/30 / 0/30 | — | — | 0.132 |
<!-- AUTO_RESULTS_2400_END -->

Les figures 1 et 2 montrent la convergence à 2 400 évaluations sur une
instance continue et sur un TSP. Sur Rastrigin-10D, les courbes des méthodes
adaptatives et du GA fixe sont presque confondues; le meilleur opérateur
statique choisi sur validation converge plus lentement. La figure 3 résume la
dispersion des meilleurs résultats sur les 12 instances de test, sur une
échelle $\log(1+f)$.

![Convergence sur Rastrigin-10D à 2 400 évaluations](../results/convergence_rastrigin10_2400.png)

*Figure 1. Convergence sur Rastrigin-10D au budget comparable.*

![Convergence sur TSP-20 à 2 400 évaluations](../results/convergence_tsp20_2400.png)

*Figure 2. Convergence sur TSP-20 au budget comparable.*

![Distribution des meilleurs résultats sur les 12 instances](../results/test_boxplots.png)

*Figure 3. Boîtes à moustaches des meilleurs résultats par instance, à l’échelle $\log(1+f)$.*

### E.4 Budget supérieur et inférences appariées

<!-- AUTO_RESULTS_LARGE_START -->
| Instance | Méthode | Médiane | IQR | Moyenne ± écart-type | Succès | ERT | Évals. parmi succès | Temps moyen (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Rastrigin-10D | Fixe | 0 | 0 | 0 ± 0 | 30/30 au seuil | 711.2 | 711.2 | 0.644 |
| Rastrigin-10D | Roulette | 0 | 0 | 0 ± 0 | 30/30 au seuil | 764.5 | 764.5 | 0.742 |
| Rastrigin-10D | Réplicateur | 0 | 0 | 0 ± 0 | 30/30 au seuil | 796.9 | 796.9 | 0.948 |
| Rastrigin-10D | Regret Matching | 0 | 0 | 0 ± 0 | 30/30 au seuil | 753.6 | 753.6 | 0.685 |
| Rastrigin-10D | Meilleur opérateur statique (validation) | 0 | 0 | 0 ± 0 | 30/30 au seuil | 1414.6 | 1414.6 | 0.642 |
| Rastrigin-30D | Fixe | 0.024 | 0.014 | 0.025 ± 0.01 | 30/30 au seuil | 13625.7 | 13625.7 | 1.977 |
| Rastrigin-30D | Roulette | 0.024 | 0.011 | 0.025 ± 0.009 | 30/30 au seuil | 14680.5 | 14680.5 | 2.392 |
| Rastrigin-30D | Réplicateur | 0.018 | 0.01 | 0.053 ± 0.183 | 30/30 au seuil | 15117.2 | 15117.2 | 2.797 |
| Rastrigin-30D | Regret Matching | 0.011 | 0.014 | 0.082 ± 0.254 | 30/30 au seuil | 15833.1 | 15833.1 | 2.137 |
| Rastrigin-30D | Meilleur opérateur statique (validation) | 0.013 | 0.009 | 0.107 ± 0.374 | 30/30 au seuil | 18899.6 | 18899.6 | 1.93 |
| Rosenbrock-10D | Fixe | 6.157 | 1.692 | 5.087 ± 2.007 | 30/30 au seuil | 309.2 | 309.2 | 0.693 |
| Rosenbrock-10D | Roulette | 5.986 | 2.289 | 4.862 ± 1.981 | 30/30 au seuil | 315 | 315 | 0.807 |
| Rosenbrock-10D | Réplicateur | 5.653 | 1.33 | 4.795 ± 1.919 | 30/30 au seuil | 436.5 | 436.5 | 0.968 |
| Rosenbrock-10D | Regret Matching | 5.436 | 1.237 | 4.703 ± 2.042 | 30/30 au seuil | 338 | 338 | 0.719 |
| Rosenbrock-10D | Meilleur opérateur statique (validation) | 5.306 | 1.497 | 4.475 ± 1.753 | 30/30 au seuil | 349.6 | 349.6 | 0.669 |
| Rosenbrock-30D | Fixe | 26.646 | 2.69 | 30.47 ± 17.311 | 27/30 au seuil | 12390.3 | 4390.3 | 2.026 |
| Rosenbrock-30D | Roulette | 26.734 | 0.741 | 30.914 ± 16.489 | 27/30 au seuil | 10794.3 | 2794.3 | 2.399 |
| Rosenbrock-30D | Réplicateur | 26.521 | 0.923 | 25.715 ± 2.108 | 30/30 au seuil | 4435 | 4435 | 2.813 |
| Rosenbrock-30D | Regret Matching | 26.085 | 1.166 | 28.888 ± 13.645 | 28/30 au seuil | 9057.5 | 3914.6 | 2.226 |
| Rosenbrock-30D | Meilleur opérateur statique (validation) | 26.301 | 0.991 | 29.088 ± 13.726 | 28/30 au seuil | 9497.7 | 4354.8 | 2.023 |
| Ackley-10D | Fixe | 0.009 | 0.004 | 0.009 ± 0.002 | 30/30 au seuil | 1067.3 | 1067.3 | 0.709 |
| Ackley-10D | Roulette | 0.008 | 0.003 | 0.009 ± 0.002 | 30/30 au seuil | 886.8 | 886.8 | 0.846 |
| Ackley-10D | Réplicateur | 0.009 | 0.002 | 0.009 ± 0.002 | 30/30 au seuil | 932.9 | 932.9 | 0.995 |
| Ackley-10D | Regret Matching | 0.004 | 0.002 | 0.005 ± 0.001 | 30/30 au seuil | 869 | 869 | 0.778 |
| Ackley-10D | Meilleur opérateur statique (validation) | 0.005 | 0.002 | 0.005 ± 0.001 | 30/30 au seuil | 903.5 | 903.5 | 0.704 |
| Griewank-10D | Fixe | 0.042 | 0.03 | 0.041 ± 0.021 | 30/30 au seuil | 8460 | 8460 | 0.697 |
| Griewank-10D | Roulette | 0.034 | 0.036 | 0.038 ± 0.022 | 30/30 au seuil | 7675.2 | 7675.2 | 0.804 |
| Griewank-10D | Réplicateur | 0.04 | 0.022 | 0.041 ± 0.019 | 30/30 au seuil | 6998.7 | 6998.7 | 0.948 |
| Griewank-10D | Regret Matching | 0.02 | 0.021 | 0.023 ± 0.014 | 30/30 au seuil | 4536.2 | 4536.2 | 0.763 |
| Griewank-10D | Meilleur opérateur statique (validation) | 0.029 | 0.029 | 0.031 ± 0.02 | 30/30 au seuil | 4389.4 | 4389.4 | 0.669 |
| TSP-20 | Fixe | 386.375 | 0 | 386.375 ± 0 | 30/30 (10%); 30/30 / 30/30 | 3331.9 | 3331.9 | 0.866 |
| TSP-20 | Roulette | 386.375 | 0 | 386.375 ± 0 | 30/30 (10%); 30/30 / 30/30 | 3874.4 | 3874.4 | 1.029 |
| TSP-20 | Réplicateur | 386.375 | 0 | 386.375 ± 0 | 30/30 (10%); 30/30 / 30/30 | 3973.2 | 3973.2 | 1.37 |
| TSP-20 | Regret Matching | 386.375 | 0 | 386.375 ± 0 | 30/30 (10%); 30/30 / 30/30 | 3572.2 | 3572.2 | 0.986 |
| TSP-20 | Meilleur opérateur statique (validation) | 386.375 | 0 | 393.654 ± 18.894 | 26/30 (10%); 26/30 / 30/30 | 7369.2 | 3676.9 | 0.988 |
| TSP-50 | Fixe | 663.89 | 35.317 | 667.863 ± 27.415 | 3/30 (10%); 0/30 / 25/30 | 5.92e+05 | 51590.3 | 2.566 |
| TSP-50 | Roulette | 652.441 | 55.098 | 653.046 ± 32.142 | 10/30 (10%); 1/30 / 26/30 | 1.63e+05 | 43143.3 | 2.91 |
| TSP-50 | Réplicateur | 657.421 | 49.505 | 655.018 ± 34.94 | 10/30 (10%); 2/30 / 27/30 | 1.65e+05 | 45413.9 | 3.484 |
| TSP-50 | Regret Matching | 649.227 | 31.182 | 653.013 ± 36.309 | 6/30 (10%); 4/30 / 26/30 | 2.76e+05 | 36132.3 | 2.73 |
| TSP-50 | Meilleur opérateur statique (validation) | 677.982 | 46.921 | 679.398 ± 32.823 | 3/30 (10%); 0/30 / 19/30 | 5.78e+05 | 37760.7 | 2.539 |
| eil51 | Fixe | 486 | 30.75 | 489.567 ± 22.857 | 7/30 (10%); 0/30 / 25/30 | 2.49e+05 | 47975.1 | 2.691 |
| eil51 | Roulette | 476 | 24.25 | 480.533 ± 15.874 | 7/30 (10%); 0/30 / 29/30 | 2.51e+05 | 50111 | 2.961 |
| eil51 | Réplicateur | 487 | 34 | 489.267 ± 22.077 | 5/30 (10%); 1/30 / 23/30 | 3.49e+05 | 43497.2 | 3.7 |
| eil51 | Regret Matching | 482 | 20.25 | 483.7 ± 23.225 | 6/30 (10%); 1/30 / 28/30 | 2.94e+05 | 49033.3 | 2.831 |
| eil51 | Meilleur opérateur statique (validation) | 487 | 21.5 | 489.433 ± 17.82 | 2/30 (10%); 0/30 / 25/30 | 9.16e+05 | 59320 | 2.772 |
| Berlin52 | Fixe | 8885 | 685 | 8845.833 ± 382.079 | 1/30 (10%); 0/30 / 19/30 | 1.85e+06 | 35712 | 2.668 |
| Berlin52 | Roulette | 8702.5 | 516.5 | 8700.833 ± 373.8 | 4/30 (10%); 0/30 / 25/30 | 4.58e+05 | 52617 | 3.093 |
| Berlin52 | Réplicateur | 8582 | 384.75 | 8619.067 ± 357.319 | 4/30 (10%); 0/30 / 27/30 | 4.54e+05 | 48343 | 3.645 |
| Berlin52 | Regret Matching | 8792.5 | 616 | 8822.1 ± 501.698 | 5/30 (10%); 2/30 / 22/30 | 3.6e+05 | 48244 | 2.918 |
| Berlin52 | Meilleur opérateur statique (validation) | 8833 | 685.75 | 8867.733 ± 443.481 | 3/30 (10%); 0/30 / 19/30 | 6.01e+05 | 39509 | 2.82 |
| st70 | Fixe | 865 | 71.5 | 875.233 ± 49.74 | 0/30 (10%); 0/30 / 2/30 | — | — | 3.923 |
| st70 | Roulette | 851.5 | 62.5 | 865 ± 48.514 | 0/30 (10%); 0/30 / 4/30 | — | — | 4.084 |
| st70 | Réplicateur | 888.5 | 45.25 | 882.067 ± 39.329 | 0/30 (10%); 0/30 / 2/30 | — | — | 4.569 |
| st70 | Regret Matching | 860 | 77.5 | 856.233 ± 53.295 | 0/30 (10%); 0/30 / 7/30 | — | — | 4.168 |
| st70 | Meilleur opérateur statique (validation) | 871.5 | 93.5 | 867.233 ± 55.905 | 0/30 (10%); 0/30 / 4/30 | — | — | 3.48 |
| kroA100 | Fixe | 33215.5 | 2333.75 | 33053.6 ± 1748.205 | 0/30 (10%); 0/30 / 0/30 | — | — | 5.719 |
| kroA100 | Roulette | 33533 | 2998 | 33591.067 ± 2356.309 | 0/30 (10%); 0/30 / 0/30 | — | — | 5.872 |
| kroA100 | Réplicateur | 32949.5 | 3074.75 | 33004.533 ± 1989.109 | 0/30 (10%); 0/30 / 0/30 | — | — | 7.539 |
| kroA100 | Regret Matching | 32571 | 2566 | 32320.967 ± 2157.614 | 0/30 (10%); 0/30 / 0/30 | — | — | 6.207 |
| kroA100 | Meilleur opérateur statique (validation) | 33594.5 | 2309.5 | 33522.067 ± 2117.017 | 0/30 (10%); 0/30 / 0/30 | — | — | 5.853 |
<!-- AUTO_RESULTS_LARGE_END -->

La figure 4 présente la convergence sur Rosenbrock-30D au budget supérieur,
où le réplicateur atteint le seuil sur 30 runs sur 30, contre 27 pour le GA
fixe et la roulette.

![Convergence sur Rosenbrock-30D au budget supérieur](../results/convergence_rosenbrock30_scaled_large.png)

*Figure 4. Convergence sur Rosenbrock-30D au budget supérieur mis à l’échelle.*

### Écart à l'optimum et coût sur Berlin52

L'optimum TSPLIB de Berlin52 est 7 542. Le tableau exprime la qualité des
solutions en écart relatif à cet optimum et rapporte le temps moyen ainsi que
le surcoût par rapport au GA fixe. Ces métriques sont recalculées depuis les
runs de test, sans nouvelle sélection de paramètres.

<!-- AUTO_BERLIN_GAP_START -->
| Budget | Méthode | Runs | Valeur moyenne | Écart moyen à l'optimum | Temps moyen (s) | Surcoût vs GA fixe |
| --- | --- | --- | --- | --- | --- | --- |
| 2 400 | GA fixe | 30 | 13149 | 74.34% | 0.108 | 0% |
| 2 400 | Réplicateur | 30 | 13027.7 | 72.74% | 0.15 | 38.2% |
| 2 400 | Regret Matching | 30 | 12680.067 | 68.13% | 0.113 | 4.2% |
| 2 400 | Roulette | 30 | 12783.9 | 69.5% | 0.13 | 20% |
| Supérieur mis à l'échelle | GA fixe | 30 | 8845.833 | 17.29% | 2.668 | 0% |
| Supérieur mis à l'échelle | Réplicateur | 30 | 8619.067 | 14.28% | 3.645 | 36.6% |
| Supérieur mis à l'échelle | Regret Matching | 30 | 8822.1 | 16.97% | 2.918 | 9.4% |
| Supérieur mis à l'échelle | Roulette | 30 | 8700.833 | 15.37% | 3.093 | 15.9% |
<!-- AUTO_BERLIN_GAP_END -->

![Convergence sur Berlin52 au budget supérieur](../results/convergence_berlin52_scaled_large.png)

*Figure 5. Convergence sur Berlin52 au budget supérieur mis à l’échelle.*

### Nouvelle méthode : Regret Matching

Regret Matching est évalué sur les mêmes 12 instances, graines, budgets et
opérateurs que les méthodes de référence. Il reçoit les paramètres de
population et de mise à jour gelés pour le réplicateur; son taux
d'apprentissage et sa congestion ne sont pas utilisés. Comme chaque run
n'observe que l'opérateur sélectionné, l'algorithme utilise des récompenses
pondérées par l'inverse de la probabilité de sélection; le plancher de
probabilité garantit cette exploration. A12 supérieur à 0,5 favorise le
réplicateur dans le tableau.

<!-- AUTO_REGRET_MATCHING_START -->
Comparaison directe avec le réplicateur :

| Instance | Budget | Médiane réplicateur | Médiane Regret Matching | A12 (réplicateur meilleur) | p de Wilcoxon, Holm |
| --- | --- | --- | --- | --- | --- |
| Rastrigin-10D | 2 400 | 2.342 | 2.034 | 0.406 | 1 |
| Rastrigin-30D | 2 400 | 56.298 | 54.556 | 0.437 | 1 |
| Rosenbrock-10D | 2 400 | 6.975 | 7.423 | 0.548 | 1 |
| Rosenbrock-30D | 2 400 | 36.233 | 54.511 | 0.59 | 1 |
| Ackley-10D | 2 400 | 0.124 | 0.08 | 0.193 | 0.0154 |
| Griewank-10D | 2 400 | 0.205 | 0.198 | 0.382 | 1 |
| TSP-20 | 2 400 | 450.775 | 435.14 | 0.39 | 1 |
| TSP-50 | 2 400 | 1122.98 | 1098.864 | 0.399 | 1 |
| eil51 | 2 400 | 746 | 751 | 0.476 | 1 |
| Berlin52 | 2 400 | 13097 | 12618 | 0.339 | 1 |
| st70 | 2 400 | 1626 | 1592 | 0.428 | 1 |
| kroA100 | 2 400 | 73850 | 72467 | 0.326 | 1 |
| Rastrigin-10D | Supérieur mis à l'échelle | 0 | 0 | 0.042 | 0 |
| Rastrigin-30D | Supérieur mis à l'échelle | 0.018 | 0.011 | 0.342 | 1 |
| Rosenbrock-10D | Supérieur mis à l'échelle | 5.653 | 5.436 | 0.458 | 1 |
| Rosenbrock-30D | Supérieur mis à l'échelle | 26.521 | 26.085 | 0.348 | 1 |
| Ackley-10D | Supérieur mis à l'échelle | 0.009 | 0.004 | 0.019 | 0 |
| Griewank-10D | Supérieur mis à l'échelle | 0.04 | 0.02 | 0.231 | 0.1836 |
| TSP-20 | Supérieur mis à l'échelle | 386.375 | 386.375 | 0.57 | 1 |
| TSP-50 | Supérieur mis à l'échelle | 657.421 | 649.227 | 0.484 | 1 |
| eil51 | Supérieur mis à l'échelle | 487 | 482 | 0.404 | 1 |
| Berlin52 | Supérieur mis à l'échelle | 8582 | 8792.5 | 0.636 | 1 |
| st70 | Supérieur mis à l'échelle | 888.5 | 860 | 0.339 | 1 |
| kroA100 | Supérieur mis à l'échelle | 32949.5 | 32571 | 0.418 | 1 |

Comparaisons de Regret Matching aux références :

| Budget | Référence | Instances où RM est meilleur | Instances où RM est moins bon | Différences significatives après Holm |
| --- | --- | --- | --- | --- |
| 2 400 | GA fixe | 8/12 | 4/12 | 2 |
| 2 400 | Roulette | 11/12 | 1/12 | 1 |
| 2 400 | Meilleur opérateur statique | 3/12 | 9/12 | 1 |
| Supérieur mis à l'échelle | GA fixe | 11/12 | 0/12 | 2 |
| Supérieur mis à l'échelle | Roulette | 8/12 | 3/12 | 2 |
| Supérieur mis à l'échelle | Meilleur opérateur statique | 8/12 | 3/12 | 0 |

Regret Matching contre GA fixe — à 2 400 évaluations : médiane plus basse sur 8/12 instances et plus haute sur 4; contrastes significatifs : Ackley-10D (RM meilleur), Griewank-10D (RM meilleur).

Regret Matching contre Roulette — à 2 400 évaluations : médiane plus basse sur 11/12 instances et plus haute sur 1; contrastes significatifs : Ackley-10D (RM meilleur).

Regret Matching contre Meilleur opérateur statique — à 2 400 évaluations : médiane plus basse sur 3/12 instances et plus haute sur 9; contrastes significatifs : Rastrigin-10D (RM meilleur).

Regret Matching contre GA fixe — au budget supérieur mis à l'échelle : médiane plus basse sur 11/12 instances et plus haute sur 0; contrastes significatifs : Ackley-10D (RM meilleur), Rastrigin-10D (RM meilleur).

Regret Matching contre Roulette — au budget supérieur mis à l'échelle : médiane plus basse sur 8/12 instances et plus haute sur 3; contrastes significatifs : Ackley-10D (RM meilleur), Rastrigin-10D (RM meilleur).

Regret Matching contre Meilleur opérateur statique — au budget supérieur mis à l'échelle : médiane plus basse sur 8/12 instances et plus haute sur 3; aucun contraste n'est significatif.
<!-- AUTO_REGRET_MATCHING_END -->

Les figures 6 et 7 montrent l'évolution moyenne des probabilités de sélection
de Regret Matching. Sur TSP-20, elles se stabilisent tôt : l'opérateur 3 est
le moins utilisé (environ 0,07 en fin de run), tandis que les opérateurs 1, 2
et 4 se situent entre 0,25 et 0,27.

![Probabilités de sélection de Regret Matching sur Rastrigin-10D](../results/regret_matching_dynamics_rastrigin10.png)

*Figure 6. Probabilités de sélection de Regret Matching sur Rastrigin-10D.*

![Probabilités de sélection de Regret Matching sur TSP-20](../results/regret_matching_dynamics_tsp20.png)

*Figure 7. Probabilités de sélection de Regret Matching sur TSP-20.*

Les tests ci-dessous incluent la différence médiane, son intervalle bootstrap,
l'effet A12, la valeur p de Wilcoxon corrigée et la comparaison exacte des
succès. La correction de Holm couvre les deux budgets, les 12 instances et
les références et les deux méthodes adaptatives comparées.

<!-- AUTO_TESTS_START -->
| Instance | Comparaison | Différence médiane appariée | IC bootstrap 95 % | A12 (première méthode meilleure) | p de Wilcoxon, Holm | p succès exacte, Holm |
| --- | --- | --- | --- | --- | --- | --- |
| Ackley-10D | Jeu / GA fixe | -0.047 | [-0.077; -0.014] | 0.78 | 0.1308 | 1 |
| Ackley-10D | Jeu / roulette | 0.008 | [-0.02; 0.021] | 0.523 | 1 | 1 |
| Ackley-10D | Jeu / meilleur opérateur statique | 0.046 | [0.027; 0.068] | 0.16 | 0.0003 | 1 |
| Ackley-10D | Réplicateur / Regret Matching | 0.03 | [0.012; 0.053] | 0.193 | 0.0154 | 1 |
| Berlin52 | Jeu / GA fixe | -188.5 | [-333; 245] | 0.526 | 1 | 1 |
| Berlin52 | Jeu / roulette | 149.5 | [-99; 558.5] | 0.384 | 1 | 1 |
| Berlin52 | Jeu / meilleur opérateur statique | 340.5 | [-111.5; 647] | 0.316 | 1 | 1 |
| Berlin52 | Réplicateur / Regret Matching | 347.5 | [45; 635.5] | 0.339 | 1 | 1 |
| eil51 | Jeu / GA fixe | -11 | [-22.5; 27] | 0.446 | 1 | 1 |
| eil51 | Jeu / roulette | -0.5 | [-29; 22] | 0.517 | 1 | 1 |
| eil51 | Jeu / meilleur opérateur statique | 22.5 | [-8.5; 62.5] | 0.356 | 1 | 1 |
| eil51 | Réplicateur / Regret Matching | 7 | [-23; 24] | 0.476 | 1 | 1 |
| Griewank-10D | Jeu / GA fixe | -0.076 | [-0.124; -0.006] | 0.712 | 1 | 1 |
| Griewank-10D | Jeu / roulette | -0.059 | [-0.071; -0.033] | 0.679 | 0.6577 | 1 |
| Griewank-10D | Jeu / meilleur opérateur statique | 0.055 | [0.003; 0.089] | 0.266 | 0.616 | 1 |
| Griewank-10D | Réplicateur / Regret Matching | 0.029 | [-0.013; 0.082] | 0.382 | 1 | 1 |
| kroA100 | Jeu / GA fixe | -1579.5 | [-3390; 1562.5] | 0.576 | 1 | 1 |
| kroA100 | Jeu / roulette | -727 | [-2498; 3572.5] | 0.471 | 1 | 1 |
| kroA100 | Jeu / meilleur opérateur statique | 2291.5 | [865.5; 4529] | 0.277 | 0.299 | 1 |
| kroA100 | Réplicateur / Regret Matching | 2027 | [-604; 4313] | 0.326 | 1 | 1 |
| Rastrigin-10D | Jeu / GA fixe | 1.035 | [0.49; 1.49] | 0.229 | 0.1006 | 1 |
| Rastrigin-10D | Jeu / roulette | 0.992 | [-1.035; 1.384] | 0.404 | 1 | 1 |
| Rastrigin-10D | Jeu / meilleur opérateur statique | -2.793 | [-3.95; -0.949] | 0.861 | 0.0029 | 1 |
| Rastrigin-10D | Réplicateur / Regret Matching | 0.709 | [-0.611; 1.106] | 0.406 | 1 | 1 |
| Rastrigin-30D | Jeu / GA fixe | 12.808 | [7.675; 15.403] | 0.308 | 1 | 1 |
| Rastrigin-30D | Jeu / roulette | 6.12 | [-0.899; 14.475] | 0.35 | 1 | 1 |
| Rastrigin-30D | Jeu / meilleur opérateur statique | -5.887 | [-14.256; 5.29] | 0.648 | 1 | 1 |
| Rastrigin-30D | Réplicateur / Regret Matching | 1.394 | [-8.677; 8.403] | 0.437 | 1 | 1 |
| Rosenbrock-10D | Jeu / GA fixe | -0.188 | [-0.61; 0.177] | 0.582 | 1 | 1 |
| Rosenbrock-10D | Jeu / roulette | -0.201 | [-0.736; 0.343] | 0.538 | 1 | 1 |
| Rosenbrock-10D | Jeu / meilleur opérateur statique | -0.193 | [-0.65; 0.365] | 0.534 | 1 | 1 |
| Rosenbrock-10D | Réplicateur / Regret Matching | 0.408 | [-0.207; 0.697] | 0.548 | 1 | 1 |
| Rosenbrock-30D | Jeu / GA fixe | -18.495 | [-35.227; -2.268] | 0.68 | 1 | 1 |
| Rosenbrock-30D | Jeu / roulette | -2.675 | [-8.339; 2.269] | 0.608 | 1 | 1 |
| Rosenbrock-30D | Jeu / meilleur opérateur statique | 0.781 | [-1.176; 15.26] | 0.447 | 1 | 1 |
| Rosenbrock-30D | Réplicateur / Regret Matching | -0.276 | [-5.921; 6.725] | 0.59 | 1 | 1 |
| st70 | Jeu / GA fixe | 9 | [-39; 44.5] | 0.468 | 1 | 1 |
| st70 | Jeu / roulette | 12 | [-45; 33] | 0.539 | 1 | 1 |
| st70 | Jeu / meilleur opérateur statique | 38 | [-21.5; 83.5] | 0.35 | 1 | 1 |
| st70 | Réplicateur / Regret Matching | 12 | [-44; 69] | 0.428 | 1 | 1 |
| TSP-20 | Jeu / GA fixe | -3.908 | [-20.589; 36.972] | 0.437 | 1 | 1 |
| TSP-20 | Jeu / roulette | -3.901 | [-13.867; 24.761] | 0.479 | 1 | 1 |
| TSP-20 | Jeu / meilleur opérateur statique | -1.256 | [-34.309; 13.993] | 0.539 | 1 | 1 |
| TSP-20 | Réplicateur / Regret Matching | 2.882 | [-7.302; 27.416] | 0.39 | 1 | 1 |
| TSP-50 | Jeu / GA fixe | 9.843 | [-67.015; 61.457] | 0.48 | 1 | 1 |
| TSP-50 | Jeu / roulette | 10.457 | [-21.594; 41.656] | 0.433 | 1 | 1 |
| TSP-50 | Jeu / meilleur opérateur statique | 41.43 | [-1.234; 74.634] | 0.361 | 1 | 1 |
| TSP-50 | Réplicateur / Regret Matching | -0.828 | [-31.259; 81.258] | 0.399 | 1 | 1 |

| Instance | Comparaison | Différence médiane appariée | IC bootstrap 95 % | A12 (première méthode meilleure) | p de Wilcoxon, Holm | p succès exacte, Holm |
| --- | --- | --- | --- | --- | --- | --- |
| Ackley-10D | Jeu / GA fixe | 0.001 | [-0.001; 0.002] | 0.478 | 1 | 1 |
| Ackley-10D | Jeu / roulette | 0.001 | [-0; 0.002] | 0.402 | 1 | 1 |
| Ackley-10D | Jeu / meilleur opérateur statique | 0.005 | [0.003; 0.005] | 0.009 | 0 | 1 |
| Ackley-10D | Réplicateur / Regret Matching | 0.004 | [0.004; 0.006] | 0.019 | 0 | 1 |
| Berlin52 | Jeu / GA fixe | -249.5 | [-521.5; 43.35] | 0.677 | 1 | 1 |
| Berlin52 | Jeu / roulette | -67.5 | [-212.5; 69.5] | 0.562 | 1 | 1 |
| Berlin52 | Jeu / meilleur opérateur statique | -231 | [-416; -114.475] | 0.69 | 1 | 1 |
| Berlin52 | Réplicateur / Regret Matching | -127 | [-409; 25] | 0.636 | 1 | 1 |
| eil51 | Jeu / GA fixe | 9 | [-13; 20] | 0.487 | 1 | 1 |
| eil51 | Jeu / roulette | 11 | [-2.762; 16.5] | 0.368 | 1 | 1 |
| eil51 | Jeu / meilleur opérateur statique | 7.5 | [-14.762; 23.5] | 0.502 | 1 | 1 |
| eil51 | Réplicateur / Regret Matching | 16 | [-7.5; 22] | 0.404 | 1 | 1 |
| Griewank-10D | Jeu / GA fixe | -0 | [-0.013; 0.01] | 0.498 | 1 | 1 |
| Griewank-10D | Jeu / roulette | 0.007 | [-0.004; 0.012] | 0.446 | 1 | 1 |
| Griewank-10D | Jeu / meilleur opérateur statique | 0.013 | [0.006; 0.019] | 0.353 | 1 | 1 |
| Griewank-10D | Réplicateur / Regret Matching | 0.024 | [0.008; 0.033] | 0.231 | 0.1836 | 1 |
| kroA100 | Jeu / GA fixe | 371.5 | [-848; 1357.5] | 0.498 | 1 | 1 |
| kroA100 | Jeu / roulette | -439 | [-1083; 621] | 0.559 | 1 | 1 |
| kroA100 | Jeu / meilleur opérateur statique | -513.5 | [-2003.5; 940] | 0.563 | 1 | 1 |
| kroA100 | Réplicateur / Regret Matching | 429.5 | [-724.5; 2098] | 0.418 | 1 | 1 |
| Rastrigin-10D | Jeu / GA fixe | 0 | [-0; 0] | 0.496 | 1 | 1 |
| Rastrigin-10D | Jeu / roulette | 0 | [-0; 0] | 0.403 | 1 | 1 |
| Rastrigin-10D | Jeu / meilleur opérateur statique | 0 | [0; 0] | 0.038 | 0 | 1 |
| Rastrigin-10D | Réplicateur / Regret Matching | 0 | [0; 0] | 0.042 | 0 | 1 |
| Rastrigin-30D | Jeu / GA fixe | -0.004 | [-0.009; 0.002] | 0.638 | 1 | 1 |
| Rastrigin-30D | Jeu / roulette | -0.004 | [-0.008; 0.002] | 0.664 | 1 | 1 |
| Rastrigin-30D | Jeu / meilleur opérateur statique | 0.004 | [0.001; 0.009] | 0.261 | 1 | 1 |
| Rastrigin-30D | Réplicateur / Regret Matching | 0.006 | [-0; 0.01] | 0.342 | 1 | 1 |
| Rosenbrock-10D | Jeu / GA fixe | -0.251 | [-0.576; -0.076] | 0.668 | 1 | 1 |
| Rosenbrock-10D | Jeu / roulette | -0.203 | [-0.475; 0.069] | 0.572 | 1 | 1 |
| Rosenbrock-10D | Jeu / meilleur opérateur statique | 0.42 | [-0.081; 0.597] | 0.343 | 1 | 1 |
| Rosenbrock-10D | Réplicateur / Regret Matching | 0.325 | [-0.027; 0.629] | 0.458 | 1 | 1 |
| Rosenbrock-30D | Jeu / GA fixe | -0.128 | [-0.587; 0.79] | 0.576 | 1 | 1 |
| Rosenbrock-30D | Jeu / roulette | -0.088 | [-0.501; 0.046] | 0.618 | 1 | 1 |
| Rosenbrock-30D | Jeu / meilleur opérateur statique | 0.278 | [-0.212; 0.406] | 0.377 | 1 | 1 |
| Rosenbrock-30D | Réplicateur / Regret Matching | 0.279 | [-0.087; 0.775] | 0.348 | 1 | 1 |
| st70 | Jeu / GA fixe | 12.5 | [-13.5; 28.5] | 0.442 | 1 | 1 |
| st70 | Jeu / roulette | 20.5 | [-5; 53] | 0.364 | 1 | 1 |
| st70 | Jeu / meilleur opérateur statique | 12 | [-26.5; 54.763] | 0.421 | 1 | 1 |
| st70 | Réplicateur / Regret Matching | 33.5 | [9; 53.5] | 0.339 | 1 | 1 |
| TSP-20 | Jeu / GA fixe | 0 | [0; 0] | 0.583 | 1 | 1 |
| TSP-20 | Jeu / roulette | -0 | [-0; 0] | 0.683 | 1 | 1 |
| TSP-20 | Jeu / meilleur opérateur statique | 0 | [-0; 0] | 0.68 | 0.3319 | 1 |
| TSP-20 | Réplicateur / Regret Matching | 0 | [0; 0] | 0.57 | 1 | 1 |
| TSP-50 | Jeu / GA fixe | -7.6 | [-27.473; 6.467] | 0.602 | 1 | 1 |
| TSP-50 | Jeu / roulette | 1.057 | [-25.096; 14.249] | 0.477 | 1 | 1 |
| TSP-50 | Jeu / meilleur opérateur statique | -24.361 | [-54.077; -5.735] | 0.684 | 1 | 1 |
| TSP-50 | Réplicateur / Regret Matching | -2.331 | [-21.019; 32.177] | 0.484 | 1 | 1 |
<!-- AUTO_TESTS_END -->

### Vue agrégée sur les 12 instances

Le rang moyen classe les neuf méthodes d'après leur médiane par instance
(rang 1 = meilleure). Les nombres de victoires, égalités et défaites comptent
les comparaisons appariées à chaque instance contre les huit autres méthodes.

<!-- AUTO_AGGREGATE_START -->
| Budget | Méthode | Victoires | Égalités | Défaites | Rang moyen (9 méthodes) |
| --- | --- | --- | --- | --- | --- |
| 2 400 | Regret Matching | 70 | 0 | 26 | 3.17 |
| 2 400 | Opérateur statique k=1 | 65 | 0 | 31 | 3.58 |
| 2 400 | Réplicateur | 55 | 1 | 40 | 4.38 |
| 2 400 | Roulette | 54 | 0 | 42 | 4.5 |
| 2 400 | GA fixe | 51 | 1 | 44 | 4.71 |
| 2 400 | Opérateur statique k=2 | 44 | 0 | 52 | 5.33 |
| 2 400 | Opérateur statique k=3 | 37 | 0 | 59 | 5.92 |
| 2 400 | Opérateur statique k=4 | 34 | 0 | 62 | 6.17 |
| 2 400 | Opérateur statique k=0 | 21 | 0 | 75 | 7.25 |
| Supérieur mis à l'échelle | Regret Matching | 75 | 8 | 13 | 2.25 |
| Supérieur mis à l'échelle | Roulette | 58 | 8 | 30 | 4.04 |
| Supérieur mis à l'échelle | Opérateur statique k=1 | 53 | 8 | 35 | 4.08 |
| Supérieur mis à l'échelle | Réplicateur | 52 | 9 | 35 | 4.12 |
| Supérieur mis à l'échelle | GA fixe | 42 | 8 | 46 | 5 |
| Supérieur mis à l'échelle | Opérateur statique k=3 | 39 | 8 | 49 | 5.62 |
| Supérieur mis à l'échelle | Opérateur statique k=0 | 36 | 8 | 52 | 5.88 |
| Supérieur mis à l'échelle | Opérateur statique k=2 | 23 | 9 | 64 | 6.92 |
| Supérieur mis à l'échelle | Opérateur statique k=4 | 17 | 8 | 71 | 7.08 |
<!-- AUTO_AGGREGATE_END -->

### E.5 Sensibilité et équilibre

La sensibilité fait varier les paramètres autour de leur valeur gelée; la
meilleure cellule observée n'est pas réutilisée comme réglage nominal. Les
fréquences $x_t$ sont comparées aux équilibres $x^*$, et leur distance est
tracée sur une instance continue et un TSP.

<!-- AUTO_SENSITIVITY_START -->
| Instance | Paramètre | Valeur | Runs | Médiane du meilleur résultat | Succès |
| --- | --- | --- | --- | --- | --- |
| Rastrigin-10D | K | 2 | 30 | 3.973 | 30/30 |
| Rastrigin-10D | K | 5 | 30 | 2.342 | 30/30 |
| Rastrigin-10D | eta | 0.35 | 30 | 2.038 | 30/30 |
| Rastrigin-10D | eta | 10 | 30 | 1.971 | 30/30 |
| Rastrigin-10D | eta | 2 | 30 | 2.021 | 30/30 |
| Rastrigin-10D | eta | 5 | 30 | 2.342 | 30/30 |
| Rastrigin-10D | mu | 0.05 | 30 | 3.036 | 30/30 |
| Rastrigin-10D | mu | 0.1 | 30 | 2.178 | 30/30 |
| Rastrigin-10D | mu | 0.2 | 30 | 2.342 | 30/30 |
| Rastrigin-10D | population | 10 | 30 | 2.342 | 30/30 |
| Rastrigin-10D | population | 20 | 30 | 2.731 | 30/30 |
| Rastrigin-10D | population | 30 | 30 | 4.202 | 30/30 |
| Rastrigin-10D | population | 60 | 30 | 5.575 | 30/30 |
| Rastrigin-10D | rho | 0 | 30 | 2.209 | 30/30 |
| Rastrigin-10D | rho | 0.25 | 30 | 2.342 | 30/30 |
| Rastrigin-10D | rho | 0.5 | 30 | 1.386 | 30/30 |
| Rastrigin-10D | update_every | 10 | 30 | 2.342 | 30/30 |
| Rastrigin-10D | update_every | 5 | 30 | 1.239 | 30/30 |
| TSP-20 | K | 2 | 30 | 435.153 | 8/30 |
| TSP-20 | K | 5 | 30 | 450.775 | 6/30 |
| TSP-20 | eta | 0.35 | 30 | 450.775 | 6/30 |
| TSP-20 | eta | 10 | 30 | 463.14 | 5/30 |
| TSP-20 | eta | 2 | 30 | 431.605 | 13/30 |
| TSP-20 | eta | 5 | 30 | 445.175 | 10/30 |
| TSP-20 | mu | 0.05 | 30 | 458.322 | 7/30 |
| TSP-20 | mu | 0.1 | 30 | 450.775 | 6/30 |
| TSP-20 | mu | 0.2 | 30 | 450.949 | 8/30 |
| TSP-20 | population | 10 | 30 | 450.775 | 6/30 |
| TSP-20 | population | 20 | 30 | 439.653 | 11/30 |
| TSP-20 | population | 30 | 30 | 464.77 | 7/30 |
| TSP-20 | population | 60 | 30 | 506.364 | 0/30 |
| TSP-20 | rho | 0 | 30 | 439.418 | 11/30 |
| TSP-20 | rho | 0.25 | 30 | 453.537 | 6/30 |
| TSP-20 | rho | 0.5 | 30 | 450.775 | 6/30 |
| TSP-20 | update_every | 10 | 30 | 441.022 | 11/30 |
| TSP-20 | update_every | 5 | 30 | 450.775 | 6/30 |
<!-- AUTO_SENSITIVITY_END -->

La figure 8 trace la médiane du meilleur résultat selon les paramètres $K$,
$\eta$, $\mu$, la population, $\rho$ et l'intervalle de mise à jour. Les deux
instances ayant des échelles de valeurs différentes, les variations sont
surtout lisibles dans le tableau.

![Analyse de sensibilité sur Rastrigin-10D et TSP-20](../results/sensitivity.png)

*Figure 8. Médiane du meilleur résultat selon les paramètres testés sur Rastrigin-10D et TSP-20.*

### Analyse de sensibilité par Friedman

Les niveaux de chaque facteur sont comparés par blocs de graines avec le test
de Friedman. Les valeurs p sont corrigées par Holm sur l'ensemble des facteurs
et instances affichés. Les facteurs à moins de trois niveaux communs ne sont
pas testés par Friedman.

<!-- AUTO_FRIEDMAN_START -->
| Instance | Facteur | Niveaux testés | Blocs de graines | Statistique Friedman | p ajustée Holm | Significatif |
| --- | --- | --- | --- | --- | --- | --- |
| Rastrigin-10D | Taux d'apprentissage | 0.35;2.0;5.0;10.0 | 30 | 11.04 | 0.0691 | Non |
| Rastrigin-10D | Congestion | 0.0;0.25;0.5 | 30 | 6.467 | 0.1577 | Non |
| Rastrigin-10D | Plancher de probabilité | 0.05;0.1;0.2 | 30 | 1.267 | 1 | Non |
| Rastrigin-10D | Population | 10;20;30;60 | 30 | 20.2 | 0.0011 | Oui |
| TSP-20 | Taux d'apprentissage | 0.35;2.0;5.0;10.0 | 30 | 10.04 | 0.0911 | Non |
| TSP-20 | Congestion | 0.0;0.25;0.5 | 30 | 3.267 | 0.5858 | Non |
| TSP-20 | Plancher de probabilité | 0.05;0.1;0.2 | 30 | 0.267 | 1 | Non |
| TSP-20 | Population | 10;20;30;60 | 30 | 22.4 | 0.0004 | Oui |
<!-- AUTO_FRIEDMAN_END -->

### Population de 10 individus

Cette campagne complémentaire reprend quatre cas représentatifs et compare
les mêmes quatre politiques avec un budget de 2 400 évaluations. Les moyennes
ci-dessous sont descriptives; les comparaisons appariées et leurs valeurs p
corrigées sont disponibles dans `results/population10_statistical_tests.csv`.

<!-- AUTO_POPULATION10_START -->
| Instance | GA fixe | Roulette | Réplicateur | Regret Matching | p Holm (réplicateur / RM) |
| --- | --- | --- | --- | --- | --- |
| Rastrigin-10D | 1.419 | 2.236 | 2.577 | 2.151 | 1 |
| Rosenbrock-10D | 6.357 | 6.252 | 8.195 | 6.425 | 1 |
| TSP-20 | 451.379 | 456.857 | 446.807 | 446.258 | 1 |
| Berlin52 | 13149 | 13021.633 | 13235.6 | 12822.333 | 1 |

Une comparaison reste significative après Holm : Rastrigin-10D, game_vs_fixed (p ajustée 0.01333).
<!-- AUTO_POPULATION10_END -->

La campagne produit des courbes de convergence avec moyenne et écart-type,
ainsi que médiane et IQR. Elle enregistre également les proportions
d'opérateurs et la distance à l'équilibre. Les figures 9 et 10 comparent les
fréquences observées à l'équilibre calculé; les figures 11 et 12 tracent la
distance à cet équilibre au cours du run.

![Fréquences et équilibre sur Rastrigin-10D](../results/equilibrium_rastrigin10.png)

*Figure 9. Fréquences $x_t$ et équilibre $x^*$ sur Rastrigin-10D.*

![Fréquences et équilibre sur TSP-20](../results/equilibrium_tsp20.png)

*Figure 10. Fréquences $x_t$ et équilibre $x^*$ sur TSP-20.*

![Distance à l’équilibre sur Rastrigin-10D](../results/equilibrium_distance_rastrigin10.png)

*Figure 11. Distance entre $x_t$ et $x^*$ sur Rastrigin-10D.*

![Distance à l’équilibre sur TSP-20](../results/equilibrium_distance_tsp20.png)

*Figure 12. Distance entre $x_t$ et $x^*$ sur TSP-20.*

### E.6 Attribution du crédit

Les trois crédits sont comparés séparément sous le même budget. Le mode
`pre_mutation` utilise davantage d'évaluations intermédiaires par enfant, qui
sont toutes comptées.

<!-- AUTO_CREDIT_ABLATION_START -->
| Méthode | Comparaison de crédit | Instances | Médiane des différences | Borne basse typique IC 95 % | Borne haute typique IC 95 % |
| --- | --- | --- | --- | --- | --- |
| game | parent1 − best_parent | 12/12 | -0.851 | -7.507 | 5.218 |
| game | pre_mutation − best_parent | 12/12 | 71.394 | 44.149 | 89.078 |
| roulette | parent1 − best_parent | 12/12 | 0.112 | -13.261 | 24.607 |
| roulette | pre_mutation − best_parent | 12/12 | 57.473 | 36.428 | 89.904 |
<!-- AUTO_CREDIT_ABLATION_END -->

## F. Analyse et discussion

<!-- AUTO_DISCUSSION_START -->
Au 2 400 évaluations, les différences médianes appariées jeu − GA fixe favorisent le jeu sur 8/12 instances, sont nulles sur 0 et le défavorisent sur 4. Après correction de Holm, aucune comparaison n'est significative.

Au 2 400 évaluations, les différences médianes appariées jeu − roulette favorisent le jeu sur 6/12 instances, sont nulles sur 0 et le défavorisent sur 6. Après correction de Holm, aucune comparaison n'est significative.

Au 2 400 évaluations, les différences médianes appariées jeu − meilleur opérateur statique choisi sur validation favorisent le jeu sur 4/12 instances, sont nulles sur 0 et le défavorisent sur 8. Après correction de Holm, 2 comparaisons sont significatives: Ackley-10D (désavantage du jeu, p ajustée = 0.000317, A12 = 0.160); Rastrigin-10D (avantage du jeu, p ajustée = 0.00286, A12 = 0.861).

Au budget supérieur mis à l'échelle, les différences médianes appariées jeu − GA fixe favorisent le jeu sur 6/12 instances, sont nulles sur 1 et le défavorisent sur 5. Après correction de Holm, aucune comparaison n'est significative.

Au budget supérieur mis à l'échelle, les différences médianes appariées jeu − roulette favorisent le jeu sur 6/12 instances, sont nulles sur 0 et le défavorisent sur 6. Après correction de Holm, aucune comparaison n'est significative.

Au budget supérieur mis à l'échelle, les différences médianes appariées jeu − meilleur opérateur statique choisi sur validation favorisent le jeu sur 3/12 instances, sont nulles sur 1 et le défavorisent sur 8. Après correction de Holm, 2 comparaisons sont significatives: Ackley-10D (désavantage du jeu, p ajustée = 3.13e-07, A12 = 0.009); Rastrigin-10D (désavantage du jeu, p ajustée = 6.18e-07, A12 = 0.038).

Le temps moyen des runs du jeu représente 1.43 fois celui du GA fixe à 2 400 évaluations et 1.34 fois au budget supérieur. Les tableaux donnent les médianes et IQR à côté des moyennes et écarts-types.

La campagne plus longue utilise un budget proportionnel à la dimension (24 000 évaluations pour 10 dimensions ou 20 villes, puis mise à l'échelle linéaire). Les succès TSP sont mesurés par rapport à l'optimum TSPLIB, ou à la meilleure tournée d'une référence indépendante pour les TSP synthétiques. Les tests portent sur les graines de test et ne servent pas à retuner les paramètres.

Réponse à la question : le jeu n'apporte pas de gain général robuste. À 2 400 évaluations, il fait mieux que l'opérateur statique choisi sur Rastrigin-10D, mais moins bien sur Ackley-10D; il est aussi significativement moins bon que le GA fixe sur Rastrigin-10D. Au budget supérieur, aucune comparaison contre le GA fixe ou la roulette ne reste significative, et le jeu est significativement moins bon que l'opérateur statique choisi sur Ackley-10D et Rastrigin-10D. Il coûte davantage en temps. Les résultats suggèrent que la qualité du pool d'opérateurs et la taille de population pèsent au moins autant que la règle du jeu; cette observation reste limitée aux instances et budgets étudiés. Les optima de référence des TSP synthétiques sont des seuils issus de runs longs, pas des optima prouvés.

Regret Matching n'est pas meilleur dans toutes les situations : 8 des 72 comparaisons appariées contre le GA fixe, la roulette et le meilleur opérateur statique restent significatives après Holm. Le sens de l'effet dépend du budget et de la référence (tableaux ci-dessus).

À population 10, une comparaison sur 20 reste significative après Holm; la campagne ne conclut donc pas à un avantage général de l'une des méthodes.
<!-- AUTO_DISCUSSION_END -->

Le modèle ne représente pas une interaction stratégique mesurée entre
opérateurs; il applique une pénalité de congestion supposée à des récompenses
empiriques. Les conclusions ne valent que pour les instances, les opérateurs,
les budgets et les paramètres annoncés. Les références heuristiques des TSP
synthétiques sont des seuils de comparaison issus de runs longs, pas des
optima prouvés.

## Contenu livré et reproduction

- `src/` : noyau GA, sélecteurs, fonctions continues et TSP.
- `src/problems/data/` : quatre fichiers TSPLIB95 et leur provenance.
- `experiments/` : campagnes, statistiques, figures et génération des
  tableaux du rapport.
- `results_v1/` : résultats v1 archivés tels quels.
- `results/` : CSV des nouvelles campagnes, paramètres gelés, historiques
  compressés `.csv.gz`, statistiques et figures générées.
- `tests/` : tests unitaires et garde exacte de régression v1.

Les commandes de reproduction complètes sont dans le README. Les CSV sont la
source des tableaux; les valeurs du rapport ne sont pas ressaisies à la main.

## Références bibliographiques

1. Consoli, P. A., Mei, Y., Minku, L. L. et Yao, X. (2016). « Dynamic
   selection of evolutionary operators based on online learning and fitness
   landscape analysis ». *Soft Computing*, 20, 3889–3914.
   https://doi.org/10.1007/s00500-016-2126-x
2. Hart, S. et Mas-Colell, A. (2000). « A Simple Adaptive Procedure Leading
   to Correlated Equilibrium ». *Econometrica*, 68(5), 1127–1150.
   https://doi.org/10.1111/1468-0262.00153
3. Yang, G. (2017). « Game Theory-Inspired Evolutionary Algorithm for Global
   Optimization ». *Algorithms*, 10(4), article 111.
   https://doi.org/10.3390/a10040111
4. Leboucher, C., Shin, H.-S., Chelouah, R., Le Ménec, S., Siarry, P.,
   Formoso, M., Tsourdos, A. et Kotenkoff, A. (2018). « An Enhanced Particle
   Swarm Optimisation Method Integrated With Evolutionary Game Theory ».
   *IEEE Transactions on Games*, 10(2), 221–230.
   https://doi.org/10.1109/TG.2017.2787343
5. Liu, H. et Nishi, T. (2022). « Strategy dynamics particle swarm
   optimizer ». *Information Sciences*, 582, 665–703.
   https://doi.org/10.1016/j.ins.2021.10.028
6. Cuevas, E., Luque, A., Aguirre, N., Navarro, M. A. et Rodríguez, A.
   (2024). « Metaheuristic optimization with dynamic strategy adaptation: An
   evolutionary game theory approach ». *Physica A: Statistical Mechanics and
   its Applications*, 645, article 129831.
   https://doi.org/10.1016/j.physa.2024.129831
7. Reinelt, G. (1991). « TSPLIB—A Traveling Salesman Problem Library ».
   *ORSA Journal on Computing*, 3(4), 376–384.
https://doi.org/10.1287/ijoc.3.4.376

