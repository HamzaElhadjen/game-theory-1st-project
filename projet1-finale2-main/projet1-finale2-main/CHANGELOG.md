# Changelog v2

## Extension cohérente : Regret Matching et compléments

- Ajout de Regret Matching bandit avec estimateurs de récompense pondérés par
  l'inverse de la probabilité de sélection et le même plancher d'exploration.
- Ajout des comparaisons appariées Regret Matching / réplicateur sur le jeu de
  test v2, avec Wilcoxon, Holm, A12, intervalles bootstrap et vues agrégées.
- Ajout d'une campagne population 10 sur Rastrigin-10D, Rosenbrock-10D, TSP-20
  et Berlin52, avec GA fixe, roulette, réplicateur et Regret Matching.
- Ajout des tests de Friedman par blocs de graines pour les niveaux de facteurs
  de sensibilité et correction de Holm.
- Ajout du tableau d'écart à l'optimum et de coût temporel sur Berlin52.
- Les phases `regret` et `population10` reprennent les configurations terminées
  en comparant leurs clés de paramètres avant d'ajouter les runs manquants.

- Initialisation : copie intégrale de `projet1-finale`; ses résultats sont archivés sans modification dans `results_v1/`. Les nouveaux résultats seront écrits sous `results/`.
- Garde de régression : test exact sur 30 sorties `game` (graines 1001–1010, Rastrigin-10D, TSP-20 et Berlin52) contre `results_v1/runs.csv`; aucun écart observé avant refactor.
- Concept de solution : ajout de l'équilibre à support actif par water-filling et du cas rho=0; tests contre l'itération numérique du réplicateur.
- Sélecteurs : extraction des politiques fixe, roulette, jeu et opérateur unique derrière une interface commune; tests K=3.
- Noyau GA : remplacement des formules internes par l'interface selector, crédits `parent1`, `best_parent`, `pre_mutation`, compte exact du budget et mise à jour par nombre d'enfants; la garde v1 reproduit 30/30 `best` archivés. Tests : 25 passent.
- Opérateurs et instances : pool continu et TSP K=5, seeding plus proche voisin, chargeur TSPLIB95 générique et fichiers eil51/st70/kroA100 avec optima publiés. Tests de permutations et des quatre chargeurs passent.
- Campagnes v2 : ajout de la validation distincte, des runs de référence synthétiques, test 30 graines, multiprocessing déterministe, ablations/sensibilités et traces gzip incrémentales; vérification `--phase quick` réussie.
- Rapport et résultats finaux : 14 160 runs de validation, 60 runs de référence, 5 760 runs de test, 5 400 runs d'ablation, 2 160 runs de crédit et 1 080 runs de sensibilité terminés. Les conclusions, tableaux, statistiques Holm/A12 et figures sont générés depuis les CSV; historique de test agrégé et compressé.
- Conclusion v2 : aucun gain global robuste du jeu. Un avantage corrigé apparaît sur Rastrigin-10D contre l'opérateur statique choisi au petit budget, mais des désavantages apparaissent sur Ackley-10D et contre le GA fixe; aucun avantage corrigé contre fixe ou roulette au budget supérieur. Le surcoût moyen de temps est conservé dans le rapport.
- Vérification finale : 31 tests `unittest` passent, dont la garde v1 exacte 30/30; `--quick` a été exécuté de bout en bout. Campagnes complètes : environ 1 350 secondes de calcul mesurées, hors analyse et vérifications.
