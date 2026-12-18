# Dog-Sync — Dossier d'architecture

*Autrice : Corinne Bergès · décembre 2026 · English version: [ARCHITECTURE.md](ARCHITECTURE.md)*

## 1. Objectif et contraintes

**But.** Réanalyser des données GPS publiées sur la synchronisation locomotrice chien–humain (Lamontagne et al., 120 chiens) avec des méthodes de séries temporelles et de ML, et en tirer un outil pour les propriétaires, sans capteur.

**Deux objectifs, un seul pipeline.**
1. Apprendre : corrélation croisée, modèles de Markov cachés, clustering, validation par chien, explicabilité.
2. Avoir un vrai projet, honnêtement *déployé sur Google Cloud*.

**Les contraintes qui ont guidé chaque décision.**

| Contrainte | Conséquence |
|---|---|
| Budget zéro, pas de carte bancaire | **Bac à sable** BigQuery ; **Firebase Hosting** (plan Spark) au lieu de Cloud Run |
| PC Windows, 8 Go de RAM, CPU seul | Petits volumes, exécutions de quelques secondes ; HMM et SHAP codés en NumPy, sans dépendance lourde |
| Données de recherche sans licence explicite (projets OSF privés) | Données brutes jamais publiées ; données synthétiques jumelles pour le dépôt public ; les apps ne lisent que des statistiques agrégées |
| Résultats fiables sur 120 chiens | Chaque méthode validée sur des données synthétiques dont on connaît la vérité ; validation par chien ; tailles d'effet et limites affichées |

## 2. Les données

| Étude | Chiens | Plan d'expérience | Séries | En plus |
|---|---|---|---|---|
| 2023 (*Animal Cognition*) | 60 (30 bergers, 30 molossoïdes) | propriétaire seul **ou** + 2 personnes (chiens différents) | 3 × 15 s (arrêt / lente / rapide) | regards, temps à < 1 m, latences |
| 2024 (*Animal Behaviour*) | 40 | propriétaire seul **ou** + 4 personnes | 3 × 15 s | surface du groupe, séparation du groupe, 2e observateur |
| 2025 (*Animals*) | 20 | chien familier **et** humain familier (même chien) | ~5 min de marche libre chacun | regard du partenaire, alignement du corps, 2e observateur |

GPS à 4 Hz : vitesse du partenaire, vitesse du chien, distance. Pas de coordonnées x/y : on ne peut pas savoir si le chien est devant ou derrière.

## 3. Le pipeline

![Pipeline](pipeline.svg)

### 3.1 Harmonisation et qualité (`src/harmonize.py`)
- Trois formats (CSV avec point-virgule et virgule décimale ; Excel avec heure GPS `hhmmss.ss`) → **6 tables au même schéma** : `dogs`, `gps_timeseries`, `behaviour`, `latency`, `group_surface_2024`, `group_separation_2024`.
- Clé unique `dog_uid = <étude>_<id>` (sinon « Dog1 » existe dans deux études).
- Ordre des conditions retrouvé à partir du temps GPS ; contrôle : les 120 transitions du fichier latences 2023 correspondent exactement à cet ordre.
- Latences manquantes **gardées comme information** (« pas de réaction détectable »), jamais imputées.
- Rapport qualité automatique : durée des segments, pas de temps (100 % à 0,25 s), vitesses > 10 m/s, segments inhabituels (ex. un chien avec 27 s d'arrêt et 2 s de marche rapide), signalés mais pas supprimés.

### 3.2 Données synthétiques jumelles (`src/make_synthetic.py`)
- 120 chiens simulés, **mêmes tables et mêmes colonnes** que les vraies (vérifié automatiquement).
- Vérité cachée : 3 profils (proche et synchrone / distant et synchrone / explorateur) avec un retard connu, et une chaîne de Markov à 2 états (suivi / exploration) à chaque instant.
- Paramètres fixés à la main, ajustés seulement sur des ordres de grandeur globaux (distances médianes), jamais sur des valeurs individuelles.
- Deux usages : un dépôt public qui tourne de bout en bout, et la **validation de chaque méthode contre une vérité connue**.

### 3.3 Entrepôt et indicateurs SQL (`src/bq_pipeline.py`, `sql/01–03`)
- Chargement par `load_table_from_dataframe` (`WRITE_TRUNCATE`), région EU ; deux datasets : `dog_sync` (réel, privé) et `dog_sync_synth`.
- Limites du bac à sable respectées : pas de requêtes de modification (DML), seulement des chargements et des `CREATE OR REPLACE TABLE … AS SELECT`.
- **Corrélation croisée en SQL** : index de temps entier, auto-jointure sur `i + k` pour k = 0…16 (0 à 4 s), `CORR()` par chien et par décalage, `ROW_NUMBER()` pour garder le meilleur.
- `dog_features` : une ligne par chien (distance en marche et à l'arrêt, part du temps à < 1 m, rapport de vitesses, retard, corrélation, part de regard, part de latences observées).
- Coût : ~8 Mo traités par exécution.

### 3.4 ML dans l'entrepôt (`sql/04–07`)
- **k-means** pour k = 2…5, avec `TRANSFORM` (log des distances enregistré dans le modèle) et standardisation ; k choisi par l'**indice de Davies-Bouldin**.
- **Régression logistique** « la réaction du chien est-elle détectable ? », avec une **séparation apprentissage/test par chien** (`MOD(ABS(FARM_FINGERPRINT(dog_uid)), 5) = 0` → ~20 % des chiens en test), `auto_class_weights`, et `ML.GLOBAL_EXPLAIN`.
- Pourquoi dans BigQuery ML : pas de déplacement des données, tout en SQL, reproductible ; le même schéma passerait à des millions de lignes.

### 3.5 Analyses avancées en Python (`src/analysis.py`, ~20 s sur CPU)
- **Détection automatique des latences** : niveaux de vitesse avant/après chaque changement imposé, instant où l'humain puis le chien franchissent le niveau moyen ; comparée aux deux observateurs humains (accord, κ de Cohen, biais, Spearman).
- **HMM gaussien** (covariances diagonales, forward–backward normalisé, Baum–Welch, Viterbi) codé en NumPy ; variables : vitesse du chien, log de la distance, écart de vitesse ; k choisi par BIC et plafonné à 3 pour rester interprétable ; états **nommés d'après leurs propres médianes** (pas d'étiquette fixée d'avance).
- **Comparaisons au sein d'un même chien** (2025) : tests de Wilcoxon appariés, chien familier contre humain familier.
- **Modèle de détectabilité** : gradient boosting avec **GroupKFold par chien** (10 plis), comparé à une référence « type de transition seul » ; **valeurs de Shapley exactes** par groupes de variables (les 2⁹ coalitions, version interventionnelle, additivité vérifiée à 1e-15).

### 3.6 Questionnaire propriétaire (`src/questionnaire.py`)
- `reference.json` (6 Ko) : grilles de percentiles, parts de réponses, centres des tendances, **aucune ligne par chien**.
- Chaque réponse est placée sur la distribution des chiens étudiés (ex æquo traités au milieu du bloc, même règle en Python et en JavaScript).
- La tendance la plus proche n'utilise que ce qu'un propriétaire peut estimer (distance en marche, distance à l'arrêt, temps de réaction), dans l'espace standardisé ; les groupes de moins de 3 chiens sont écartés ; les écarts nets sont affichés.

### 3.7 Mise à disposition
- **App statique sur Firebase Hosting (déployée)** : `web/index.html` + `web/app.js` + `web/data.json` (7 Ko). Pas de serveur, pas de cookie, aucune donnée collectée. https://dog-sync-518117.web.app/
- **App dynamique (prête pour Cloud Run)** : `app/engine.py` (Python pur, testé contre la sortie JavaScript) + `app/streamlit_app.py` ; `Dockerfile` ; `.gcloudignore` et `.dockerignore` excluent `data/` et `results/` de toute construction dans le cloud.

## 4. Décisions clés et alternatives

| Décision | Alternative étudiée | Pourquoi |
|---|---|---|
| Firebase Hosting (statique) | Cloud Run (Streamlit) | Cloud Run exige un compte de facturation ; la logique du questionnaire est assez légère pour tourner dans le navigateur. Streamlit + Docker conservés, prêts à déployer. |
| HMM et SHAP en NumPy | `hmmlearn`, `shap` | Pas de dépendance en plus, maths transparentes, rapide sur ces volumes ; SHAP exact plutôt qu'approché. |
| Données synthétiques jumelles | Publier les données brutes | Pas de licence sur les projets sources ; les synthétiques rendent le dépôt exécutable et valident les méthodes. |
| Séparation par chien partout | Séparation aléatoire des lignes | Deux transitions d'un même chien en apprentissage et en test = fuite d'information. |
| États et tendances nommés d'après les données | Étiquettes fixes | Une étiquette fixe (« arrêté, proche ») était fausse sur les vraies données (état à 8 m) : les noms sont maintenant déduits des médianes. |
| k plafonné à 3 (HMM) et groupes atypiques écartés | Optimum BIC / Davies-Bouldin | Interprétabilité avec 20 et 100 chiens ; un groupe d'un seul chien est un cas atypique, pas un profil. |

## 5. Stratégie de validation

| Méthode | Contrôle sur synthétiques (vérité connue) | Contrôle sur vraies données |
|---|---|---|
| Corrélation croisée (SQL) | retard exact pour 74 % des chiens ; médiane exacte par profil | résultats identiques en SQL et en Python |
| k-means (BQML) | k = 3 retrouvé ; ARI = 0,51 (explorateurs retrouvés, proches/distants mélangés) | séparation faible → présentées comme tendances, pas comme types |
| Régression logistique (BQML) | 1re variable = type de transition (la règle simulée) ; importance parasite de « étude » révélée | AUC 0,68 sur 17 chiens jamais vus |
| Détection des latences | erreur moyenne 0,5 s par rapport au vrai retard | κ 0,24–0,60 contre les observateurs (κ = 1,0 entre observateurs) |
| HMM | 85 % des instants dans le bon état caché | états interprétables ; différences testées au sein d'un même chien |
| SHAP | additivité exacte | lu comme des pistes (AUC ≈ 0,6) |

## 6. Sécurité, confidentialité, coût

- Les données brutes restent sur le PC et dans le dataset BigQuery privé ; `.gitignore`, `.gcloudignore` et `.dockerignore` excluent `data/` et `results/`.
- Ce qui est publié : le code, le générateur de synthétiques, des statistiques agrégées avec citation complète des articles sources.
- Coût : **0 €** (bac à sable BigQuery : 10 Go de stockage, 1 To de requêtes par mois ; Firebase Spark). Les tables du bac à sable expirent au bout de 60 jours : relancer `bq_pipeline.py` pour les recréer.

## 7. Limites

- 120 chiens ; marches de 15 s en 2023/2024 ; une seule étude par plan d'expérience.
- Seul / en groupe = comparaison entre chiens différents : pas d'effet du groupe au sein d'un même chien.
- Pas de coordonnées x/y : impossible de mesurer si le chien marche devant ou derrière.
- Le questionnaire situe une impression de mémoire, pas une mesure ; il ne mesure pas l'attachement.

## 8. Suites possibles

- Mesurer un chien (Tobie) avec deux récepteurs GNSS RTK bas coût (réseau Centipede) et un accéléromètre au collier : comparer les réponses du propriétaire aux mesures ; ajouter x/y et allures.
- Déployer la version Streamlit sur Cloud Run quand un compte de facturation sera disponible.
- Ajouter au questionnaire les données 2024 de séparation du groupe (qui le chien suit).

## 9. Mode d'emploi

```bash
python src/harmonize.py                                   # data/raw → data/clean (+ rapport qualité)
python src/make_synthetic.py                              # data/synthetic
python src/bq_pipeline.py --source clean --step all       # BigQuery + BigQuery ML (2–4 min)
python src/analysis.py --source clean                     # HMM, latences, SHAP (~20 s)
python src/questionnaire.py --source clean --build --tobie
python src/build_web.py --source clean                    # web/data.json (agrégats)
firebase deploy --only hosting                            # https://dog-sync-518117.web.app/
```
