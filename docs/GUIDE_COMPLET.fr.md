# Dog-Sync — Le guide complet, pour tout comprendre et tout expliquer

*Document personnel, en français. Il reprend le projet de bout en bout, comme si tu l'expliquais toi-même : le pourquoi de chaque choix, chaque méthode expliquée simplement, chaque chiffre, et les questions qu'on peut te poser en entretien.*

---

## 0. Le projet en 30 secondes, puis en 2 minutes

**En 30 secondes**
> J'ai repris les données GPS de trois études d'Angélique Lamontagne sur la façon dont 120 chiens ajustent leur marche à celle de leur humain. Je les ai chargées dans BigQuery, j'ai calculé les indicateurs en SQL, entraîné des modèles dans BigQuery ML, ajouté un modèle de Markov caché et de l'explicabilité en Python, puis j'ai mis en ligne sur Google Cloud un questionnaire qui permet à n'importe quel propriétaire de situer son chien parmi ceux de l'étude, sans capteur. Budget : zéro.

**En 2 minutes**
1. **Le sujet** : un chien adapte sa vitesse à son humain (il ralentit, accélère, s'arrête avec lui). C'est la *synchronisation locomotrice*. Angélique l'a mesurée au GPS, 4 fois par seconde.
2. **Ce que j'ajoute** : les études utilisaient des moyennes par chien et des modèles mixtes. J'ai exploité **le temps** (de combien de secondes le chien suit, dans quel « état » il est à chaque instant) et **l'IA** (profils, prédiction, explicabilité).
3. **Ma méthode** : chaque méthode est d'abord testée sur des **chiens simulés** dont je connais la vérité. Si elle ne retrouve pas ce que j'ai caché dedans, je ne la crois pas sur les vrais chiens.
4. **Trois résultats** : le chien suit avec ~1 s de retard ; le même chien reste 3 fois plus près d'un chien familier que d'un humain familier (1,5 m contre 4,6 m) ; il n'y a pas de « types » de chiens, plutôt des tendances.
5. **Le livrable** : une app en ligne (Firebase Hosting, Google Cloud), une version Streamlit prête pour Cloud Run, un dépôt GitHub public qui tourne sur des données synthétiques.

---

## 1. Les données : ce qu'il faut savoir par cœur

### 1.1 Les trois études

| | 2023 (*Animal Cognition*) | 2024 (*Animal Behaviour*) | 2025 (*Animals*) |
|---|---|---|---|
| Chiens | 60 (30 bergers, 30 molossoïdes) | 40 | 20 |
| Question | Le chien se synchronise-t-il autant seul avec son propriétaire qu'en groupe ? | Et avec un groupe de 5 personnes ? Que fait-il quand le groupe se sépare ? | Se synchronise-t-il mieux avec un chien familier ou un humain familier ? |
| Plan | chaque chien **soit** seul avec son propriétaire, **soit** avec 2 personnes de plus | **soit** seul, **soit** avec 4 personnes de plus | **chaque chien fait les deux** (avec un chien, puis avec un humain) |
| Marche | ligne droite, 3 conditions de 15 s : arrêt, marche lente, marche rapide, dans un ordre tiré au sort | idem | marche libre ~5 min avec chaque partenaire |

**À retenir pour ne pas te tromper en entretien**
- **2023/2024 : comparaison entre chiens différents.** On ne peut pas dire comment *un même chien* change en groupe.
- **2025 : comparaison au sein d'un même chien.** Chaque chien est comparé à lui-même : c'est plus solide statistiquement (on élimine les différences entre chiens).
- **Le GPS donne des vitesses et une distance, pas de coordonnées x/y.** Impossible de savoir si le chien est devant ou derrière (pour Tobie, qui marche devant, c'est une limite).

### 1.2 Les variables

| Variable | Sens |
|---|---|
| vitesse du partenaire, vitesse du chien | en m/s, 4 mesures par seconde |
| distance | distance chien–partenaire en mètres |
| `time1m` / temps à < 1 m | secondes passées à moins d'1 m du propriétaire (sur 15 s) |
| `time_gazing` / regard | secondes passées le nez orienté vers le propriétaire |
| alternances de regard (2023) | nombre de fois où le chien regarde l'humain puis ailleurs |
| latence | temps mis par le chien pour changer de vitesse après le changement de l'humain ; codée à la main avec le GPS **et** la vidéo (changement d'allure) |

**Latence manquante ≠ donnée perdue** : elle veut dire que le critère n'est pas rempli (pas de pente nette sur la vitesse, ou pas de changement d'allure à la vidéo). Je l'ai gardée comme information : « pas de réaction détectable ».

### 1.3 D'où viennent les données, et ce que j'ai le droit d'en faire

- Elles viennent de **projets OSF** dont le lien figure dans les articles (mention « données disponibles »). Ces projets sont **privés**, accessibles par un lien en lecture seule (créé pour les relecteurs), **sans licence**.
- Donc : je **ne redistribue pas** les fichiers. Le dépôt GitHub contient le code, un générateur de données synthétiques et des **statistiques agrégées** (percentiles, médianes), en citant toutes les sources.
- Mon choix assumé : publier ces agrégats en citant Angélique (la thèse est publique, aucun gain financier, citation complète).

---

## 2. Brique par brique

### Brique 1 — Harmonisation (`src/harmonize.py`)

**Problème** : 3 formats différents.
- 2023 : CSV avec `;` et virgule décimale.
- 2024 : Excel, avec un temps écrit comme une heure GPS : `142908.50` = 14 h 29 min 08,5 s.
- 2025 : Excel avec des onglets `read.me` qui définissent les variables.

**Ce que fait le script**
1. Lit les 3 études et produit **6 tables au même format** dans `data/clean/` : `dogs` (1 ligne par chien), `gps_timeseries` (64 970 lignes), `behaviour`, `latency`, `group_surface_2024`, `group_separation_2024`.
2. Crée un identifiant unique `2023_B1`, `2024_Dog1`, `2025_D1` (sinon « Dog1 » existerait deux fois).
3. Convertit l'heure GPS 2024 en secondes depuis le début de la marche.
4. **Retrouve l'ordre des conditions** (arrêt / lente / rapide) grâce au temps GPS, et vérifie que les 120 transitions du fichier latences 2023 tombent exactement dans cet ordre. ✔
5. Écrit un **rapport qualité** : pas de temps (100 % à 0,25 s), vitesses suspectes (> 10 m/s), segments anormaux.

**Ce que le contrôle qualité a trouvé (et que je sais expliquer)**
- Chien B2 (2023) : 27 s à l'arrêt, seulement 2 s de marche rapide (test sans doute interrompu).
- Chien D18 (2025) : 77 s au lieu de 5 min avec le chien familier.
- 3 pointes à 12–14 m/s (D19, D20) : sprint réel ou saut du GPS.
- **Je signale, je ne supprime pas** : supprimer, c'est décider à la place des chercheurs.

### Brique 2 — Données synthétiques (`src/make_synthetic.py`)

**Pourquoi** : 1) pouvoir publier un dépôt qui tourne sans les vraies données ; 2) **valider les méthodes** sur des chiens dont je connais la vérité.

**Comment on simule un chien**
- On lui tire un des **3 profils cachés** :

| Profil | Distance habituelle | Retard | Exploration |
|---|---|---|---|
| proche et synchrone | ~1,2 m | 0,75 s | rare |
| distant mais synchrone | ~3,5 m | 1,25 s | occasionnelle |
| explorateur | ~6 m | 2,5 s | fréquente |

- À chaque instant (0,25 s), le chien est dans un **état caché** : « suivi » (il copie la vitesse de l'humain avec son retard) ou « exploration » (il fait sa vie et s'éloigne). Il passe de l'un à l'autre au hasard : c'est une **chaîne de Markov**.
- Il se rapproche quand l'humain s'arrête (comme les vrais chiens).
- Le temps à < 1 m est **calculé** à partir de la distance simulée : les tables restent cohérentes.
- La **vérité** est gardée à part (`truth_dogs.csv`, `truth_states.csv`).
- Graine fixe (`SEED = 2026`) : tout le monde obtient exactement les mêmes chiens.

**Règle d'honnêteté** : aucune valeur individuelle copiée des vraies données ; seuls des ordres de grandeur globaux (médianes) ont servi à régler les paramètres à la main.

### Brique 3 — BigQuery (`src/bq_pipeline.py`, `sql/01` à `03`)

**Ce que je fais dans BigQuery**
1. **Chargement** des 6 tables (`load_table_from_dataframe`, mode `WRITE_TRUNCATE` = on remplace). Deux datasets : `dog_sync` (vrai, privé) et `dog_sync_synth`.
2. `01_segment_features.sql` : pour chaque chien et chaque condition, distance médiane, part du temps à < 1 m, vitesses moyennes.
3. `02_lag_xcorr.sql` : **corrélation croisée en SQL** (voir § 3.1).
4. `03_dog_features.sql` : une ligne par chien (100 chiens 2023+2024), qui sert aux modèles.

**Le bac à sable BigQuery** : gratuit, sans carte ; 10 Go de stockage, 1 To de requêtes par mois ; **pas de DML** (pas d'INSERT/UPDATE) ; tables supprimées au bout de 60 jours. C'est pour ça que j'utilise uniquement des chargements et des `CREATE OR REPLACE TABLE … AS SELECT`.

**Authentification** : `gcloud auth application-default login` crée des identifiants locaux (ADC) que la bibliothèque Python utilise automatiquement. Pas de fichier de clé à protéger.

**Coût réel** : ~8 Mo traités par exécution complète.

### Brique 4 — BigQuery ML (`sql/04` à `07`)

**k-means**
```sql
CREATE OR REPLACE MODEL `projet.dataset.kmeans_k3`
TRANSFORM (LN(dist_walk_m + 0.1) AS log_dist_walk, ..., best_lag_s, ...)
OPTIONS (model_type = 'KMEANS', num_clusters = 3, kmeans_init_method = 'KMEANS++',
         standardize_features = TRUE) AS
SELECT ... FROM `projet.dataset.dog_features`;
```
- `TRANSFORM` : la transformation (log des distances) est **enregistrée dans le modèle** ; à la prédiction, BigQuery la réapplique toute seule.
- `standardize_features` : chaque variable est ramenée à moyenne 0 et écart-type 1, sinon les distances (en mètres) écraseraient les parts (entre 0 et 1).
- Je teste k = 2 à 5 et je garde le meilleur **Davies-Bouldin** (§ 3.3).
- Fonctions utilisées : `ML.EVALUATE` (qualité), `ML.PREDICT` (groupe de chaque chien), `ML.CENTROIDS` (centres).

**Régression logistique**
```sql
CREATE OR REPLACE MODEL `...latency_logreg`
OPTIONS (model_type = 'LOGISTIC_REG', input_label_cols = ['latency_observed'],
         data_split_method = 'CUSTOM', data_split_col = 'is_eval',
         auto_class_weights = TRUE, enable_global_explain = TRUE) AS ...
```
- La cible : « la réaction du chien est-elle détectable ? » (latence observée ou non).
- `is_eval = MOD(ABS(FARM_FINGERPRINT(dog_uid)), 5) = 0` : on hache l'identifiant du chien et on met ~20 % des **chiens entiers** en test. C'est la **validation par chien** (§ 3.5).
- `auto_class_weights` : 74 % des transitions ont une latence observée ; sans pondération, le modèle répondrait toujours « oui ».
- `ML.GLOBAL_EXPLAIN` : importance de chaque variable.

**Pourquoi BigQuery ML** : les données ne bougent pas, tout est en SQL, c'est reproductible, et le même code tiendrait sur des millions de lignes. **Et ça marche dans le bac à sable, sans carte** (je l'ai vérifié en le faisant).

### Brique 5 — Analyses Python (`src/analysis.py`, ~20 s)

**A. Détection automatique des latences**
- Pour chaque changement de vitesse imposé : niveau de vitesse de l'humain avant (−3 à −0,5 s) et après (+2 à +5 s), et instant où il franchit le milieu ; même chose pour le chien.
- Latence = instant du chien − instant de l'humain. Si le chien change de moins de 0,3 m/s, ou plus de 5 s après : « pas de réaction détectable ».
- Comparée aux deux observateurs humains (§ 3.7 pour κ).

**B. HMM** sur les marches de 5 min (2025), codé en NumPy (§ 3.2).

**C. Comparaisons au sein d'un même chien** (2025) : tests de Wilcoxon appariés (§ 3.6).

**D. Modèle « réaction détectable ? » + SHAP**
- Gradient boosting (`HistGradientBoostingClassifier`), validation **GroupKFold par chien** (10 plis : un chien n'est jamais des deux côtés).
- Comparé à une référence : régression logistique sur le seul type de transition.
- **SHAP exact** (§ 3.4).

### Brique 6 — Questionnaire (`src/questionnaire.py`)

- Construit `reference.json` (6 Ko) : **seulement des agrégats** (grilles de percentiles 0 à 100, parts de chiens par réponse, centres des tendances). C'est le seul fichier que l'app embarque.
- Pour chaque réponse : position parmi les chiens étudiés (« plus près que 71 % »), formulée toujours du côté le plus parlant.
- **Ex æquo** : quand plusieurs percentiles valent exactement la réponse (ex. 7 % des chiens à 2 regards/min), je prends le **milieu du bloc**. Même règle en Python, JavaScript et Streamlit (avant, deux versions disaient 89 % et 96 % ; maintenant toutes disent 92 %).
- **Tendance la plus proche** : distance dans l'espace standardisé, avec seulement ce qu'un propriétaire peut estimer (distance en marche, à l'arrêt, temps de réaction). Les groupes de moins de 3 chiens sont écartés (le chien atypique).
- **Ce qui diffère nettement** : écart de plus d'un écart-type au centre de la tendance.

### Brique 7 — Mise en ligne

**Pourquoi Firebase Hosting et pas Cloud Run**
- Cloud Run exige un compte de facturation, donc une carte bancaire, même pour l'essai gratuit. Refusé.
- Firebase Hosting (plan Spark) : gratuit, sans carte, fait partie de Google Cloud (rattaché au même projet `dog-sync-518117`).
- Contrainte : pages statiques uniquement. J'ai donc **porté le calcul en JavaScript** (`web/app.js`), qui lit `data.json` (7 Ko d'agrégats).
- Adresse : https://dog-sync-518117.web.app/

**La version dynamique existe quand même**
- `app/engine.py` : le calcul en Python pur, **testé pour donner exactement le même texte que la page web**.
- `app/streamlit_app.py` : interface (curseurs à double poignée pour les plages, graphiques Altair).
- `Dockerfile` + `.gcloudignore` / `.dockerignore` (excluent `data/` et `results/` de tout envoi vers le cloud).
- Déploiement prévu : `gcloud run deploy dog-sync --source . --region europe-west1`. **Pas déployée** (facturation). Sur le CV : « ready for Cloud Run », jamais « deployed on Cloud Run ».

**Traduction en anglais** : `build_web.py` traduit au moment de préparer `data.json` tous les textes produits par Python (états du HMM, tendances, réponses).

---

## 3. Les méthodes, expliquées simplement

### 3.1 Corrélation croisée (le retard du chien)
- **Idée** : je décale la courbe de vitesse du chien de 0 ; 0,25 ; 0,5 … 4 s, et je calcule à chaque fois la corrélation avec la courbe de l'humain. Le décalage qui donne la meilleure corrélation = **le retard du chien**.
- **En SQL** : j'indexe le temps en entiers (`i = t × 4`), je fais une auto-jointure « vitesse humain à l'instant i » × « vitesse chien à l'instant i + k », puis `CORR()` par chien et par k, et `ROW_NUMBER()` pour garder le meilleur k.
- **Limite** : séries de 45 s en 2023/2024 (60 points par condition) ; la résolution est de 0,25 s.

### 3.2 HMM (modèle de Markov caché)
- **Idée** : le chien est à chaque instant dans un **état** qu'on ne voit pas (ex. « marche près », « arrêté loin »). On voit seulement les **observations** (vitesse, distance, écart de vitesse). Chaque état produit des observations typiques (une loi normale par variable), et on passe d'un état à l'autre avec des **probabilités de transition**.
- **Trois algorithmes**, tous codés à la main :
  - **forward–backward** : probabilité d'être dans chaque état à chaque instant (normalisé pour éviter les nombres trop petits) ;
  - **Baum–Welch** (EM) : réestime les moyennes, variances et transitions jusqu'à convergence ;
  - **Viterbi** : la suite d'états la plus probable.
- **Combien d'états ?** Le **BIC** (vraisemblance pénalisée par le nombre de paramètres) préfère 4 états, mais avec des milliers de points il préfère presque toujours plus. Je plafonne à **3** pour rester interprétable, et je le dis.
- **Nommer les états** : d'après leurs **médianes réelles** (vitesse : arrêté / marche / court ; distance : proche / mi-distance / loin). Au début j'avais fixé les noms d'avance, et l'état appelé « arrêté, proche » était en réalité à 8 m : bug corrigé.
- **Validation** : sur les synthétiques, le HMM à 2 états retrouve le vrai état **85 % du temps**.

### 3.3 k-means, Davies-Bouldin, indice de Rand ajusté
- **k-means** : place k centres et attribue chaque chien au plus proche, puis recalcule les centres, jusqu'à stabilité. Init `KMEANS++` : centres de départ bien écartés.
- **Davies-Bouldin** : compare la dispersion dans les groupes à l'écart entre groupes. **Plus bas = groupes plus nets.** Synthétiques ≈ 1,06 (les profils existent) ; vrais chiens 1,6 à 2,1 (pas de groupes nets).
- **Indice de Rand ajusté (ARI)** : accord entre les groupes trouvés et la vérité (1 = parfait, 0 = hasard). Synthétiques : 0,51 (les explorateurs sont bien retrouvés, proches et distants se mélangent).
- **Sur les vrais chiens** : k = 4 choisi, dont un groupe d'**un seul chien** (12 m, 4 s de retard) → un cas atypique, écarté. Restent 3 tendances (27 / 24 / 48 chiens).

### 3.4 SHAP (valeurs de Shapley)
- **Idée (théorie des jeux)** : la prédiction est un « gain » partagé entre les variables. La part de chaque variable = sa contribution moyenne quand on l'ajoute à toutes les combinaisons possibles des autres.
- **Exact** : avec 9 groupes de variables, il y a 2⁹ = 512 combinaisons ; je les calcule toutes (pas d'approximation). Version « interventionnelle » : une variable absente prend les valeurs d'un échantillon de fond (20 transitions).
- **Contrôle** : base + somme des contributions = prédiction, à 10⁻¹⁵ près. ✔
- **Optimisation** : toutes les combinaisons d'une transition sont envoyées au modèle en un seul appel (de 3 min à quelques secondes).

### 3.5 Validation par chien (et pourquoi c'est important)
- Chaque chien a 2 transitions. Si l'une est en apprentissage et l'autre en test, le modèle « reconnaît » le chien : c'est une **fuite**, et le score est trop beau.
- D'où : `FARM_FINGERPRINT(dog_uid)` dans BigQuery ML, et `GroupKFold(groups=dog_uid)` en Python.

### 3.6 Test de Wilcoxon apparié
- Compare deux mesures **sur les mêmes individus** (chaque chien avec un chien, puis avec un humain), sans supposer de loi normale. Il regarde le signe et le rang des différences.
- Avec 20 chiens et 4 variables testées, un p < 0,05 isolé est une piste ; p = 0,002 (distance) est solide.

### 3.7 Kappa de Cohen, Spearman
- **κ** : accord entre deux juges sur « réaction / pas de réaction », **corrigé du hasard** (1 = parfait, 0 = hasard). Les 2 observatrices : 1,0. L'automate : 0,24 et 0,60.
- **Spearman (ρ)** : corrélation sur les rangs, pour comparer les durées de latence (observatrices : 0,93 ; automate : 0,55).

### 3.8 AUC, précision, rappel
- **AUC** : probabilité que le modèle classe une transition « détectable » au-dessus d'une « non détectable » (0,5 = hasard, 1 = parfait).
- **Précision** : parmi ce que le modèle dit « détectable », la part qui l'est vraiment. **Rappel** : parmi les vraies réactions, la part trouvée.
- Résultats réels : AUC 0,68 (BigQuery ML, 17 chiens en test), 0,60 (Python, validation croisée sur 100 chiens). **Faible** : la détectabilité se prédit mal avec ces variables.

---

## 4. Les résultats, et comment les dire honnêtement

| Résultat | Chiffres | Formulation honnête |
|---|---|---|
| Retard du chien | 1,25 s (2023), 1,38 s (2024), 0,5 s avec un chien vs 0,75 s avec un humain (2025, p = 0,38) | « environ 1 s ; peut-être plus court avec un chien, mais pas significatif sur 20 chiens » |
| Distance au partenaire, même chien | 1,5 m avec un chien familier vs 4,6 m avec un humain familier, p = 0,002 | « environ 3 fois plus près d'un chien familier » |
| États HMM | « marche, proche » 54 % (avec un chien) vs ~32 % (avec un humain) ; « arrêté, loin » 27 % vs 44 % ; épisodes « arrêté, loin » de 11 s vs 17 s | « avec un humain, le chien passe plus de temps à flairer pendant que l'humain avance » |
| Profils | Davies-Bouldin 1,6–2,1 | « pas de types de chiens, un continuum avec des tendances » |
| Latence automatique | κ 0,24–0,60 vs κ = 1,0 entre humaines | « le GPS seul ne suffit pas, il faudrait les allures (accéléromètre) » |
| Détectabilité | AUC ≈ 0,6 ; 1re variable SHAP : distance au moment du changement | « des pistes, pas des conclusions » |

**Tobie dans le questionnaire** (plage 3–10 m en marche, 1 m à l'arrêt, toujours collée à l'arrêt, réagit en < 1 s, 2 regards/min, plus loin d'un copain chien que de moi) : plus près que 71 % des chiens à l'arrêt, parmi les 17 % les plus rapides à réagir, comme seulement 10 % des chiens avec un copain chien. Tendance la plus proche : la 3 (marche à distance, devance son humain), sauf à l'arrêt où elle revient tout près.

---

## 5. Les décisions et incidents (ce qui fait une bonne histoire en entretien)

1. **Licence des données** : vérification des 3 projets OSF → privés, sans licence → pas de redistribution, synthétiques pour le dépôt public, agrégats seulement dans l'app, citation complète.
2. **Pas de carte bancaire** : Cloud Run impossible → Firebase Hosting + calcul en JavaScript ; Streamlit + Docker gardés « prêts ».
3. **Bug de nommage des états HMM** : étiquettes fixées d'avance, fausses sur les vraies données → noms déduits des médianes.
4. **Formulation trompeuse** : « garde sa distance à l'arrêt (~1 m) » → règle corrigée (« reste tout près à l'arrêt » sous 1,5 m).
5. **Ex æquo** : 3 versions donnaient 89 %, 92 % ou 96 % → même règle partout.
6. **Importances parasites** : sur les synthétiques, « étude » et « âge » ont une importance alors qu'ils n'ont aucun effet simulé → leçon : avec 200 transitions, lire les importances comme des pistes.
7. **Performance** : SHAP exact passé de 3 min à quelques secondes en regroupant les appels au modèle (contrainte : ne pas faire tourner le PC longtemps).

---

## 6. Questions d'entretien probables

**« Pourquoi BigQuery pour 65 000 lignes ? »**
> Pour apprendre l'outil sur un vrai cas, et parce que l'architecture est la bonne : indicateurs en SQL, modèles dans l'entrepôt sans déplacer les données. Le même code passerait à des millions de lignes. Coût réel : 8 Mo traités, gratuit.

**« Pourquoi coder le HMM vous-même ? »**
> Pas de dépendance supplémentaire, je comprends chaque étape, et je l'ai validé sur des données dont je connaissais la vérité (85 %). En production, j'utiliserais une bibliothèque testée comme `hmmlearn`.

**« Comment savez-vous que vos modèles ne se trompent pas ? »**
> Trois garde-fous : validation sur synthétiques à vérité connue, validation par chien (pas de fuite), et comparaison à une référence simple. Et j'affiche les limites : AUC 0,6, groupes peu nets.

**« Que feriez-vous avec plus de moyens ? »**
> Mesurer des chiens en conditions réelles avec du GNSS RTK bas coût (réseau Centipede) et un accéléromètre, pour avoir x/y et les allures ; comparer les réponses des propriétaires aux mesures ; déployer la version Streamlit sur Cloud Run.

**« Et la confidentialité ? »**
> Les données brutes ne quittent ni mon PC ni le dataset privé ; trois fichiers d'exclusion (`.gitignore`, `.gcloudignore`, `.dockerignore`) ; l'app ne lit que 7 Ko d'agrégats ; aucune donnée utilisateur collectée.

**« Quelle est la différence entre Firebase Hosting et Cloud Run ? »**
> Firebase Hosting sert des fichiers statiques depuis un CDN (le calcul se fait dans le navigateur). Cloud Run exécute un conteneur (ici Streamlit) qui calcule côté serveur et s'éteint quand personne ne l'utilise.

---

## 7. ⚠️ Avant un entretien ou une démo : recréer les tables BigQuery

- Le **bac à sable BigQuery supprime les tables 60 jours après leur création**. Premier chargement : 18 décembre 2026 → tables supprimées **vers le 16 février 2027**.
- **L'app en ligne n'est pas touchée** (elle lit `web/data.json`). Seuls les datasets BigQuery disparaissent : impossible alors de montrer les tables, les requêtes ou les modèles BigQuery ML.
- **Avant tout entretien où je veux montrer BigQuery** (2 à 4 minutes, gratuit) :

```
cd C:\dev\dog-sync
.venv\Scripts\activate
gcloud auth application-default login          (seulement si la connexion a expiré)
python src\bq_pipeline.py --source clean --step all
```

- À ouvrir ensuite dans la console : console.cloud.google.com/bigquery → projet `dog-sync-518117` → dataset `dog_sync` (tables, modèles `kmeans_k*` et `latency_logreg`).

## 8. Commandes (Windows, venv activé)

```
python src\harmonize.py
python src\make_synthetic.py
python src\bq_pipeline.py --source clean --step all
python src\analysis.py --source clean
python src\questionnaire.py --source clean --build --tobie
python src\build_web.py --source clean
python -m http.server 8000 -d web          (test local de la page)
streamlit run app\streamlit_app.py         (test local de Streamlit)
firebase deploy --only hosting             (mise en ligne)
```

## 9. Glossaire express

| Terme | En une phrase |
|---|---|
| Synchronisation locomotrice | le chien ajuste sa vitesse et sa position à celles de son partenaire |
| 4 Hz | 4 mesures par seconde (une toutes les 0,25 s) |
| Bac à sable BigQuery | BigQuery gratuit sans carte, avec des limites (pas de DML, tables de 60 jours) |
| CTAS | `CREATE TABLE … AS SELECT` : créer une table à partir d'une requête |
| ADC | identifiants Google locaux utilisés automatiquement par les bibliothèques |
| `TRANSFORM` (BQML) | prétraitement enregistré dans le modèle |
| Fuite (leakage) | information du test présente à l'apprentissage, qui gonfle le score |
| GroupKFold | validation croisée où un groupe (ici un chien) reste entier d'un côté |
| BIC | critère pour choisir un modèle : vraisemblance pénalisée par la complexité |
| Percentile | position dans une distribution (« plus loin que 64 % des chiens ») |
| Données synthétiques jumelles | fausses données au même format que les vraies, avec une vérité connue |
