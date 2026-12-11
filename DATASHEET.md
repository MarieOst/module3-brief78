# DATASHEET FOR DATASET — Pipeline Médical Médaillon & RAG Hybride (Brief 8)

> 📌 **Document vivant (à compléter du Jour 1 jusqu'au rendu final)**  
> Conformément aux attendus **C2 (Niveau 2)** et **C3 (Niveau 3 — niveau jury)** ainsi qu'au **Règlement Européen sur l'IA (EU AI Act)**, ce document trace l'ensemble du cycle de vie de vos données : de l'audit initial Bronze jusqu'à la couche Gold PostgreSQL + `pgvector`.

---

## 1. Identification & Contexte Métier (Jour 1 — Cadrage C1)
- **Auteur** : Marie GUICHARD
- **Date de création / Dernière mise à jour** : *10/12/2026 / 10/12/2026
- **Finalité métier** : Préparation multi-sources (3 laboratoires européens + 3 protocoles médicaux SOP) pour un futur modèle ML de pré-triage (`alerte_clinique`) et un assistant RAG Hybride d'aide au pré-diagnostic.
- **Classification réglementaire** :
  - **RGPD** : Données de santé = données sensibles (**Article 9 RGPD**).
  - **EU AI Act** : Système d'aide au pré-diagnostic médical = **IA à Haut Risque** (supervision humaine obligatoire, non-substitution au médecin).

---

## 2. Inventaire & Audit de la Couche BRONZE (Jour 1)
> *À remplir dès l'ouverture des 3 CSV bruts et du fichier texte des protocoles.*

| Source Bronze | Format | Nb lignes / taille | Problèmes identifiés (unités, NULL, outliers, doublons, PII) |
| :--- | :--- | :--- | :--- |
| `data/bronze/files/analyses_france.csv` | CSV | 243 lignes x 12 colonnes /  | Valeurs manquantes : genre, glycemie_g_l, tension_systolique_mmhg_, hemoglobine_g_dl, 3 doublons exacts, minima négatifs impossibles présents dans toutes les colonnes, valeurs tension_systolique_mmhg plus faibles car certaines sont en cmhg |
| `data/bronze/files/analyses_allemagne.csv` | CSV | 243 lignes x 12 colonnes | Valeurs manquantes : genre, glycemie_g_l, tension_systolique_mmhg, hemoglobine_g_dl, taille en mm, poids en g, 3 doublons exacts, minima négatifs impossibles présents dans toutes les colonnes |
| `data/bronze/files/analyses_royaume_uni.csv` | CSV | 243 lignes x 12 colonnes | Valeurs manquantes : genre, glycemie_g_l, tension_systolique_mmhg, hemoglobine_g_dl, taille en m, 3 doublons exacts, minima négatifs impossibles présents dans toutes les colonnes |
| `data/bronze/protocoles_medicaux_bruts.txt` | TXT → 3 MD | 11 Ko| N/A |

- **Distribution initiale de la variable cible `alerte_clinique`** : 21,9% en classe 1, contre 78,1% en classe 0.
- **Prompt utilisé pour convertir le `.txt` en 3 SOPs Markdown Bronze** : Pour chaque partie, on demande de transformer en markdown formaté en respectant les titres #, e un en-tête en YAML.

---

## 3. Journal des Transformations SILVER (Nettoyage, Imputation, RGPD & Fairness)

### 3.1 Règles Qualité appliquées (d'après `SOP-MED-03`)
- **Doublons exacts supprimés** : Conformément à l'article 3, les 9 doublons sont nettoyés pour ne garder que les 3 d'origine, donc 9 lignes supprimées.
- **Conversions d'unités effectuées** :
  - Taille (`mm` / `m` → `cm`) : Nombre de valeurs corrigées : 453
  - Poids (`g` → `kg`) : Nombre de valeurs corrigées : 236
  - Tension (`cmHg` → `mmHg`) : Nombre de valeurs corrigées : 59
  - Glycémie (`mg/dL` éventuels → `g/L`) : Nombre de valeurs corrigées : 36
- **Valeurs physiologiquement impossibles invalidées en `NaN`** : âge : 39, taille : 23, poids : 254, glycémie : 55, tension : 59, hémoglobine : 45
- **Détection multivariée (`IsolationForest`)** : Apres un IsolationForest sur toutes les données biométrqiues, on conserve toutes les lignes même celles qui sont flaguée en anomalie, on créé une colonne `anomalie_multivariee` pour identifier les 22 lignes (3%) les plus problématiques qui peuvent cependant correspondre à de vrais cas cliniques critiques.
- **Stratégie d'imputation (`KNNImputer` / `IterativeImputer` + `genre`)** : d'après l'article 3 on remplit en priorité le genre à partir des données patient d'une autre analyse quand elle existe, et par défaut on laise "INCONNU". Cela permet de remplir 49 valeurs manquantes avec F/H, et il reste 3 valeurs inconnues. En ce qui concerne les autres valeurs inconnues, on choisit de les remplacer par des valeurs voisines avec un KNNImputer plutpot que par une simple moyenne, conformément à l'article 3. Cela permet de compléter les 6 colonnes numériques sus-citées.
 

### 3.2 Conformité RGPD, Éthique & Audit de Biais (`C2 Niv 2`)
- **Pseudonymisation** : Concaténation de  `nom`, `prenom` et `nationalite` auquel on appliqu une fonction de hachage (SHA-256 salé), puis on supprime ces 3 colonnes de Silver et Gold. en ne gardant que `patient_hash`.
- **Traitement éthique de `nationalite`** : elle est **exclue** des features ML et de la Vue IA, et cantonnée à `dim_laboratoires` (audit qualité technique) pour ne pas donner de baiais d'après l'article 2 du 2ème document.
- **Résultats de l'audit Fairness (`Fairlearn`)** :
  - Taux d'alerte clinique par `genre` : `F` 19,33% vs `H` 24,44%, **Disparate Impact Ratio (DIR)** = 0,79 est inférieur au seuil des 0,8, ce qui veut dire qu'on trouve moins d'alertes pour les femmes que pour les hommes. Cela peut s'expliquer par des valeurs attendues plus faibles d'après l'article 1 du 2ème document.
  - Impact de **SMOTE** sur le Recall de la classe minoritaire (`alerte_clinique = 1`) : le recall qui est de 2% sans smote (seuls 2% des patientsen alerte clinique a été identifiés) passe à 62% après un rééquilibrage des classes avec SMOTE. Un faux négatif est critique en médecine car il peut retarder une prise en charge nécessaire et aggraver l’état du patient.

### 3.3 Découpage des SOPs en Silver
- Nombre total de chunks générés dans `data/silver/sops_chunks.json` : 6 chunks pour sop_med_01_cardio_metabolique.md, 6 chunks sop_med_02_hematologie_ethique.md, 6 chunks pour sop_med_03_qualite_donnees.md. Nous avons utilisé les paramètres suivants : `chunk_size` : 800 / `chunk_overlap` : 120, et les métadonnées suivantes ont été conservées (`sop_id`, `article_titre`, `categorie`, `version`).

---

## 4. Architecture & Justification de la Couche GOLD (Rendu Final — `C3 Niv 3`)

- **Justification du choix de stockage (`PostgreSQL + pgvector` + index HNSW)** : PostgreSQL avec pgvector permet de stocker les données structurées et les vecteurs dans une même base. Les transactions ACID garantissent la cohérence des écritures, tandis que SQL facilite les jointures et le contrôle d’accès, contrairement à de simples fichiers plats. L’index HNSW accélère la recherche de vecteurs similaires, de manière approximative. Une base unifiée évite aussi de synchroniser PostgreSQL avec une base vectorielle séparée.
- **Schéma en Étoile retenu** :
  - `dim_patients` : 240 patients
  - `dim_laboratoires` : 3 lignes
  - `fact_analyses` : 720 analyses
  - `med_sop_documents` & `med_sop_chunks` : *(nb documents / nb vecteurs 384 dim)*
- **Rôle de la Vue SQL `vw_ia_bilan_patient`** : une vue est mise à disposition du futur RAG, qui garantit de fait les colonnes exploitées où ne figurent pas les nom, prenom et nationalite. Elle permet aussi de masquer la complexité des jointures sous-jacentes.
- **Limites connues & Recommandations avant mise en production** : 
Les données sont synthétiques : les résultats doivent être validés sur des données réelles représentatives avant toute utilisation clinique.
L’outil constitue une aide au pré-triage : une supervision médicale reste obligatoire.
Un suivi du drift des données et des performances, notamment par groupe, devra être mis en place.
Le sel de hachage doit être secret, stocké chiffré hors du code et accessible uniquement aux personnes autorisées. Son changement modifie les identifiants : une procédure de rotation est nécessaire.
